"""Fine-tune Qwen3-0.6B on GSM8K with full fine-tuning, LoRA or QLoRA.

One script for all three methods, so every shared setting is identical
(docs/decisions.md, Nov 25). Only --method and --lr differ between methods.

Usage (VM, venv active, repo root):
    python scripts/train.py --method qlora --lr 2e-4
Pilot (first 20 updates, then save, reload and check the reloaded model matches):
    python scripts/train.py --method qlora --lr 2e-4 --max-steps 20 --check-reload
Checkpoints: checkpoints/<method>_lr<lr>_s<seed>/step<N>/ (git-ignored; copy to the bucket).
"""
import argparse
import gc
import time

import torch

from team11 import formatting
from team11.modeling import MODELS, load_checkpoint, load_model, model_extra, model_of, save_checkpoint
from team11.runlog import log_run
from team11.training import (METHODS, TrainConfig, checkpoint_steps, example_order,
                             lr_multiplier, run_name, total_steps)

GB = 1e9  # decimal GB, as in HW3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--lr", type=float, required=True, help="peak learning rate (tuned per method)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=float, default=1.0, help="fractions allowed, e.g. 0.33 for the LR sweep")
    p.add_argument("--train-file", default="data/gsm8k_prepared/train.jsonl")
    p.add_argument("--max-steps", type=int, default=None, help="stop early (pilots only)")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--check-reload", action="store_true", help="after training, reload the last checkpoint and compare")
    p.add_argument("--model", default="0.6b", choices=sorted(MODELS),
                   help="0.6b = every main result; 1.7b = Dec 6 follow-up (same settings, bigger model)")
    args = p.parse_args()
    extra = {"train_file": args.train_file, "max_steps": args.max_steps}
    if args.model != "0.6b":
        extra.update(model_extra(args.model))  # stored in every checkpoint's config.json
    cfg = TrainConfig(method=args.method, lr=args.lr, seed=args.seed, epochs=args.epochs, extra=extra)
    return cfg, args


def describe(model):
    """Print what was loaded, so a wrong setup is caught before any GPU time is spent training."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    torch.cuda.synchronize()
    print(f"trainable params: {n_train:,} of {n_all:,} stored ({100 * n_train / n_all:.2f}%)")
    print(f"trainable all fp32: {all(p.dtype == torch.float32 for p in trainable)}; dtypes present: {dtypes}")
    print(f"weights on GPU: {torch.cuda.memory_allocated() / GB:.2f} GB")


def train(model, cfg, tokenizer, run_dir):
    """Our own loop (HW3 style): AdamW, warm-up + linear decay, gradient accumulation, clipping.
    run_dir=None trains without saving checkpoints (memory runs: 1.7B full FT would be ~7 GB each)."""
    rows = formatting.load_jsonl(formatting.find_repo_root() / cfg.extra["train_file"])
    examples = [formatting.encode_training_row(tokenizer, row) for row in rows]
    assert max(len(e["input_ids"]) for e in examples) <= cfg.max_length, "example longer than max_length"
    order = example_order(len(examples), cfg.epochs, cfg.seed)
    n_steps = total_steps(len(examples), cfg)
    if cfg.extra["max_steps"]:
        n_steps = min(n_steps, cfg.extra["max_steps"])
    save_at = checkpoint_steps(n_steps, cfg.checkpoints) if run_dir is not None else []
    print(f"{n_steps} updates; checkpoints after updates {save_at or 'none'}")
    accum = cfg.batch_size // cfg.micro_batch
    pad_id = formatting.pad_token_id(tokenizer)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_multiplier(s, n_steps, cfg.warmup_steps))

    model.train()
    torch.cuda.reset_peak_memory_stats()  # peak memory = training only, as in HW3
    start = time.time()
    save_seconds = 0.0  # time spent saving, excluded from training time
    losses = []
    for step in range(n_steps):
        batch_ids = order[step * cfg.batch_size:(step + 1) * cfg.batch_size]
        step_loss = 0.0
        for i in range(accum):  # 4 micro-batches of 4 examples = one update of 16
            micro = batch_ids[i * cfg.micro_batch:(i + 1) * cfg.micro_batch]
            batch = formatting.make_batch([examples[j] for j in micro], pad_id)
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / accum
            loss.backward()
            step_loss += loss.item()
        losses.append(step_loss)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        lr = schedule.get_last_lr()[0]  # the LR this update uses
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        print(f"step {step + 1}/{n_steps}  loss {step_loss:.4f}  grad_norm {grad_norm:.3f}  "
              f"lr {lr:.2e}  {time.time() - start:.0f}s", flush=True)
        if step + 1 in save_at:
            t = time.time()
            save_checkpoint(model, cfg, step + 1, run_dir / f"step{step + 1}")
            save_seconds += time.time() - t
            print(f"  saved {run_dir / f'step{step + 1}'} ({time.time() - t:.1f}s)", flush=True)

    torch.cuda.synchronize()
    seconds = time.time() - start - save_seconds
    peak = torch.cuda.max_memory_allocated() / GB
    print(f"done: {n_steps} steps in {seconds:.0f}s ({seconds / n_steps:.2f} s/step, saving excluded), "
          f"peak GPU memory {peak:.2f} GB")
    return {"n_steps": n_steps, "seconds": seconds, "peak_gb": peak,
            "final_loss": sum(losses[-20:]) / len(losses[-20:])}


@torch.no_grad()
def logits_on_fixed_batch(model, tokenizer):
    """Logits on 4 fixed validation examples, to compare a model with its reloaded copy."""
    rows = formatting.load_jsonl(formatting.find_repo_root() / "data/gsm8k_prepared/pilot/validation_8.jsonl")[:4]
    batch = formatting.make_batch([formatting.encode_training_row(tokenizer, r) for r in rows],
                                  formatting.pad_token_id(tokenizer))
    batch = {k: v.to("cuda") for k, v in batch.items()}
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return logits.float()[batch["attention_mask"].bool()].cpu()


def check_reload(model, tokenizer, folder):
    """Reload a checkpoint into a fresh model; its logits must match the trained model's."""
    before = logits_on_fixed_batch(model, tokenizer)
    gc.collect()
    torch.cuda.empty_cache()  # the trained model stays loaded; both fit easily at 0.6B
    reloaded, _, _ = load_checkpoint(folder)
    after = logits_on_fixed_batch(reloaded, tokenizer)
    diff = (before - after).abs().max().item()
    same_argmax = (before.argmax(-1) == after.argmax(-1)).float().mean().item()
    print(f"reload check ({folder}): max |logit diff| {diff:.2e}, same top token {100 * same_argmax:.1f}%")
    assert same_argmax > 0.999, "reloaded model does not match the trained model"
    print("RELOAD CHECK PASSED")


def main():
    cfg, args = parse_args()
    print(cfg.to_dict())
    run_dir = formatting.find_repo_root() / args.out_dir / run_name(cfg.method, cfg.lr, cfg.seed)
    torch.manual_seed(cfg.seed)  # LoRA's A matrices are initialised randomly, so the seed matters at load time
    model_id, revision = model_of(cfg)
    model = load_model(cfg, model_id, revision)
    describe(model)
    tokenizer = formatting.load_tokenizer(model_id, revision)
    stats = train(model, cfg, tokenizer, run_dir)
    n_steps = stats["n_steps"]
    if args.check_reload:
        check_reload(model, tokenizer, run_dir / f"step{n_steps}")
    log_run(run_dir.name, "train_pilot" if cfg.extra["max_steps"] else "train", stats["seconds"],
            method=cfg.method, model=model_id.split("/")[-1], lr=f"{cfg.lr:g}", seed=cfg.seed,
            updates=n_steps, gpu=torch.cuda.get_device_name(), s_per_update=round(stats["seconds"] / n_steps, 2),
            peak_gpu_gb=round(stats["peak_gb"], 2), result=f"mean loss last 20 updates {stats['final_loss']:.3f}",
            notes=f"epochs {cfg.epochs:g}; training time only (load and saving excluded)"
                  + ("; reload check passed" if args.check_reload else ""))


if __name__ == "__main__":
    main()

"""Fine-tune Qwen3-0.6B on GSM8K with full fine-tuning, LoRA or QLoRA.

One script for all three methods, so every shared setting is identical
(docs/decisions.md, Nov 25). Only --method and --lr differ between methods.

Usage (VM, venv active, repo root):
    python scripts/train.py --method qlora --lr 2e-4
Pilot (first 20 updates on the real training data, to measure step time and peak memory):
    python scripts/train.py --method qlora --lr 2e-4 --max-steps 20
No checkpoints are saved yet.
"""
import argparse
import time

import torch
from transformers import BitsAndBytesConfig
from nemo_automodel import NeMoAutoModelForCausalLM
from nemo_automodel.components._peft.lora import PeftConfig

from team11 import formatting
from team11.training import METHODS, TrainConfig, example_order, lr_multiplier, total_steps

GB = 1e9  # decimal GB, as in HW3
# Same model flags for every method (decisions.md, Nov 25).
SHARED = dict(
    revision=formatting.MODEL_REVISION, force_hf=True, attn_implementation="sdpa",
    use_liger_kernel=False, use_sdpa_patching=False,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--lr", type=float, required=True, help="peak learning rate (tuned per method)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=float, default=1.0, help="fractions allowed, e.g. 0.33 for the LR sweep")
    p.add_argument("--train-file", default="data/gsm8k_prepared/train.jsonl")
    p.add_argument("--max-steps", type=int, default=None, help="stop early (pilots only)")
    args = p.parse_args()
    cfg = TrainConfig(method=args.method, lr=args.lr, seed=args.seed, epochs=args.epochs,
                      extra={"train_file": args.train_file, "max_steps": args.max_steps})
    return cfg


def load_model(cfg):
    """Load Qwen3-0.6B for one method, following the precision rule:
    trainable weights fp32, frozen weights bf16 (QLoRA: 4-bit NF4), compute in bf16 autocast."""
    kwargs = dict(SHARED)
    if cfg.method == "full":
        kwargs["dtype"] = torch.float32  # every weight is trainable, so every weight is fp32
    else:
        kwargs["dtype"] = torch.bfloat16  # frozen base
        kwargs["peft_config"] = PeftConfig(
            target_modules=[f"*.{name}" for name in cfg.lora_targets],
            dim=cfg.lora_rank, alpha=cfg.lora_alpha, dropout=0.0,
            lora_dtype=torch.float32, use_memory_efficient_lora=False, use_triton=False,
        )
    if cfg.method == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_storage=torch.bfloat16,
        )

    model = NeMoAutoModelForCausalLM.from_pretrained(formatting.MODEL_ID, **kwargs)
    if next(model.parameters()).device.type != "cuda":
        model = model.to("cuda")  # bitsandbytes quantizes when weights move to the GPU
    model.config.use_cache = False  # the KV cache is only useful for generation
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters():  # precision rule, enforced whatever the loader did
        if p.requires_grad:
            p.data = p.data.float()
    return model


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


def train(model, cfg, tokenizer):
    """Our own loop (HW3 style): AdamW, warm-up + linear decay, gradient accumulation, clipping."""
    rows = formatting.load_jsonl(formatting.find_repo_root() / cfg.extra["train_file"])
    examples = [formatting.encode_training_row(tokenizer, row) for row in rows]
    assert max(len(e["input_ids"]) for e in examples) <= cfg.max_length, "example longer than max_length"
    order = example_order(len(examples), cfg.epochs, cfg.seed)
    n_steps = total_steps(len(examples), cfg)
    if cfg.extra["max_steps"]:
        n_steps = min(n_steps, cfg.extra["max_steps"])
    accum = cfg.batch_size // cfg.micro_batch
    pad_id = formatting.pad_token_id(tokenizer)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_multiplier(s, n_steps, cfg.warmup_steps))

    model.train()
    torch.cuda.reset_peak_memory_stats()  # peak memory = training only, as in HW3
    start = time.time()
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
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        lr = schedule.get_last_lr()[0]  # the LR this update uses
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        print(f"step {step + 1}/{n_steps}  loss {step_loss:.4f}  grad_norm {grad_norm:.3f}  "
              f"lr {lr:.2e}  {time.time() - start:.0f}s", flush=True)

    torch.cuda.synchronize()
    seconds = time.time() - start
    print(f"done: {n_steps} steps in {seconds:.0f}s ({seconds / n_steps:.2f} s/step), "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / GB:.2f} GB")


def main():
    cfg = parse_args()
    print(cfg.to_dict())
    torch.manual_seed(cfg.seed)  # LoRA's A matrices are initialised randomly, so the seed matters at load time
    model = load_model(cfg)
    describe(model)
    train(model, cfg, formatting.load_tokenizer())


if __name__ == "__main__":
    main()

"""GSM8K accuracy of a checkpoint or an untrained baseline (greedy decoding, our grader).

Usage (VM, venv active, repo root):
    python scripts/eval_gsm8k.py --baseline 4bit --split validation --limit 50    # quick check
    python scripts/eval_gsm8k.py --baseline bf16 --split test                       # baseline for full FT / LoRA
    python scripts/eval_gsm8k.py --baseline 4bit --split test                       # baseline for QLoRA
    python scripts/eval_gsm8k.py --checkpoint checkpoints/qlora_lr0.0002_s0/step435 --split test

Baselines are the LoRA / QLoRA model with untrained adapters (B = 0, so the output is exactly
the base model's), loaded through the same code path as every checkpoint.
Writes results/gsm8k/<name>/<split>.jsonl (every answer) and <split>_summary.json.
Same settings for every model: greedy, max_new_tokens 512, batch size 128, left padding
(batch size changes greedy outputs slightly, so never change it between models).
"""
import argparse
import json
import time
from collections import Counter

import torch

from team11 import formatting
from team11.grading import grade_answer
from team11.modeling import git_commit, load_for_eval
from team11.runlog import log_run, source_fields
from team11.stats import bootstrap_ci

GB = 1e9
SPLITS = {"validation": "data/gsm8k_prepared/validation.jsonl",
          "test": "data/gsm8k_prepared/evaluation/test.jsonl"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--checkpoint", help="a checkpoint folder written by train.py")
    which.add_argument("--baseline", choices=["bf16", "4bit"], help="untrained model")
    p.add_argument("--model", default="0.6b", choices=["0.6b", "1.7b"],
                   help="size of the untrained baseline (a checkpoint always uses the model it was trained on)")
    p.add_argument("--split", choices=SPLITS, default="validation")
    p.add_argument("--limit", type=int, default=None, help="first N questions only (quick checks)")
    p.add_argument("--batch-size", type=int, default=128, help="keep identical across models")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--out-dir", default="results/gsm8k")
    return p.parse_args()


def store_cache_keys_like_values():
    """Store the KV cache's keys in the values' dtype (bf16). Full FT keeps fp32 weights, so Qwen3's
    k_norm returns fp32 keys while values stay bf16; at batch 128 the cache then needs ~21.7 GB and
    runs out of memory on the L4. Attention runs in bf16 under autocast anyway, so this gives the
    same answers (checked Nov 30: 128/128 identical on validation, peak 13.9 -> 8.0 GB at batch 64).
    No-op for LoRA / QLoRA, whose keys are already bf16. Weights are never changed."""
    from transformers import cache_utils
    owner = next(c for c in cache_utils.DynamicCache.__mro__ if "update" in c.__dict__)
    if getattr(owner.update, "_team11_bf16_keys", False):
        return
    original = owner.update

    def update(self, key_states, value_states, *args, **kwargs):
        return original(self, key_states.to(value_states.dtype), value_states, *args, **kwargs)

    update._team11_bf16_keys = True
    owner.update = update


@torch.inference_mode()
def generate_all(model, tokenizer, rows, batch_size, max_new_tokens):
    """Greedy answers for every row, batched. Returns [(text, n_new_tokens, hit_end_token)] in row order."""
    store_cache_keys_like_values()
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    tokenizer.padding_side = "left"  # generation continues from the right end of each prompt
    eos, pad = tokenizer.eos_token_id, formatting.pad_token_id(tokenizer)
    prompts = [formatting.render_prompt(tokenizer, r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: -len(prompts[i]))  # similar lengths together: less padding
    results = [None] * len(rows)
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        batch = tokenizer([prompts[i] for i in ids], return_tensors="pt", padding=True,
                          add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=pad, eos_token_id=eos)
        new = out[:, batch["input_ids"].shape[1]:].cpu()
        for row_i, tokens in zip(ids, new):
            ended = (tokens == eos).nonzero()
            n = ended[0].item() + 1 if len(ended) else len(tokens)
            results[row_i] = (tokenizer.decode(tokens[:n], skip_special_tokens=True), n, bool(len(ended)))
        print(f"  {min(start + batch_size, len(rows))}/{len(rows)} answered", flush=True)
    tokenizer.padding_side = "right"
    return results


def main():
    args = parse_args()
    rows = formatting.load_jsonl(formatting.find_repo_root() / SPLITS[args.split])
    if args.limit:
        rows = rows[:args.limit]
    model, name, info = load_for_eval(args.checkpoint, args.baseline, args.model)
    tokenizer = formatting.load_tokenizer(info.get("model_id", formatting.MODEL_ID),
                                          info.get("model_revision", formatting.MODEL_REVISION))

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    answers = generate_all(model, tokenizer, rows, args.batch_size, args.max_new_tokens)
    torch.cuda.synchronize()
    seconds = time.time() - start

    graded = []
    for row, (text, n_tokens, ended) in zip(rows, answers):
        correct, status = grade_answer(text, row["final_answer"])
        graded.append({"id": row["id"], "correct": int(correct), "status": status,
                       "truncated": not ended, "n_tokens": n_tokens, "reference": row["final_answer"],
                       "output": text})

    acc, lo, hi = bootstrap_ci([g["correct"] for g in graded])
    n_new = sum(g["n_tokens"] for g in graded)
    summary = {
        "name": name, "split": args.split, "n": len(graded),
        "accuracy": acc, "ci95": [lo, hi],
        "status_counts": dict(Counter(g["status"] for g in graded)),
        "accuracy_by_status": {s: sum(g["correct"] for g in graded if g["status"] == s) / c
                               for s, c in Counter(g["status"] for g in graded).items()},
        "truncated": sum(g["truncated"] for g in graded),
        "mean_new_tokens": n_new / len(graded),
        "seconds": seconds, "tokens_per_s": n_new / seconds, "questions_per_s": len(graded) / seconds,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / GB,
        "gpu": torch.cuda.get_device_name(),
        "settings": {"batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
                     "decoding": "greedy", "limit": args.limit},
        "eval_git_commit": git_commit(), "source": info,
    }
    out = formatting.find_repo_root() / args.out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.split}.jsonl", "w", encoding="utf-8") as f:
        for g in graded:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    (out / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{name} on {args.split} (n={len(graded)}): accuracy {100 * acc:.1f}% "
          f"[95% CI {100 * lo:.1f}-{100 * hi:.1f}]")
    print(f"parse status: {summary['status_counts']}; truncated at {args.max_new_tokens} tokens: {summary['truncated']}")
    print(f"{seconds:.0f}s, {summary['tokens_per_s']:.0f} new tokens/s, peak GPU {summary['peak_gpu_gb']:.2f} GB")
    print(f"saved {out}")
    log_run(f"eval-gsm8k-{name}-{args.split}", "eval_gsm8k", seconds, **source_fields(info),
            n_eval=len(graded), gpu=summary["gpu"], peak_gpu_gb=round(summary["peak_gpu_gb"], 2),
            result=f"{100 * acc:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]",
            notes=f"batch {args.batch_size}; {summary['tokens_per_s']:.0f} new tokens/s; "
                  f"{summary['truncated']} truncated; parse {summary['status_counts']}")


if __name__ == "__main__":
    main()

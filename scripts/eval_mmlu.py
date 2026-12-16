"""MMLU accuracy of a checkpoint or an untrained baseline, scored by log-likelihood (no generation).

Format = lm-evaluation-harness MMLU, 5-shot, plain text (see src/team11/mmlu.py for why).
Usage (VM, venv active, repo root):
    python scripts/eval_mmlu.py --baseline bf16 --limit 500     # quick check
    python scripts/eval_mmlu.py --baseline bf16                   # all 14,042 questions
    python scripts/eval_mmlu.py --checkpoint checkpoints/qlora_lr0.0002_s0/step435
Writes results/mmlu/<name>/test.jsonl (every question) and test_summary.json.
Same settings for every model: 5 shots, batch size 16, bf16 autocast.
"""
import argparse
import json
import math
import time
from collections import defaultdict

import torch

from team11 import formatting, mmlu
from team11.modeling import git_commit, load_for_eval
from team11.runlog import log_run, source_fields
from team11.stats import bootstrap_ci

GB = 1e9


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--checkpoint", help="a checkpoint folder written by train.py")
    which.add_argument("--baseline", choices=["bf16", "4bit"], help="untrained model")
    p.add_argument("--model", default="0.6b", choices=["0.6b", "1.7b"],
                   help="size of the untrained baseline (a checkpoint always uses the model it was trained on)")
    p.add_argument("--limit", type=int, default=None, help="every k-th question, about N in total (quick checks)")
    p.add_argument("--shots", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16, help="keep identical across models")
    p.add_argument("--out-dir", default="results/mmlu")
    return p.parse_args()


def main():
    args = parse_args()
    test, dev = mmlu.load_split("test"), mmlu.load_split("dev")
    for i, row in enumerate(test):
        row["id"] = f"mmlu-{i:05d}"
    if args.limit:  # an even spread over subjects, not just the first subjects alphabetically
        test = test[::max(1, len(test) // args.limit)][:args.limit]
    prompts = mmlu.build_prompts(test, dev, args.shots)

    model, name, info = load_for_eval(args.checkpoint, args.baseline, args.model)
    tokenizer = formatting.load_tokenizer(info.get("model_id", formatting.MODEL_ID),
                                          info.get("model_revision", formatting.MODEL_REVISION))
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    logps = mmlu.score_prompts(model, tokenizer, prompts, args.batch_size)
    torch.cuda.synchronize()
    seconds = time.time() - start

    graded = []
    for row, lp in zip(test, logps):
        pred = max(range(4), key=lambda k: lp[k])
        graded.append({"id": row["id"], "subject": row["subject"], "answer": row["answer"], "pred": pred,
                       "correct": int(pred == row["answer"]),
                       "letter_mass": sum(math.exp(x) for x in lp), "logp": lp})

    acc, lo, hi = bootstrap_ci([g["correct"] for g in graded])
    by_subject = defaultdict(list)
    for g in graded:
        by_subject[g["subject"]].append(g["correct"])
    subject_acc = {s: sum(v) / len(v) for s, v in sorted(by_subject.items())}
    n_tokens = sum(len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts)
    summary = {
        "name": name, "n": len(graded),
        "accuracy": acc, "ci95": [lo, hi],  # micro: every question counts once
        "macro_accuracy": sum(subject_acc.values()) / len(subject_acc),  # every subject counts once
        "mean_letter_mass": sum(g["letter_mass"] for g in graded) / len(graded),  # < 1: format drift
        "subject_accuracy": subject_acc,
        "seconds": seconds, "prompt_tokens_per_s": n_tokens / seconds,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / GB, "gpu": torch.cuda.get_device_name(),
        "settings": {"shots": args.shots, "batch_size": args.batch_size, "limit": args.limit,
                     "format": "lm-eval-harness MMLU, plain text", "dataset_revision": mmlu.MMLU_REVISION},
        "eval_git_commit": git_commit(), "source": info,
    }
    out = formatting.find_repo_root() / args.out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "test.jsonl", "w", encoding="utf-8") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")
    (out / "test_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{name} MMLU (n={len(graded)}, {args.shots}-shot): accuracy {100 * acc:.1f}% "
          f"[95% CI {100 * lo:.1f}-{100 * hi:.1f}], macro {100 * summary['macro_accuracy']:.1f}%")
    print(f"mean probability on A-D: {summary['mean_letter_mass']:.3f}")
    print(f"{seconds:.0f}s, {summary['prompt_tokens_per_s']:.0f} prompt tokens/s, peak GPU {summary['peak_gpu_gb']:.2f} GB")
    print(f"saved {out}")
    log_run(f"eval-mmlu-{name}", "eval_mmlu", seconds, **source_fields(info),
            n_eval=len(graded), gpu=summary["gpu"], peak_gpu_gb=round(summary["peak_gpu_gb"], 2),
            result=f"{100 * acc:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]",
            notes=f"{args.shots}-shot log-likelihood; batch {args.batch_size}; "
                  f"letter mass {summary['mean_letter_mass']:.3f}; macro {100 * summary['macro_accuracy']:.1f}%")


if __name__ == "__main__":
    main()

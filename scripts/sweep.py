"""Learning-rate sweep: train one full epoch per LR, then score the final checkpoint on validation.

Resumable: a run whose final checkpoint exists is not retrained, and an evaluation whose
summary exists is not redone, so after a Spot interruption just run the same command again.
The best run per method doubles as seed 0 of the main runs (LR chosen on validation only).

Usage (VM, tmux, venv active, repo root):
    python scripts/sweep.py --method qlora --lrs 1e-4 2e-4 4e-4
    python scripts/sweep.py --method lora --lrs 1e-4 2e-4 4e-4
"""
import argparse
import json
import subprocess
import sys

from team11 import formatting
from team11.training import TrainConfig, run_name, total_steps

TRAIN_ROWS = 6973  # rows in train.jsonl (checked against manifest.json by tests/test_data.py)


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", required=True, choices=["full", "lora", "qlora"])
    p.add_argument("--lrs", required=True, nargs="+", type=float)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    root = formatting.find_repo_root()

    results = {}
    for lr in args.lrs:
        name = run_name(args.method, lr, args.seed)
        last = total_steps(TRAIN_ROWS, TrainConfig(method=args.method, lr=lr, seed=args.seed))
        ckpt = root / "checkpoints" / name / f"step{last}"
        summary = root / "results" / "gsm8k" / f"{name}-step{last}" / "validation_summary.json"

        if (ckpt / "config.json").exists():  # written last, so its presence means the save finished
            print(f"\n{name}: already trained, skipping training", flush=True)
        else:
            run([sys.executable, "scripts/train.py", "--method", args.method, "--lr", str(lr),
                 "--seed", str(args.seed)])
        if summary.exists():
            print(f"{name}: already evaluated, skipping evaluation", flush=True)
        else:
            run([sys.executable, "scripts/eval_gsm8k.py", "--checkpoint", str(ckpt), "--split", "validation"])
        results[lr] = json.loads(summary.read_text())

    print(f"\n=== {args.method} sweep, seed {args.seed}, validation (n=500) ===")
    for lr, s in results.items():
        lo, hi = s["ci95"]
        print(f"lr {lr:g}: {100 * s['accuracy']:.1f}% [95% CI {100 * lo:.1f}-{100 * hi:.1f}]  "
              f"parse {s['status_counts']}  truncated {s['truncated']}")
    best = max(results, key=lambda lr: results[lr]["accuracy"])
    print(f"best: lr {best:g}  (if CIs overlap heavily, prefer the LR nearest the usual 10x full-FT ratio "
          f"and say so in the report)")


if __name__ == "__main__":
    main()

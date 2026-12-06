"""Compare a follow-up model with an untrained baseline and the main (0.6B) LoRA run.

Paired 95% bootstrap CIs vs the untrained bf16 model (same questions, per-question files from
this VM), plus the main LoRA run's seed-0 final checkpoint from results/main_lora.csv for context.
Usage (repo root):
    python scripts/compare_self_distill.py --name selfdistill-lora_lr0.0002_s0-step<N>
    python scripts/compare_self_distill.py --name 1.7b-lora_lr0.0002_s0-step435 --baseline base-bf16-1.7b \
        --out results/scale_1.7b/comparison.json
Writes --out (default results/self_distill/comparison.json).
"""
import argparse
import csv
import json

from team11 import formatting
from team11.stats import pair_by_id, paired_bootstrap

BASE = "base-bf16"
MAIN_LORA = "lora_lr0.0002_s0-step435"  # main LoRA run (reference solutions), seed 0, final checkpoint


def load(root, ev, name, kind):
    folder = root / "results" / ev / name
    if kind == "rows":
        with open(folder / "test.jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    return json.loads((folder / "test_summary.json").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True, help="results folder name of the checkpoint")
    p.add_argument("--baseline", default=BASE, help="results folder name of the untrained model to compare with")
    p.add_argument("--out", default="results/self_distill/comparison.json")
    args = p.parse_args()
    root = formatting.find_repo_root()

    main_lora = {r["model"]: r for r in csv.DictReader(open(root / "results/main_lora.csv"))}[MAIN_LORA]
    out = {"model": args.name, "baseline": args.baseline}
    for ev in ("gsm8k", "mmlu"):
        rows, base_rows = load(root, ev, args.name, "rows"), load(root, ev, args.baseline, "rows")
        diff, lo, hi = paired_bootstrap(*pair_by_id(rows, base_rows))
        summary, base_summary = load(root, ev, args.name, "summary"), load(root, ev, args.baseline, "summary")
        out[ev] = {
            "accuracy": round(100 * summary["accuracy"], 2),
            "baseline_accuracy": round(100 * base_summary["accuracy"], 2),
            "change_vs_baseline": [round(100 * diff, 2), round(100 * lo, 2), round(100 * hi, 2)],
            "main_lora_seed0_accuracy": float(main_lora[ev]),
        }
        if ev == "gsm8k":
            out[ev]["mean_new_tokens"] = round(summary["mean_new_tokens"], 1)
            out[ev]["baseline_mean_new_tokens"] = round(base_summary["mean_new_tokens"], 1)
            out[ev]["status_counts"] = summary["status_counts"]
            out[ev]["truncated"] = summary["truncated"]

    path = root / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    for ev in ("gsm8k", "mmlu"):
        r = out[ev]
        d, lo, hi = r["change_vs_baseline"]
        print(f"{ev.upper():6} {args.name} {r['accuracy']:.1f}% | {args.baseline} {r['baseline_accuracy']:.1f}% "
              f"| change {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | 0.6B main LoRA s0 {r['main_lora_seed0_accuracy']:.1f}%")
    print(f"answer length: {out['gsm8k']['mean_new_tokens']:.0f} tokens "
          f"(untrained {out['gsm8k']['baseline_mean_new_tokens']:.0f})")
    print(f"saved {path}")


if __name__ == "__main__":
    main()

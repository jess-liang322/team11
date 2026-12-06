"""Compare the self-distilled LoRA model with the untrained bf16 model and the main LoRA run.

Paired 95% bootstrap CIs vs the untrained bf16 model (same questions, per-question files from
this VM), plus the main LoRA run's seed-0 final checkpoint from results/main_lora.csv for context.
Usage (repo root):  python scripts/compare_self_distill.py --name selfdistill-lora_lr0.0002_s0-step<N>
Writes results/self_distill/comparison.json.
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
    p.add_argument("--name", required=True, help="results folder name of the self-distilled checkpoint")
    args = p.parse_args()
    root = formatting.find_repo_root()

    main_lora = {r["model"]: r for r in csv.DictReader(open(root / "results/main_lora.csv"))}[MAIN_LORA]
    out = {"model": args.name, "baseline": BASE}
    for ev in ("gsm8k", "mmlu"):
        rows, base_rows = load(root, ev, args.name, "rows"), load(root, ev, BASE, "rows")
        diff, lo, hi = paired_bootstrap(*pair_by_id(rows, base_rows))
        summary, base_summary = load(root, ev, args.name, "summary"), load(root, ev, BASE, "summary")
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

    path = root / "results/self_distill/comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    for ev in ("gsm8k", "mmlu"):
        r = out[ev]
        d, lo, hi = r["change_vs_baseline"]
        print(f"{ev.upper():6} self-distilled {r['accuracy']:.1f}% | untrained {r['baseline_accuracy']:.1f}% "
              f"| change {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | main LoRA s0 {r['main_lora_seed0_accuracy']:.1f}%")
    print(f"answer length: {out['gsm8k']['mean_new_tokens']:.0f} tokens "
          f"(untrained {out['gsm8k']['baseline_mean_new_tokens']:.0f})")
    print(f"saved {path}")


if __name__ == "__main__":
    main()

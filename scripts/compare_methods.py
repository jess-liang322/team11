"""Seed-pooled test results per method and the "close" test between methods (no GPU).

Applies the seed-pooling rule fixed on Nov 28 (docs/decisions.md), before any test results:
each test question's score = mean correctness over the 3 seeds' final checkpoints, then a
paired bootstrap over questions. Per method it reports each seed's accuracy, the seed range,
the pooled accuracy and the pooled change vs the method's own untrained baseline (QLoRA: 4-bit,
others: bf16) and vs untrained bf16. Between methods (QLoRA - LoRA, LoRA - full, QLoRA - full)
it reports the pooled difference and the verdict: "close" = 95% CI inside [-2, +2] points,
"not close" = CI entirely outside, otherwise "inconclusive". Same for GSM8K and MMLU.

Needs the per-question files results/<eval>/<model>/test.jsonl, which are not in git (*.jsonl),
so it runs where the evaluations ran (VM, venv active, repo root; CPU only, ~1 min):
    python scripts/compare_methods.py                      # LoRA/QLoRA at 2e-4; full FT once its LR is set
    python scripts/compare_methods.py --lr full=1e-5       # add or override a method's LR
A method is skipped (with a note) until every seed has both evaluations at the FINAL checkpoint
(step 435 = one epoch); an earlier checkpoint is never used as a stand-in for the final one.
Writes results/comparison.csv (committed; scripts/plot_results.py reads it on a laptop).
"""
import argparse
import csv

from team11 import formatting
from team11.stats import close_verdict, pair_by_id, paired_bootstrap, pool_seeds
from team11.training import run_name

EVALS = ["gsm8k", "mmlu"]
BASELINE = {"full": "base-bf16", "lora": "base-bf16", "qlora": "base-4bit"}
DEFAULT_LR = {"lora": 2e-4, "qlora": 2e-4}  # decisions.md, Nov 28; full FT's comes from its sweep
PAIRS = [("qlora", "lora"), ("lora", "full"), ("qlora", "full")]
FINAL_STEP = 435  # updates in one epoch (6,973 examples, batch 16); the same for every method
N_QUESTIONS = {"gsm8k": 1319, "mmlu": 14042}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lr", nargs="*", default=[], metavar="METHOD=LR", help="e.g. full=1e-5")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = p.parse_args()
    lrs = dict(DEFAULT_LR)
    for item in args.lr:
        method, value = item.split("=")
        if method not in BASELINE:
            p.error(f"unknown method {method!r}")
        lrs[method] = float(value)
    return lrs, args.seeds


def rows_of(root, ev, name):
    path = root / "results" / ev / name / "test.jsonl"
    return formatting.load_jsonl(path) if path.exists() else None


def final_model(root, method, lr, seed, final_step=FINAL_STEP):
    """Name of the seed's final checkpoint if both evals exist and are complete, else None.
    Only final_step counts: comparing a seed's step 87 with another's step 435 would compare
    different amounts of training."""
    name = f"{run_name(method, lr, seed)}-step{final_step}"
    for ev in EVALS:
        rows = rows_of(root, ev, name)
        if rows is None:
            return None
        if len(rows) != N_QUESTIONS[ev] or len({r["id"] for r in rows}) != N_QUESTIONS[ev]:
            raise ValueError(f"{name} {ev}: {len(rows)} answers, expected {N_QUESTIONS[ev]} distinct questions")
    return name


def points(diff, lo, hi):
    return round(100 * diff, 2), round(100 * lo, 2), round(100 * hi, 2)


def main():
    lrs, seeds = parse_args()
    root = formatting.find_repo_root()
    out_rows, pooled = [], {}  # pooled[method][ev] = pooled rows

    for method, lr in lrs.items():
        models = [final_model(root, method, lr, s) for s in seeds]
        if None in models:
            missing = [run_name(method, lr, s) for s, m in zip(seeds, models) if m is None]
            print(f"{method}: skipped, not evaluated on test yet: {', '.join(missing)}")
            continue
        pooled[method] = {}
        for ev in EVALS:
            per_seed = [rows_of(root, ev, m) for m in models]
            seed_acc = [100 * sum(r["correct"] for r in rows) / len(rows) for rows in per_seed]
            pool = pool_seeds(per_seed)
            pooled[method][ev] = pool
            row = {"kind": "method", "a": method, "b": "", "eval": ev, "lr": lr,
                   "models": " ".join(models), "seed_accuracies": " ".join(f"{a:.2f}" for a in seed_acc),
                   "seed_range": round(max(seed_acc) - min(seed_acc), 2),
                   "pooled_accuracy": round(100 * sum(r["correct"] for r in pool) / len(pool), 2)}
            if ev == "gsm8k":  # answer length matters for the finding of Nov 28
                row["mean_new_tokens"] = round(sum(r["n_tokens"] for rows in per_seed for r in rows)
                                               / sum(len(rows) for rows in per_seed), 1)
            for label, base in [("own_baseline", BASELINE[method]), ("bf16", "base-bf16")]:
                base_rows = rows_of(root, ev, base)
                if base_rows is None or (label == "bf16" and base == BASELINE[method]):
                    continue  # baseline not evaluated, or same as the own baseline
                d, lo, hi = points(*paired_bootstrap(*pair_by_id(pool, base_rows)))
                row.update({f"change_vs_{label}": d, f"change_vs_{label}_lo": lo,
                            f"change_vs_{label}_hi": hi, f"{label}_name": base})
            out_rows.append(row)

    for a, b in PAIRS:
        if a not in pooled or b not in pooled:
            continue
        for ev in EVALS:
            d, lo, hi = points(*paired_bootstrap(*pair_by_id(pooled[a][ev], pooled[b][ev])))
            out_rows.append({"kind": "pair", "a": a, "b": b, "eval": ev,
                             "difference": d, "difference_lo": lo, "difference_hi": hi,
                             "verdict": close_verdict(lo, hi)})

    if not out_rows:
        print("nothing to compare yet")
        return
    print()
    for r in out_rows:
        if r["kind"] == "method":
            own = (f"{r['change_vs_own_baseline']:+.1f} [{r['change_vs_own_baseline_lo']:+.1f}, "
                   f"{r['change_vs_own_baseline_hi']:+.1f}] vs {r['own_baseline_name']}"
                   if "change_vs_own_baseline" in r else "baseline missing")
            if "change_vs_bf16" in r:
                own += (f"; {r['change_vs_bf16']:+.1f} [{r['change_vs_bf16_lo']:+.1f}, "
                        f"{r['change_vs_bf16_hi']:+.1f}] vs base-bf16")
            print(f"{r['a']:6s} {r['eval']:6s} pooled {r['pooled_accuracy']:5.1f}  seeds {r['seed_accuracies']}"
                  f" (range {r['seed_range']:.1f})  {own}")
        else:
            print(f"{r['a']} - {r['b']} {r['eval']:6s} {r['difference']:+.1f} "
                  f"[{r['difference_lo']:+.1f}, {r['difference_hi']:+.1f}]  {r['verdict']}")

    fields = list(dict.fromkeys(k for r in out_rows for k in r))
    path = root / "results" / "comparison.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\nsaved {path}  (points; paired 95% CI over questions, seeds pooled per question)")


if __name__ == "__main__":
    main()

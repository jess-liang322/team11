"""Report follow-ups (professor's feedback, Dec 9): teacher-solution runs pooled over seeds, and the
split of the teacher effect into "solutions" vs "questions". No GPU (laptop, ~1 min).

Three training sets for the 0.6B model, main-run settings otherwise (full FT lr 1e-5, LoRA/QLoRA 2e-4):
  main     GSM8K reference solutions, all 6,973 questions, 435 updates  (<method>_lr.._s<seed>-step435)
  teacher  Qwen3-1.7B's correct answers, 5,825 questions, 364 updates  (distill1.7b-..-step364)
  control  GSM8K reference solutions for the SAME 5,825 questions, 364 updates  (subsetrefs1.7b-..-step364)

Same statistics as the main results (docs/decisions.md, Nov 28): each test question's score is its mean
correctness over the seeds, then a paired bootstrap over questions (95% CI, 10,000 resamples);
"close" = CI inside +-2 points (method comparisons only). Two things are compared:
  1. Methods on teacher solutions (LoRA - full FT, QLoRA - LoRA, QLoRA - full FT), seeds pooled.
  2. Training data, per method:  teacher - main     = total effect of the teacher set
                                 teacher - control  = effect of the solutions (same questions, same updates)
                                 control - main     = effect of the questions kept (and 364 vs 435 updates)
     Each difference pools the seeds BOTH conditions have, so every question is compared seed for seed.
     The decomposition rows use the seeds all three conditions have, so solutions + questions = total.

Needs the per-question files results/<gsm8k|mmlu>/<name>/test.jsonl (not in git; see
scripts/fetch_report_inputs.sh). Anything missing is listed and skipped.
Usage (repo root):  python scripts/compare_report_followups.py
Writes results/report_followups/comparison.{json,csv,md} (commit all three; the .md has the tables).
"""
import argparse
import csv
import json
from pathlib import Path

from team11 import formatting
from team11.stats import close_verdict, pair_by_id, paired_bootstrap, pool_seeds
from team11.training import run_name

EVALS = ("gsm8k", "mmlu")
N_QUESTIONS = {"gsm8k": 1319, "mmlu": 14042}
METHODS = ("full", "lora", "qlora")
LR = {"full": 1e-5, "lora": 2e-4, "qlora": 2e-4}  # chosen on validation (decisions.md)
BASELINE = {"full": "base-bf16", "lora": "base-bf16", "qlora": "base-4bit"}  # each method's untrained start
CONDITIONS = {  # condition -> (results-name prefix, final step)
    "main": ("", 435),
    "teacher": ("distill1.7b-", 364),
    "control": ("subsetrefs1.7b-", 364),
}
METHOD_PAIRS = (("lora", "full"), ("qlora", "lora"), ("qlora", "full"))
DATA_PAIRS = (("teacher", "main", "total"), ("teacher", "control", "solutions"), ("control", "main", "questions"))
MAX_SEED = 9
OUT_DIR = "results/report_followups"


def model_name(condition, method, seed):
    prefix, step = CONDITIONS[condition]
    return f"{prefix}{run_name(method, LR[method], seed)}-step{step}"


def load_rows(root, ev, name):
    """Graded rows of one model on one test set, or None if missing. Incomplete files are an error."""
    path = Path(root) / "results" / ev / name / "test.jsonl"
    if not path.exists():
        return None
    rows = formatting.load_jsonl(path)
    if len(rows) != N_QUESTIONS[ev] or len({r["id"] for r in rows}) != N_QUESTIONS[ev]:
        raise ValueError(f"{path}: {len(rows)} rows, expected {N_QUESTIONS[ev]} distinct questions")
    return rows


def available_seeds(root, condition, method):
    """Seeds whose final checkpoint has BOTH evaluations complete."""
    return [s for s in range(MAX_SEED + 1)
            if all(load_rows(root, ev, model_name(condition, method, s)) is not None for ev in EVALS)]


def pooled(root, ev, condition, method, seeds):
    return pool_seeds([load_rows(root, ev, model_name(condition, method, s)) for s in seeds])


def pts(diff, lo, hi):
    return tuple(round(100 * float(x), 2) for x in (diff, lo, hi))  # plain floats, so JSON can save them


def accuracy(rows):
    return round(100 * sum(r["correct"] for r in rows) / len(rows), 2)


def compare(root):
    root = Path(root)
    seeds = {(c, m): available_seeds(root, c, m) for c in CONDITIONS for m in METHODS}
    out, missing = [], []
    for (c, m), s in seeds.items():
        if not s:
            missing.append(f"{c} {m}: no seed has both evaluations ({model_name(c, m, 0)} ...)")

    # 1. each condition and method on its own, against the untrained starts
    for c in CONDITIONS:
        for m in METHODS:
            s = seeds[(c, m)]
            if not s:
                continue
            for ev in EVALS:
                per_seed = [load_rows(root, ev, model_name(c, m, x)) for x in s]
                pool = pool_seeds(per_seed)
                row = {"section": "condition", "condition": c, "method": m, "eval": ev,
                       "seeds": " ".join(map(str, s)), "n_seeds": len(s),
                       "seed_accuracies": " ".join(f"{accuracy(r):.2f}" for r in per_seed),
                       "pooled_accuracy": accuracy(pool)}
                if ev == "gsm8k" and all("n_tokens" in r for rows in per_seed for r in rows):
                    row["mean_new_tokens"] = round(sum(r["n_tokens"] for rows in per_seed for r in rows)
                                                   / sum(len(rows) for rows in per_seed), 1)
                for label, base in (("own_start", BASELINE[m]), ("bf16", "base-bf16")):
                    if label == "bf16" and base == BASELINE[m]:
                        continue
                    base_rows = load_rows(root, ev, base)
                    if base_rows is None:
                        missing.append(f"baseline {base} {ev}")
                        continue
                    d, lo, hi = pts(*paired_bootstrap(*pair_by_id(pool, base_rows)))
                    row.update({f"vs_{label}": d, f"vs_{label}_lo": lo, f"vs_{label}_hi": hi, f"{label}_name": base})
                out.append(row)

    # 2. methods on teacher solutions, seeds both methods have
    for a, b in METHOD_PAIRS:
        common = sorted(set(seeds[("teacher", a)]) & set(seeds[("teacher", b)]))
        if not common:
            continue
        for ev in EVALS:
            d, lo, hi = pts(*paired_bootstrap(*pair_by_id(pooled(root, ev, "teacher", a, common),
                                                          pooled(root, ev, "teacher", b, common))))
            out.append({"section": "methods_on_teacher", "a": a, "b": b, "eval": ev,
                        "seeds": " ".join(map(str, common)), "n_seeds": len(common),
                        "difference": d, "lo": lo, "hi": hi, "verdict": close_verdict(lo, hi)})

    # 3. data effects per method: pairwise (seeds both conditions have) and additive decomposition
    for m in METHODS:
        all_three = sorted(set(seeds[("teacher", m)]) & set(seeds[("control", m)]) & set(seeds[("main", m)]))
        for a, b, effect in DATA_PAIRS:
            for section, common in (("data_effect", sorted(set(seeds[(a, m)]) & set(seeds[(b, m)]))),
                                    ("decomposition", all_three)):
                if not common:
                    continue
                for ev in EVALS:
                    d, lo, hi = pts(*paired_bootstrap(*pair_by_id(pooled(root, ev, a, m, common),
                                                                  pooled(root, ev, b, m, common))))
                    out.append({"section": section, "method": m, "effect": effect, "a": a, "b": b, "eval": ev,
                                "seeds": " ".join(map(str, common)), "n_seeds": len(common),
                                "difference": d, "lo": lo, "hi": hi,
                                "excludes_zero": bool(lo > 0 or hi < 0)})
    return out, missing, seeds


def fmt(r, key=None):
    """'+1.2 [+0.3, +2.1]' from a row's difference (key=None) or its vs_<label> change (key='vs_<label>')."""
    d, lo, hi = (r["difference"], r["lo"], r["hi"]) if key is None else (r[key], r[f"{key}_lo"], r[f"{key}_hi"])
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def tables(out, missing, seeds):
    """The results as markdown (printed, and saved as comparison.md for the report)."""
    L = ["Seeds found (both evaluations complete):", ""]
    L += [f"- {c} {m}: {' '.join(map(str, s)) or 'none'}" for (c, m), s in seeds.items()]
    L += ["", "## Each condition vs its untrained start",
          "Points; paired 95% CI over test questions; seeds pooled per question. "
          "Own start = base-bf16 for full FT and LoRA, base-4bit for QLoRA.", "",
          "| Condition | Method | Eval | Seeds | Pooled acc. | Seed accs. | vs own start | vs bf16 | Answer tokens |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in (r for r in out if r["section"] == "condition"):
        own = fmt(r, "vs_own_start") if "vs_own_start" in r else "missing"
        bf = fmt(r, "vs_bf16") if "vs_bf16" in r else ""
        L.append(f"| {r['condition']} | {r['method']} | {r['eval']} | {r['seeds']} | {r['pooled_accuracy']:.1f} "
                 f"| {r['seed_accuracies']} | {own} | {bf} | {r.get('mean_new_tokens', '')} |")
    L += ["", "## Methods on teacher solutions", "close = CI inside +-2 points; not close = CI entirely outside; "
          "otherwise inconclusive.", "", "| Difference | Eval | Seeds | Points | Verdict |", "|---|---|---|---|---|"]
    L += [f"| {r['a']} - {r['b']} | {r['eval']} | {r['seeds']} | {fmt(r)} | {r['verdict']} |"
          for r in out if r["section"] == "methods_on_teacher"]
    for section, title, note in (
            ("data_effect", "Data effects", "Each difference pools the seeds both conditions have."),
            ("decomposition", "Decomposition", "Seeds all three conditions have, so solutions + questions = total. "
             "questions also includes 364 vs 435 updates.")):
        L += ["", f"## {title}", note, "",
              "| Method | Effect | Difference | Eval | Seeds | Points | CI excludes 0 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['method']} | {r['effect']} | {r['a']} - {r['b']} | {r['eval']} | {r['seeds']} "
              f"| {fmt(r)} | {'yes' if r['excludes_zero'] else 'no'} |" for r in out if r["section"] == section]
    if missing:
        L += ["", "Missing (skipped):", ""] + [f"- {m}" for m in dict.fromkeys(missing)]
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=None, help="repo root (default: the repo this is run from)")
    args = p.parse_args()
    root = Path(args.root) if args.root else formatting.find_repo_root()
    out, missing, seeds = compare(root)
    md = tables(out, missing, seeds)
    print(md)
    if not out:
        print("\nnothing to compare yet")
        return
    d = root / OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / "comparison.json").write_text(json.dumps(
        {"seeds_found": {f"{c} {m}": s for (c, m), s in seeds.items()},
         "missing": list(dict.fromkeys(missing)), "rows": out}, indent=2) + "\n")
    (d / "comparison.md").write_text(md)
    fields = list(dict.fromkeys(k for r in out for k in r))
    with open(d / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"saved comparison.json, comparison.csv and comparison.md in {d}")


if __name__ == "__main__":
    main()

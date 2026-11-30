"""Evaluate the main-run checkpoints of one method on GSM8K test and MMLU (resumable).

Default plan: the first seed at every checkpoint (learning-forgetting curve), the other
seeds at their final checkpoint only (seed variance). --all-steps evaluates everything.
The LR is given explicitly: sweep runs at other LRs are never scored on test.
Each method is compared with its own untrained baseline (QLoRA: 4-bit, others: bf16),
which is evaluated first if missing, so quantization damage is not counted as forgetting.

Usage (VM, tmux, venv active, repo root):
    python scripts/eval_all.py --method qlora --lr 2e-4 --dry-run   # show the plan
    python scripts/eval_all.py --method qlora --lr 2e-4             # run it (same command resumes)
Writes results/main_<method>.csv: one row per checkpoint, changes vs baseline with paired 95% CIs.
"""
import argparse
import csv
import json
import subprocess
import sys

from team11 import formatting
from team11.stats import pair_by_id, paired_bootstrap
from team11.training import METHODS, run_name

EVALS = {"gsm8k": ["scripts/eval_gsm8k.py", "--split", "test"], "mmlu": ["scripts/eval_mmlu.py"]}
# What a finished, comparable test evaluation looks like (the eval scripts' defaults). A summary that
# differs (a --limit quick check, another batch size or token limit) is an error, never "done".
EXPECTED = {
    "gsm8k": {"n": 1319, "split": "test", "settings": {"limit": None, "max_new_tokens": 512, "batch_size": 128}},
    "mmlu": {"n": 14042, "settings": {"limit": None, "shots": 5, "batch_size": 16}},
}


def result_dir(root, ev, name):
    return root / "results" / ev / name  # the folder the eval scripts write to


def finished_steps(run_dir):
    """Step numbers of complete checkpoints (config.json is written last), in order."""
    return sorted(int(d.name[4:]) for d in run_dir.glob("step*") if (d / "config.json").exists())


def plan(root, method, lr, seeds, all_steps=False):
    """Models to evaluate as (name, eval-script arguments, seed, step), baseline first,
    plus the runs that are not trained yet."""
    baseline = "4bit" if method == "qlora" else "bf16"
    models, missing = [(f"base-{baseline}", ["--baseline", baseline], None, 0)], []
    for i, seed in enumerate(seeds):
        run_dir = root / "checkpoints" / run_name(method, lr, seed)
        steps = finished_steps(run_dir)
        if not steps:
            missing.append(run_dir.name)
            continue
        for step in steps if (all_steps or i == 0) else steps[-1:]:
            models.append((f"{run_dir.name}-step{step}", ["--checkpoint", str(run_dir / f"step{step}")], seed, step))
    return models, missing


def summary_problems(summary, ev):
    """Ways a saved summary differs from EXPECTED[ev]; empty list = complete and comparable."""
    want = EXPECTED[ev]
    problems = [f"{k}={summary.get(k)!r}, expected {v!r}" for k, v in want.items() if k != "settings" and summary.get(k) != v]
    got = summary.get("settings", {})
    problems += [f"settings.{k}={got.get(k)!r}, expected {v!r}" for k, v in want["settings"].items() if got.get(k) != v]
    return problems


def is_done(root, ev, name):
    """True if a complete test evaluation exists; raises if one exists but is incomplete or mismatched."""
    path = result_dir(root, ev, name) / "test_summary.json"
    if not path.exists():
        return False
    problems = summary_problems(json.loads(path.read_text()), ev)
    if problems:
        raise ValueError(f"{path} is not a complete test evaluation: {'; '.join(problems)}. "
                         "Move it aside and rerun.")
    return True


def load_rows(root, ev, name):
    with open(result_dir(root, ev, name) / "test.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def change_vs_baseline(root, ev, name, base):
    """Accuracy change vs the baseline in points, with a paired 95% CI over the same questions."""
    diff, lo, hi = paired_bootstrap(*pair_by_id(load_rows(root, ev, name), load_rows(root, ev, base)))
    return round(100 * diff, 2), round(100 * lo, 2), round(100 * hi, 2)


def report(root, method, models):
    """Print and save one row per evaluated model."""
    base = models[0][0]
    rows = []
    for name, _, seed, step in models:
        if not all(is_done(root, ev, name) for ev in EVALS):
            continue
        g = json.loads((result_dir(root, "gsm8k", name) / "test_summary.json").read_text())
        m = json.loads((result_dir(root, "mmlu", name) / "test_summary.json").read_text())
        row = {"method": method, "model": name, "seed": seed, "step": step,
               "gsm8k": round(100 * g["accuracy"], 2), "mmlu": round(100 * m["accuracy"], 2),
               "mmlu_letter_mass": round(m["mean_letter_mass"], 4)}
        for ev in EVALS:
            d, lo, hi = change_vs_baseline(root, ev, name, base) if name != base else (0.0, 0.0, 0.0)
            row.update({f"{ev}_change": d, f"{ev}_change_lo": lo, f"{ev}_change_hi": hi})
        rows.append(row)
        print(f"{name:32s} GSM8K {row['gsm8k']:5.1f} ({d_str(row, 'gsm8k')})   "
              f"MMLU {row['mmlu']:5.1f} ({d_str(row, 'mmlu')})   A-D mass {row['mmlu_letter_mass']:.3f}")
    if rows:
        out = root / "results" / f"main_{method}.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved {out}  (changes are vs {base}, in points, paired 95% CI)")


def d_str(row, ev):
    return f"{row[f'{ev}_change']:+.1f} [{row[f'{ev}_change_lo']:+.1f}, {row[f'{ev}_change_hi']:+.1f}]"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--lr", required=True, type=float, help="the LR chosen on validation")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--all-steps", action="store_true", help="every checkpoint of every seed")
    p.add_argument("--dry-run", action="store_true", help="print the plan, evaluate nothing")
    args = p.parse_args()

    root = formatting.find_repo_root()
    models, missing = plan(root, args.method, args.lr, args.seeds, args.all_steps)
    todo = [(name, src, ev) for name, src, *_ in models for ev in EVALS if not is_done(root, ev, name)]
    for name, *_ in models:
        print(f"{name:32s} " + "  ".join(f"{ev} {'done' if is_done(root, ev, name) else 'TODO'}" for ev in EVALS))
    print(f"\n{len(todo)} evaluations still to run"
          + (f"; not trained yet: {', '.join(missing)}" if missing else ""))
    if args.dry_run:
        return
    for i, (name, src, ev) in enumerate(todo, 1):
        cmd = [sys.executable, *EVALS[ev][:1], *src, *EVALS[ev][1:]]
        print(f"\n[{i}/{len(todo)}] $ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, cwd=root)
    report(root, args.method, models)


if __name__ == "__main__":
    main()

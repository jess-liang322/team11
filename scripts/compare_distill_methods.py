"""Learning and forgetting per method: GSM8K reference answers vs Qwen3-1.7B's answers (0.6B, seed 0).

For each method (full FT, LoRA, QLoRA), two training sets with otherwise identical settings:
  refs    the main run, trained on GSM8K's reference solutions (seed 0, final checkpoint;
          numbers and paired CIs from results/main_<method>.csv)
  1.7b    trained on Qwen3-1.7B's correct answers (data/distill_1.7b/train.jsonl; paired 95%
          bootstrap CIs from the per-question files on this VM)
Each is compared with its own untrained start: bf16 for full FT and LoRA, 4-bit for QLoRA.
A method whose 1.7B run has no results yet is listed as missing.
Usage (repo root):  python scripts/compare_distill_methods.py
Writes results/distill_methods/comparison.json and prints a table.
"""
import csv
import json
import re

from team11 import formatting
from team11.stats import pair_by_id, paired_bootstrap

METHODS = ("full", "lora", "qlora")
BASELINE = {"full": "base-bf16", "lora": "base-bf16", "qlora": "base-4bit"}
MAIN = {"full": "full_lr1e-05_s0-step435", "lora": "lora_lr0.0002_s0-step435", "qlora": "qlora_lr0.0002_s0-step435"}
OUT = "results/distill_methods/comparison.json"


def read_rows(folder):
    with open(folder / "test.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_summary(folder):
    path = folder / "test_summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def tokens(root, name):
    s = read_summary(root / "results" / "gsm8k" / name)
    return round(s["mean_new_tokens"], 1) if s and "mean_new_tokens" in s else None


def latest_distill_run(root, method):
    """Results name of the 1.7B-answers run for this method (seed 0, highest step), or None."""
    pattern = re.compile(rf"^distill1\.7b-{method}_lr[^_]+_s0-step(\d+)$")
    found = []
    for folder in (root / "results" / "gsm8k").glob(f"distill1.7b-{method}_lr*"):
        m = pattern.match(folder.name)
        if m and (folder / "test.jsonl").exists() and (root / "results" / "mmlu" / folder.name / "test.jsonl").exists():
            found.append((int(m.group(1)), folder.name))
    return max(found)[1] if found else None


def main_run(root, method):
    """The main run on GSM8K reference answers (seed 0), from the team's results table."""
    rows = {r["model"]: r for r in csv.DictReader(open(root / "results" / f"main_{method}.csv"))}
    r = rows[MAIN[method]]
    pts = lambda *keys: [float(r[k]) for k in keys]
    return {
        "model": MAIN[method],
        "gsm8k": float(r["gsm8k"]), "gsm8k_change": pts("gsm8k_change", "gsm8k_change_lo", "gsm8k_change_hi"),
        "mmlu": float(r["mmlu"]), "mmlu_change": pts("mmlu_change", "mmlu_change_lo", "mmlu_change_hi"),
        "mean_new_tokens": tokens(root, MAIN[method]),
    }


def distill_run(root, method, name):
    """The run on Qwen3-1.7B's answers, paired against the method's untrained start."""
    out = {"model": name}
    for ev in ("gsm8k", "mmlu"):
        rows = read_rows(root / "results" / ev / name)
        base = read_rows(root / "results" / ev / BASELINE[method])
        diff, lo, hi = paired_bootstrap(*pair_by_id(rows, base))
        out[ev] = round(100 * sum(r["correct"] for r in rows) / len(rows), 2)
        out[f"{ev}_change"] = [round(100 * diff, 2), round(100 * lo, 2), round(100 * hi, 2)]
    out["mean_new_tokens"] = tokens(root, name)
    return out


def compare(root):
    table = {}
    for method in METHODS:
        base = BASELINE[method]
        entry = {
            "baseline": base,
            "baseline_gsm8k": round(100 * read_summary(root / "results" / "gsm8k" / base)["accuracy"], 2),
            "baseline_mmlu": round(100 * read_summary(root / "results" / "mmlu" / base)["accuracy"], 2),
            "baseline_mean_new_tokens": tokens(root, base),
            "refs": main_run(root, method),
        }
        name = latest_distill_run(root, method)
        entry["1.7b"] = distill_run(root, method, name) if name else "missing"
        table[method] = entry
    return table


def fmt(change):
    d, lo, hi = change
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main():
    root = formatting.find_repo_root()
    table = compare(root)
    path = root / OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, indent=2) + "\n")
    print("| Method | Untrained start | GSM8K: refs | GSM8K: 1.7B answers | MMLU: refs | MMLU: 1.7B answers | tokens: start / refs / 1.7B |")
    print("|---|---|---|---|---|---|---|")
    for method, e in table.items():
        refs, d = e["refs"], e["1.7b"]
        if d == "missing":
            g17 = m17 = t17 = "missing"
        else:
            g17, m17, t17 = f"{d['gsm8k']:.1f} ({fmt(d['gsm8k_change'])})", f"{d['mmlu']:.1f} ({fmt(d['mmlu_change'])})", d["mean_new_tokens"]
        print(f"| {method} | {e['baseline']}: {e['baseline_gsm8k']:.1f} GSM8K, {e['baseline_mmlu']:.1f} MMLU "
              f"| {refs['gsm8k']:.1f} ({fmt(refs['gsm8k_change'])}) | {g17} "
              f"| {refs['mmlu']:.1f} ({fmt(refs['mmlu_change'])}) | {m17} "
              f"| {e['baseline_mean_new_tokens']} / {refs['mean_new_tokens']} / {t17} |")
    print(f"saved {path}")


if __name__ == "__main__":
    main()

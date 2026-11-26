"""Re-grade saved GSM8K answers with the current grader (no GPU, no regeneration).

Use after any grader change so every model is scored by the same rule.
    python scripts/regrade_gsm8k.py results/gsm8k/base-4bit/validation.jsonl
Prints old vs new counts and accuracy; rewrites the file and its summary only with --write.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from team11.grading import grade_answer
from team11.stats import bootstrap_ci


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--write", action="store_true", help="save the new grades")
    p.add_argument("--show", type=int, default=0, help="print the ends of N still-unparsed answers")
    args = p.parse_args()

    for path in args.files:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        old = Counter(r["status"] for r in rows), sum(r["correct"] for r in rows)
        changed = 0
        for r in rows:
            correct, status = grade_answer(r["output"], r["reference"])
            changed += (int(correct), status) != (r["correct"], r["status"])
            r["correct"], r["status"] = int(correct), status
        acc, lo, hi = bootstrap_ci([r["correct"] for r in rows])
        print(f"{path} (n={len(rows)}): {changed} grades changed")
        print(f"  before: {dict(old[0])}, accuracy {100 * old[1] / len(rows):.1f}%")
        print(f"  after:  {dict(Counter(r['status'] for r in rows))}, accuracy {100 * acc:.1f}% "
              f"[95% CI {100 * lo:.1f}-{100 * hi:.1f}]")
        for r in [r for r in rows if r["status"] == "unparsed"][:args.show]:
            print("  " + "-" * 50, r["id"], "reference:", r["reference"])
            print("  " + r["output"][-250:].replace("\n", "\n  "))

        if args.write:
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summary_path = path.with_name(path.stem + "_summary.json")
            if summary_path.exists():
                s = json.loads(summary_path.read_text())
                counts = Counter(r["status"] for r in rows)
                s.update(accuracy=acc, ci95=[lo, hi], status_counts=dict(counts),
                         accuracy_by_status={k: sum(r["correct"] for r in rows if r["status"] == k) / v
                                             for k, v in counts.items()},
                         regraded=True)
                summary_path.write_text(json.dumps(s, indent=2))
            print("  saved")


if __name__ == "__main__":
    main()

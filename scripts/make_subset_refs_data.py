"""Control training set for the teacher-solution follow-up: GSM8K's REFERENCE solutions, but only
for the questions kept in the Qwen3-1.7B (teacher) training set.

Why (professor's report feedback, Dec 9): the teacher run changed two things at once, the solutions
(Qwen3-1.7B's answers instead of GSM8K's references) and the questions (only the 5,825 of 6,973 that
the teacher got right). Training on this file keeps the teacher run's questions, order and number of
updates (364) but uses the reference solutions, so:
    teacher run - this control  = effect of the solutions (same questions)
    this control - main run     = effect of dropping the 1,148 questions the teacher got wrong
                                  (plus 364 instead of 435 updates)

No GPU. Needs data/gsm8k_prepared/train.jsonl (notebooks/01_data_prep.ipynb) and
data/distill_1.7b/train.jsonl (make_self_distill_data.py --teacher 1.7b, or the team bucket).
Usage (repo root):
    python scripts/make_subset_refs_data.py
Writes data/subset_refs_1.7b/train.jsonl and results/subset_refs_1.7b/data_summary.json (commit the summary).
"""
import json

from team11 import formatting
from team11.modeling import git_commit

REFS = "data/gsm8k_prepared/train.jsonl"
TEACHER = "data/distill_1.7b/train.jsonl"
OUT_DATA = "data/subset_refs_1.7b/train.jsonl"
OUT_SUMMARY = "results/subset_refs_1.7b/data_summary.json"
EXPECTED_KEPT = 5825  # results/distill_1.7b/data_summary.json


def subset(refs, teacher):
    """Reference rows whose id is in the teacher set, in the teacher set's order (= reference order)."""
    by_id = {r["id"]: r for r in refs}
    missing = [t["id"] for t in teacher if t["id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} teacher ids not in the reference file, e.g. {missing[:3]}")
    if len({t["id"] for t in teacher}) != len(teacher):
        raise ValueError("duplicate ids in the teacher file")
    return [by_id[t["id"]] for t in teacher]


def main():
    root = formatting.find_repo_root()
    refs = formatting.load_jsonl(root / REFS)
    teacher = formatting.load_jsonl(root / TEACHER)
    if len(teacher) != EXPECTED_KEPT:
        print(f"WARNING: teacher file has {len(teacher)} rows, expected {EXPECTED_KEPT}; "
              "check it is the Dec 6 file before training")
    rows = subset(refs, teacher)

    out = root / OUT_DATA
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "n_reference_questions": len(refs),
        "n_kept": len(rows),
        "source_of_questions": TEACHER,
        "source_of_solutions": REFS,
        "same_order_as_teacher_file": True,
        "git_commit": git_commit(),
    }
    s = root / OUT_SUMMARY
    s.parent.mkdir(parents=True, exist_ok=True)
    s.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(rows)} of {len(refs)} questions, reference solutions -> {out}\nsaved {s}")


if __name__ == "__main__":
    main()

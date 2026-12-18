"""scripts/make_subset_refs_data.py: the control set keeps the teacher's questions with the reference solutions. No GPU."""
import importlib.util

import pytest

from team11 import formatting

spec = importlib.util.spec_from_file_location(
    "make_subset_refs_data", formatting.find_repo_root() / "scripts" / "make_subset_refs_data.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)


def ref(i):
    return {"id": f"gsm8k-train-{i:05d}", "completion": [{"role": "assistant", "content": f"reference {i}"}]}


def teacher(i):
    return {"id": f"gsm8k-train-{i:05d}", "completion": [{"role": "assistant", "content": f"teacher {i}"}]}


def test_keeps_teacher_questions_with_reference_solutions_in_teacher_order():
    refs = [ref(i) for i in range(5)]
    out = sr.subset(refs, [teacher(1), teacher(3), teacher(4)])
    assert [r["id"] for r in out] == ["gsm8k-train-00001", "gsm8k-train-00003", "gsm8k-train-00004"]
    assert [r["completion"][0]["content"] for r in out] == ["reference 1", "reference 3", "reference 4"]


def test_unknown_or_duplicate_teacher_ids_fail():
    refs = [ref(i) for i in range(3)]
    with pytest.raises(ValueError, match="not in the reference file"):
        sr.subset(refs, [teacher(7)])
    with pytest.raises(ValueError, match="duplicate"):
        sr.subset(refs, [teacher(1), teacher(1)])

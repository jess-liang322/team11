"""eval_all.py and compare_methods.py must never treat an incomplete or earlier result as final."""
import importlib.util
import json
from pathlib import Path

import pytest

from team11.formatting import find_repo_root

ROOT = find_repo_root(__file__)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_all = load_script("eval_all")
compare = load_script("compare_methods")


def test_committed_test_summaries_are_complete():
    found = 0
    for ev in ("gsm8k", "mmlu"):
        for path in (ROOT / "results" / ev).glob("*/test_summary.json"):
            assert eval_all.summary_problems(json.loads(path.read_text()), ev) == [], path
            found += 1
    assert found > 0


def test_quick_check_summary_is_not_done(tmp_path):
    folder = tmp_path / "results" / "gsm8k" / "m"
    folder.mkdir(parents=True)
    summary = {"n": 50, "split": "test", "settings": {"limit": 50, "max_new_tokens": 512, "batch_size": 128}}
    (folder / "test_summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="not a complete test evaluation"):
        eval_all.is_done(tmp_path, "gsm8k", "m")
    assert eval_all.is_done(tmp_path, "gsm8k", "missing") is False


def write_rows(root, ev, name, n):
    folder = Path(root) / "results" / ev / name
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "test.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps({"id": f"q{i}", "correct": 1, "n_tokens": 90}) + "\n")


def test_final_model_needs_the_final_step(tmp_path):
    for ev, n in compare.N_QUESTIONS.items():
        write_rows(tmp_path, ev, "qlora_lr0.0002_s0-step87", n)
    assert compare.final_model(tmp_path, "qlora", 2e-4, 0) is None  # step 87 is not a stand-in
    for ev, n in compare.N_QUESTIONS.items():
        write_rows(tmp_path, ev, "qlora_lr0.0002_s0-step435", n)
    assert compare.final_model(tmp_path, "qlora", 2e-4, 0) == "qlora_lr0.0002_s0-step435"


def test_final_model_rejects_incomplete_answers(tmp_path):
    write_rows(tmp_path, "gsm8k", "lora_lr0.0002_s1-step435", 50)
    write_rows(tmp_path, "mmlu", "lora_lr0.0002_s1-step435", compare.N_QUESTIONS["mmlu"])
    with pytest.raises(ValueError, match="expected 1319"):
        compare.final_model(tmp_path, "lora", 2e-4, 1)

"""scripts/check_mmlu_harness.py: reading harness logs and spotting prompt differences. No downloads."""
import importlib.util
import json

import pytest

from team11 import formatting, mmlu

spec = importlib.util.spec_from_file_location(
    "check_mmlu_harness", formatting.find_repo_root() / "scripts" / "check_mmlu_harness.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

ROW = {"question": " What is 2 + 2? ", "subject": "elementary_mathematics",
       "choices": ["3", "4", "5", "22"], "answer": 1}


def harness_line(prompt, logps):
    """One line in the format lm_eval --log_samples writes (scores are saved as strings)."""
    return json.dumps({
        "doc": ROW,
        "arguments": {f"gen_args_{i}": {"arg_0": prompt, "arg_1": f" {letter}"} for i, letter in enumerate("ABCD")},
        "filtered_resps": [[str(lp), "False"] for lp in logps],
    }) + "\n"


def test_reads_harness_samples(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "samples_mmlu_elementary_mathematics_2026.jsonl").write_text(
        harness_line("PROMPT", [-3.0, -0.5, -2.0, -4.0]))
    [s] = check.load_harness_samples(tmp_path)
    assert s["prompt"] == "PROMPT"
    assert s["logp"] == [-3.0, -0.5, -2.0, -4.0]
    assert s["doc"]["subject"] == "elementary_mathematics"


def test_no_samples_is_a_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="log_samples"):
        check.load_harness_samples(tmp_path)


def test_first_difference():
    assert check.first_difference("abc", "abc") is None
    assert check.first_difference("abc", "abd") == 2
    assert check.first_difference("abc", "abc\n") == 3  # a missing trailing newline counts


def test_our_prompt_vs_a_slightly_different_one():
    dev = [dict(ROW, question=f"Dev {i}?") for i in range(5)]
    [ours] = mmlu.build_prompts([ROW], dev, shots=5)
    assert check.first_difference(ours, ours) is None
    changed = ours.replace("\n\n", "\n", 1)  # e.g. one blank line missing after the header
    assert check.first_difference(ours, changed) is not None

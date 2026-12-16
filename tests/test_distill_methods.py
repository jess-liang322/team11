"""Dec 6 follow-up: the per-method table (GSM8K reference answers vs Qwen3-1.7B's answers). No GPU."""
import importlib.util
import json

import pytest

from team11 import formatting

ROOT = formatting.find_repo_root(__file__)
spec = importlib.util.spec_from_file_location("compare_distill_methods", ROOT / "scripts" / "compare_distill_methods.py")
cdm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cdm)

HEADER = ("method,model,seed,step,gsm8k,mmlu,mmlu_letter_mass,gsm8k_change,gsm8k_change_lo,gsm8k_change_hi,"
          "mmlu_change,mmlu_change_lo,mmlu_change_hi\n")


def write_results(root, ev, name, correct, tokens=None):
    folder = root / "results" / ev / name
    folder.mkdir(parents=True)
    with open(folder / "test.jsonl", "w") as f:
        for i, c in enumerate(correct):
            f.write(json.dumps({"id": f"q{i}", "correct": c}) + "\n")
    summary = {"n": len(correct), "accuracy": sum(correct) / len(correct)}
    if tokens is not None:
        summary["mean_new_tokens"] = tokens
    (folder / "test_summary.json").write_text(json.dumps(summary))


@pytest.fixture
def fake_repo(tmp_path):
    (tmp_path / "results").mkdir()
    for method, main in cdm.MAIN.items():
        (tmp_path / "results" / f"main_{method}.csv").write_text(
            HEADER + f"{method},{main},0,435,48.0,46.0,1.0,-8.0,-10.0,-6.0,-1.0,-1.5,-0.5\n")
        write_results(tmp_path, "gsm8k", main, [1, 0, 0, 0], tokens=98.0)
    for base, gsm, mmlu in (("base-bf16", [1, 1, 0, 0], [1, 0]), ("base-4bit", [1, 0, 0, 0], [0, 0])):
        write_results(tmp_path, "gsm8k", base, gsm, tokens=190.0)
        write_results(tmp_path, "mmlu", base, mmlu)
    # LoRA has a 1.7B-answers run at two steps (only the last counts); full FT has one; QLoRA has none yet.
    for name, gsm in (("distill1.7b-lora_lr0.0002_s0-step87", [0, 0, 0, 0]),
                      ("distill1.7b-lora_lr0.0002_s0-step364", [1, 1, 1, 0]),
                      ("distill1.7b-full_lr1e-05_s0-step364", [1, 1, 1, 1])):
        write_results(tmp_path, "gsm8k", name, gsm, tokens=225.0)
        write_results(tmp_path, "mmlu", name, [1, 0])
    return tmp_path


def test_each_method_is_compared_with_its_own_untrained_start(fake_repo):
    table = cdm.compare(fake_repo)
    assert table["full"]["baseline"] == table["lora"]["baseline"] == "base-bf16"
    assert table["qlora"]["baseline"] == "base-4bit"
    assert table["qlora"]["baseline_gsm8k"] == 25.0


def test_latest_checkpoint_of_the_1_7b_run_is_used(fake_repo):
    lora = cdm.compare(fake_repo)["lora"]["1.7b"]
    assert lora["model"] == "distill1.7b-lora_lr0.0002_s0-step364"
    assert lora["gsm8k"] == 75.0
    assert lora["gsm8k_change"][0] == 25.0   # 75% vs untrained bf16's 50%, paired
    assert lora["mean_new_tokens"] == 225.0


def test_main_runs_come_from_the_team_table_and_missing_runs_are_marked(fake_repo):
    table = cdm.compare(fake_repo)
    assert table["full"]["refs"]["gsm8k_change"] == [-8.0, -10.0, -6.0]
    assert table["full"]["refs"]["mean_new_tokens"] == 98.0
    assert table["qlora"]["1.7b"] == "missing"


def test_a_run_without_mmlu_yet_counts_as_missing(fake_repo):
    import shutil
    shutil.rmtree(fake_repo / "results" / "mmlu" / "distill1.7b-full_lr1e-05_s0-step364")
    assert cdm.compare(fake_repo)["full"]["1.7b"] == "missing"

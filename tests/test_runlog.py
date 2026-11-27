"""results/runs.csv logging. Runs anywhere (off GCP, provisioning is 'unknown')."""
import csv

import pytest

from team11.runlog import COLUMNS, log_run, source_fields


def test_log_run_appends_rows_with_fixed_columns(tmp_path):
    path = tmp_path / "runs.csv"
    log_run("qlora_lr0.0002_s0", "train", 1044.4, path=path, method="qlora", lr="0.0002", seed=0)
    log_run("eval-x", "eval_gsm8k", 10, path=path, result="41.5%")
    rows = list(csv.DictReader(open(path)))
    assert list(rows[0]) == COLUMNS
    assert [r["run_id"] for r in rows] == ["qlora_lr0.0002_s0", "eval-x"]
    assert rows[0]["seconds"] == "1044" and rows[0]["method"] == "qlora"


def test_log_run_rejects_unknown_columns(tmp_path):
    with pytest.raises(ValueError):
        log_run("x", "train", 1, path=tmp_path / "runs.csv", accuracy=0.5)


def test_header_matches_the_committed_file():
    from team11.formatting import find_repo_root
    with open(find_repo_root() / "results" / "runs.csv") as f:
        assert next(csv.reader(f)) == COLUMNS


def test_source_fields():
    ckpt = {"config": {"method": "qlora", "lr": 2e-4, "seed": 1}, "step": 435}
    assert source_fields(ckpt) == dict(method="qlora", model="Qwen3-0.6B (4-bit NF4 + adapter)",
                                       lr="0.0002", seed=1, updates=435)
    assert source_fields({"baseline": "bf16"})["model"] == "Qwen3-0.6B (bf16)"

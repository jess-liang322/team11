"""Dec 6 follow-ups: choosing Qwen3-1.7B must never change how 0.6B runs are loaded or named. No GPU."""
import importlib.util
import re

import pytest

from team11 import formatting, modeling
from team11.runlog import source_fields
from team11.training import TrainConfig

ROOT = formatting.find_repo_root(__file__)


def test_runs_without_a_model_are_qwen3_0_6b():
    # Every checkpoint made before Dec 6 has no model in its config: it must still load as 0.6B.
    cfg = TrainConfig(method="lora", lr=2e-4, extra={"train_file": "x", "max_steps": None})
    assert modeling.model_of(cfg) == (formatting.MODEL_ID, formatting.MODEL_REVISION)


def test_1_7b_is_stored_in_the_config():
    cfg = TrainConfig(method="lora", lr=2e-4, extra=modeling.model_extra("1.7b"))
    assert modeling.model_of(cfg) == modeling.MODELS["1.7b"]
    assert modeling.model_of(TrainConfig(**cfg.to_dict())) == modeling.MODELS["1.7b"]  # survives save/load


def test_1_7b_pin_matches_the_memory_runs():
    text = (ROOT / "scripts" / "memory_run.py").read_text()
    model_id = re.search(r'MODEL_ID = "([^"]+)"', text).group(1)
    revision = re.search(r'MODEL_REVISION = "([^"]+)"', text).group(1)
    assert modeling.MODELS["1.7b"] == (model_id, revision)


@pytest.fixture
def no_gpu(monkeypatch):
    """Replace model loading with a recorder, so load_for_eval can run without NeMo or a GPU."""
    calls = []
    monkeypatch.setattr(modeling, "load_model", lambda cfg, *a: calls.append((cfg, a)) or "MODEL")
    return calls


def test_baseline_names_and_models(no_gpu):
    _, name, info = modeling.load_for_eval(baseline="bf16")
    assert name == "base-bf16"                                      # unchanged for 0.6B
    assert no_gpu[-1][1] == (formatting.MODEL_ID, formatting.MODEL_REVISION)
    _, name, info = modeling.load_for_eval(baseline="4bit", model="1.7b")
    assert name == "base-4bit-1.7b" and no_gpu[-1][0].method == "qlora"
    assert no_gpu[-1][1] == modeling.MODELS["1.7b"] and info["model_id"] == "Qwen/Qwen3-1.7B"
    with pytest.raises(ValueError):
        modeling.load_for_eval(baseline="bf16", model="4b")


def test_checkpoint_names(monkeypatch, tmp_path):
    def fake_load_checkpoint(folder, extra):
        cfg = TrainConfig(method="lora", lr=2e-4, extra=extra)
        return "MODEL", cfg, {"config": cfg.to_dict(), "step": 435, "model_id": modeling.model_of(cfg)[0]}

    monkeypatch.setattr(modeling, "load_checkpoint", lambda f: fake_load_checkpoint(f, {}))
    _, name, _ = modeling.load_for_eval(checkpoint=str(tmp_path / "lora_lr0.0002_s0" / "step435"))
    assert name == "lora_lr0.0002_s0-step435"                       # unchanged for 0.6B
    monkeypatch.setattr(modeling, "load_checkpoint", lambda f: fake_load_checkpoint(f, modeling.model_extra("1.7b")))
    _, name, _ = modeling.load_for_eval(checkpoint=str(tmp_path / "lora_lr0.0002_s0" / "step435"))
    assert name == "1.7b-lora_lr0.0002_s0-step435"                  # can't overwrite the 0.6B result


def test_runs_csv_model_column():
    assert source_fields({"baseline": "bf16"})["model"] == "Qwen3-0.6B (bf16)"
    assert source_fields({"baseline": "bf16", "model_id": "Qwen/Qwen3-1.7B"})["model"] == "Qwen3-1.7B (bf16)"
    ckpt = {"config": {"method": "lora", "lr": 2e-4, "seed": 0}, "step": 435, "model_id": "Qwen/Qwen3-1.7B"}
    assert source_fields(ckpt)["model"] == "Qwen3-1.7B"


def test_distillation_data_goes_to_its_own_folders():
    spec = importlib.util.spec_from_file_location("sd", ROOT / "scripts" / "make_self_distill_data.py")
    sd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sd)
    assert sd.output_dirs("0.6b") == ("data/self_distill", "results/self_distill")   # Dec 5 paths unchanged
    assert sd.output_dirs("1.7b") == ("data/distill_1.7b", "results/distill_1.7b")

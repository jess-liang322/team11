"""Shared training settings: identical for every method, reproducible per seed."""
import pytest

from team11.training import (
    TrainConfig, checkpoint_steps, example_order, lr_multiplier, total_steps,
)

N_TRAIN = 6973  # train.jsonl


def test_methods_share_everything_but_method_and_lr():
    a = TrainConfig(method="full", lr=1e-5).to_dict()
    b = TrainConfig(method="qlora", lr=2e-4).to_dict()
    differ = {k for k in a if a[k] != b[k]}
    assert differ == {"method", "lr"}


def test_rejects_unknown_method_and_bad_batch():
    with pytest.raises(ValueError):
        TrainConfig(method="dora", lr=1e-4)
    with pytest.raises(ValueError):
        TrainConfig(method="lora", lr=1e-4, batch_size=10, micro_batch=4)


def test_lora_alpha_is_twice_rank():
    assert TrainConfig(method="lora", lr=2e-4, lora_rank=8).lora_alpha == 16


def test_lr_schedule_warms_up_then_decays_to_zero():
    total, warm = 100, 10
    m = [lr_multiplier(s, total, warm) for s in range(total)]
    assert m[0] == pytest.approx(0.1)            # first step: 1/10 of peak
    assert max(m) == pytest.approx(m[9])         # peak right after warm-up
    assert all(a >= b for a, b in zip(m[9:], m[10:]))   # then never increases
    assert m[-1] == pytest.approx(0.01)          # last step: almost zero


def test_example_order_is_reproducible_and_seed_dependent():
    assert example_order(50, 1, seed=0) == example_order(50, 1, seed=0)
    assert example_order(50, 1, seed=0) != example_order(50, 1, seed=1)
    assert sorted(example_order(50, 1, seed=0)) == list(range(50))   # each example once per epoch


def test_fractional_epoch_for_lr_sweep():
    order = example_order(N_TRAIN, 1 / 3, seed=0)
    assert len(order) == round(N_TRAIN / 3) and len(set(order)) == len(order)


def test_one_epoch_step_count_and_checkpoints():
    cfg = TrainConfig(method="qlora", lr=2e-4)
    steps = total_steps(N_TRAIN, cfg)
    assert steps == N_TRAIN // 16 == 435
    assert checkpoint_steps(steps, cfg.checkpoints) == [87, 174, 261, 348, 435]

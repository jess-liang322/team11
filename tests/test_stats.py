import pytest

from team11.stats import bootstrap_ci, pair_by_id, paired_bootstrap


def test_bootstrap_ci_contains_accuracy():
    acc, lo, hi = bootstrap_ci([1, 0] * 500)
    assert acc == 0.5
    assert lo < 0.5 < hi
    assert 0.02 < hi - lo < 0.08  # ~ +-3 points for 1,000 questions at 50%


def test_bootstrap_is_reproducible():
    data = [1, 0, 0, 1, 1] * 100
    assert bootstrap_ci(data) == bootstrap_ci(data)


def test_identical_models_have_zero_difference():
    data = [1, 0, 1, 1, 0] * 200
    assert paired_bootstrap(data, data) == (0.0, 0.0, 0.0)


def test_pairing_beats_unpaired_when_models_agree_mostly():
    # Two models that agree on all but 20 of 1,319 questions: the paired CI is tight.
    a = [1] * 600 + [0] * 719
    b = a.copy()
    for i in range(20):
        b[i] = 0
    diff, lo, hi = paired_bootstrap(a, b)
    assert diff == pytest.approx(20 / 1319)
    assert hi - lo < 0.02


def test_pair_by_id_orders_and_checks_ids():
    ra = [{"id": "q2", "correct": 1}, {"id": "q1", "correct": 0}]
    rb = [{"id": "q1", "correct": 1}, {"id": "q2", "correct": 1}]
    assert pair_by_id(ra, rb) == ([0, 1], [1, 1])
    with pytest.raises(ValueError):
        pair_by_id(ra, [{"id": "q1", "correct": 1}])

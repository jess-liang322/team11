"""Bootstrap confidence intervals over test questions (HW3 convention: 95% percentile bootstrap).

bootstrap_ci        accuracy of one model, with a 95% interval
paired_bootstrap    difference between two models graded on the SAME questions.
                    Pairing removes question difficulty from the noise, so the interval is
                    much narrower than comparing two separate intervals. Used for the
                    professor's "close" test: QLoRA within 2 points of LoRA, CI inside +-2.
"""
import numpy as np


def bootstrap_ci(correct, n_boot=10_000, seed=0):
    """correct: list of 0/1 per question. Returns (accuracy, low, high)."""
    x = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def paired_bootstrap(correct_a, correct_b, n_boot=10_000, seed=0):
    """Accuracy of A minus accuracy of B on the same questions, in the same order.
    Returns (difference, low, high); resamples questions, keeping each A/B pair together."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("both models must be graded on the same questions")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    return a.mean() - b.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def pair_by_id(rows_a, rows_b):
    """Line up two lists of graded rows ({"id", "correct"}) by question id; ids must match exactly."""
    a = {r["id"]: r["correct"] for r in rows_a}
    b = {r["id"]: r["correct"] for r in rows_b}
    if a.keys() != b.keys():
        raise ValueError(f"question ids differ: {len(a.keys() ^ b.keys())} not in both")
    ids = sorted(a)
    return [a[i] for i in ids], [b[i] for i in ids]

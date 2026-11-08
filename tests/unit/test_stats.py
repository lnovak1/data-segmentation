"""Paired statistics fixed before training (spec §7.6, D12)."""

import numpy as np
import pytest
import scipy.stats

from segstudy.stats import micro_dice, paired_bootstrap, paired_fold_difference


def test_paired_fold_difference_known_values():
    out = paired_fold_difference([0.80, 0.82, 0.81, 0.83, 0.79], [0.78, 0.81, 0.80, 0.80, 0.78])
    d = np.array([0.02, 0.01, 0.01, 0.03, 0.01])
    half = scipy.stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
    assert out["mean"] == pytest.approx(d.mean()) and out["sd"] == pytest.approx(d.std(ddof=1))
    assert out["lo"] == pytest.approx(d.mean() - half) and out["hi"] == pytest.approx(d.mean() + half)
    assert out["n"] == 5


def test_paired_fold_difference_needs_matching_pairs():
    with pytest.raises(ValueError, match="pairs"):
        paired_fold_difference([0.1, 0.2], [0.1])
    with pytest.raises(ValueError, match="two"):
        paired_fold_difference([0.1], [0.2])


def test_bootstrap_identical_arms_gives_zero_interval():
    c = np.random.default_rng(0).integers(0, 100, (200, 4))
    out = paired_bootstrap(c, c, n_resamples=500)
    assert out["diff"] == out["lo"] == out["hi"] == 0.0 and out["n_resamples"] == 500


def test_bootstrap_detects_a_clear_difference_and_is_seeded():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 50, (300, 4))
    a[:, 0] += 50  # many more true positives
    b = a.copy()
    b[:, 0] -= 40
    b[:, 2] += 40  # the lost true positives become false negatives
    out = paired_bootstrap(a, b, n_resamples=1000)
    assert out["lo"] > 0 and out["lo"] <= out["diff"] <= out["hi"]
    assert out == paired_bootstrap(a, b, n_resamples=1000)
    assert out["diff"] == pytest.approx(micro_dice(a) - micro_dice(b))


def test_micro_dice():
    assert micro_dice(np.zeros((3, 4), int)) == 1.0
    assert micro_dice(np.array([[2, 1, 1, 9], [0, 0, 0, 5]])) == pytest.approx(4 / 6)

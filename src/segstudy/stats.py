"""The study's statistics, fixed before training (spec §7.6; D12).

**Primary result: the difference paired by fold.** For each fold k, both arms train on the same images in
the same order with the same initialisation (D22) and are scored on the same 5,000 test images, so
d_k = Dice(Celo2, k) − Dice(AdamW, k) removes the fold-to-fold variation that both arms share. With n = 5
folds, mean d̄ and sample standard deviation s, the 95% interval is

    d̄ ± t₀.₉₇₅,ₙ₋₁ · s / √n       (Student's t, n − 1 = 4 degrees of freedom).

This interval, not a p-value, is the headline: with five pairs a Wilcoxon signed-rank test cannot reach
p < 0.05 at all, and the t-interval shows the size of the effect together with its uncertainty.

**Secondary: paired bootstrap over test images** (Efron & Tibshirani, *An Introduction to the Bootstrap*,
1993). For the two fold ensembles, the test images are resampled with replacement (10,000 times, fixed
seed); on each resample both arms' micro Dice are computed on the *same* images and differenced. The 2.5th
and 97.5th percentiles of those differences form the interval. It answers "how much could the result move
with other images from the same distribution", which the fold interval does not.

Micro Dice sums the per-image counts first: 2·tp / (2·tp + fp + fn), and 1 when there is nothing to find
and nothing predicted (the convention of :mod:`segstudy.metrics`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.stats

BOOTSTRAP_SEED = 20261107


def micro_dice(counts: np.ndarray) -> float:
    """Micro Dice of N×4 ``[tp, fp, fn, tn]`` counts."""
    tp, fp, fn = np.asarray(counts, np.int64)[:, :3].sum(axis=0)
    den = 2 * tp + fp + fn
    return 1.0 if den == 0 else float(2 * tp / den)


def paired_fold_difference(a: Sequence[float], b: Sequence[float], confidence: float = 0.95) -> dict[str, float]:
    """Mean, standard deviation and t-interval of the paired differences ``a − b`` (one pair per fold)."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} and {len(b)} values: the difference needs pairs, one value per fold for each arm")
    if len(a) < 2:
        raise ValueError("an interval needs at least two folds")
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    n, mean, sd = len(d), float(d.mean()), float(d.std(ddof=1))
    half = float(scipy.stats.t.ppf(0.5 + confidence / 2, n - 1)) * sd / np.sqrt(n)
    return {"mean": mean, "sd": sd, "lo": mean - half, "hi": mean + half, "n": n, "confidence": confidence}


def paired_bootstrap(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = 0.95,
    chunk: int = 500,
) -> dict[str, float]:
    """Percentile interval of micro Dice(a) − micro Dice(b) over resampled images (paired: same images)."""
    a, b = np.asarray(counts_a, np.int64), np.asarray(counts_b, np.int64)
    if a.shape != b.shape:
        raise ValueError(f"counts of shape {a.shape} and {b.shape}: the images must be the same")
    rng = np.random.Generator(np.random.PCG64(seed))
    diffs = []
    for s in range(0, n_resamples, chunk):
        idx = rng.integers(0, len(a), (min(chunk, n_resamples - s), len(a)))

        def dice(c: np.ndarray, idx: np.ndarray = idx) -> np.ndarray:
            tp, fp, fn = (c[:, k][idx].sum(axis=1) for k in range(3))
            den = 2 * tp + fp + fn
            return np.where(den == 0, 1.0, 2 * tp / np.maximum(den, 1))

        diffs.append(dice(a) - dice(b))
    all_diffs = np.concatenate(diffs)
    tail = (1 - confidence) / 2 * 100
    lo, hi = np.percentile(all_diffs, [tail, 100 - tail])
    return {
        "diff": micro_dice(a) - micro_dice(b),
        "lo": float(lo),
        "hi": float(hi),
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence": confidence,
    }

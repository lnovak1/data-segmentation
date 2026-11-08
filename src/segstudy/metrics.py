"""Pixel-level segmentation metrics (spec §6).

Every metric comes from four counts per image — true/false positives/negatives at the threshold 0.5 —
taken over the **non-ignored** pixels only (label 255 marks crowd regions and padding, D04). Any aggregate
can therefore be recomputed from the saved per-image CSV:

* Dice = 2·tp / (2·tp + fp + fn), IoU = tp / (tp + fp + fn), precision = tp / (tp + fp),
  recall = tp / (tp + fn);
* *micro* scores sum the counts over images first (the headline: test micro Dice, D12); *mean* scores
  average the per-image scores.

Conventions for empty cases (an image with no person and no prediction is a perfect answer): Dice = IoU = 1
when tp + fp + fn = 0; precision = 1 when nothing is predicted; recall = 1 when there is nothing to find.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

IGNORE = 255


def pixel_counts(logits: jax.Array, labels: jax.Array, threshold: float) -> jax.Array:
    """B×4 int32 ``[tp, fp, fn, tn]`` per image over non-ignored pixels; positive when sigmoid(logit) ≥ threshold."""
    pred = logits >= math.log(threshold / (1.0 - threshold))
    valid = labels != IGNORE
    truth = labels == 1
    axes = tuple(range(1, logits.ndim))
    tp = jnp.sum(pred & truth & valid, axis=axes)
    fp = jnp.sum(pred & ~truth & valid, axis=axes)
    fn = jnp.sum(~pred & truth & valid, axis=axes)
    tn = jnp.sum(~pred & ~truth & valid, axis=axes)
    return jnp.stack([tp, fp, fn, tn], axis=-1).astype(jnp.int32)


def _ratio(num: float, den: float) -> float:
    return 1.0 if den == 0 else num / den


def pixel_scores(tp: float, fp: float, fn: float) -> dict[str, float]:
    return {
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
    }


def summarize_pixels(counts: np.ndarray) -> dict[str, dict[str, float]]:
    """``{"micro": scores, "mean": scores}`` from N×4 ``[tp, fp, fn, tn]`` counts."""
    counts = np.asarray(counts, dtype=np.int64)
    tp, fp, fn, _ = counts.sum(axis=0)
    per_image = [pixel_scores(*row[:3]) for row in counts]
    return {
        "micro": pixel_scores(tp, fp, fn),
        "mean": {k: float(np.mean([s[k] for s in per_image])) for k in ("dice", "iou", "precision", "recall")},
    }

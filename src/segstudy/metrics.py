"""Pixel-level segmentation metrics (spec §6).

**Pixel level.** Every metric comes from four counts per image — true/false positives/negatives at the
threshold — so any aggregate can be recomputed from the saved per-image CSV: *micro* scores sum the
counts over images first; *mean* scores average the per-image scores. Conventions for empty cases (an
image with no lesion and no prediction is a perfect answer): Dice = IoU = 1 when tp + fp + fn = 0;
precision = 1 when nothing is predicted; recall = 1 when there is nothing to find.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np


def pixel_counts(logits: jax.Array, masks: jax.Array, threshold: float) -> jax.Array:
    """B×4 int32 ``[tp, fp, fn, tn]`` per image; a pixel is positive when sigmoid(logit) ≥ ``threshold``."""
    pred = logits >= math.log(threshold / (1.0 - threshold))
    truth = masks > 0.5
    axes = tuple(range(1, logits.ndim))
    tp = jnp.sum(pred & truth, axis=axes)
    fp = jnp.sum(pred & ~truth, axis=axes)
    fn = jnp.sum(~pred & truth, axis=axes)
    tn = jnp.sum(~pred & ~truth, axis=axes)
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

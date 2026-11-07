"""Dice + binary cross-entropy over the pixels that count (spec §6; D04).

Labels are 0 (background), 1 (person) or 255 (*ignore*: crowd regions and padding). With v the mask of
non-ignored pixels, y = [label = 1] and p = sigmoid(logit):

* **BCE** with logits, averaged over the non-ignored pixels: Σ v·BCE(logit, y) / Σ v. It gives every pixel
  a well-behaved gradient and is numerically stable on logits.
* **Soft Dice** (Milletari, Navab & Ahmadi, 3DV 2016), pooled over the whole batch with smoothing s = 1:
  (2·Σ v·p·y + s) / (Σ v·p + Σ v·y + s). It scores overlap rather than pixel accuracy, so it is not
  swamped by the many background pixels; pooling the batch keeps it defined on batches without a person.

The loss is ``bce_weight · BCE + dice_weight · (1 − soft Dice)`` (both weights 1). An ignored pixel changes
neither term, so the loss equals the loss with that pixel removed. Float {0, 1} masks also work: they
contain no 255.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

IGNORE = 255


def dice_bce(
    logits: jax.Array, labels: jax.Array, bce_weight: float, dice_weight: float, smooth: float = 1.0
) -> jax.Array:
    """Scalar loss for logits and labels of the same shape (labels 0 / 1 / 255 = ignore)."""
    valid = (labels != IGNORE).astype(logits.dtype)
    target = (labels == 1).astype(logits.dtype)
    bce = jnp.sum(optax.sigmoid_binary_cross_entropy(logits, target) * valid) / jnp.maximum(jnp.sum(valid), 1.0)
    p = jax.nn.sigmoid(logits) * valid
    dice = (2.0 * jnp.sum(p * target) + smooth) / (jnp.sum(p) + jnp.sum(target * valid) + smooth)
    return bce_weight * bce + dice_weight * (1.0 - dice)

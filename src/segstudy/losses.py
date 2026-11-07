"""Dice + binary cross-entropy (spec §7), the loss of dentseg's ``DiceBCELoss``.

* **BCE** with logits (numerically stable) gives every pixel a well-behaved gradient.
* **Soft Dice** = (2·Σ(p·y) + s) / (Σp + Σy + s) over the **whole batch**, smoothing s = 1. It counters
  the extreme class imbalance (lesions cover well under 1% of a panoramic) because it scores overlap,
  not pixel accuracy; pooling the batch keeps it defined on crops without a lesion.

The loss is ``bce_weight · BCE + dice_weight · (1 − soft Dice)``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax


def dice_bce(logits: jax.Array, masks: jax.Array, bce_weight: float, dice_weight: float,
             smooth: float = 1.0) -> jax.Array:
    """Scalar loss for logits and {0, 1} masks of the same shape."""
    bce = optax.sigmoid_binary_cross_entropy(logits, masks).mean()
    p = jax.nn.sigmoid(logits)
    dice = (2.0 * jnp.sum(p * masks) + smooth) / (jnp.sum(p) + jnp.sum(masks) + smooth)
    return bce_weight * bce + dice_weight * (1.0 - dice)

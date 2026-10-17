"""Dice + binary cross-entropy, the usual loss for small-object segmentation.

* **BCE** (with logits, numerically stable) gives every pixel a well-behaved gradient.
* **Soft Dice** = 1 − 2·Σ(p·y) + s / (Σp + Σy + s), computed over the **whole batch** with
  smoothing s = 1, counteracts the extreme class imbalance (lesions cover well under 1 % of
  a panoramic) because it scores overlap, not pixel accuracy. Pooling the batch keeps the
  term defined on crops with no lesion.

The two terms are weighted 1 : 1. An optional ``valid`` mask excludes pixels (padding,
"ignore" labels) from both terms.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class DiceBCELoss(torch.nn.Module):
    """``bce_weight · BCEWithLogits + dice_weight · (1 − soft Dice)``."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight, self.dice_weight, self.smooth = bce_weight, dice_weight, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        target = target.float()
        if valid is not None:
            logits, target = logits[valid], target[valid]
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum()
        dice = (2 * inter + self.smooth) / (prob.sum() + target.sum() + self.smooth)
        return self.bce_weight * bce + self.dice_weight * (1 - dice)

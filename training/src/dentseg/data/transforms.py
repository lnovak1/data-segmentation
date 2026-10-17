"""Training augmentations, applied jointly to the X-ray crop and its mask.

Panoramic X-rays vary mostly in patient positioning and exposure, so the augmentations are
deliberately mild and anatomically plausible:

* ``RandomHorizontalFlip(0.5)`` — left/right dentition are mirror images of each other;
* ``RandomAffine(degrees=7, scale=(0.9, 1.1))`` — small head tilt and magnification changes
  (the mask is resampled with nearest neighbour, so it stays binary);
* ``ColorJitter(brightness=0.2, contrast=0.2)`` and ``RandomGamma(0.8, 1.25)`` — exposure
  and detector differences; these touch the image only, never the mask.

No vertical flips or large rotations: they would create anatomy that never occurs.
"""
from __future__ import annotations

from typing import Any, Callable

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2


class RandomGamma(v2.Transform):
    """Gamma correction with γ drawn uniformly from ``[low, high]``, applied to images only."""

    def __init__(self, low: float = 0.8, high: float = 1.25) -> None:
        super().__init__()
        self.low, self.high = low, high

    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        return {"gamma": float(torch.empty(1).uniform_(self.low, self.high))}

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        if isinstance(inpt, tv_tensors.Image):
            return v2.functional.adjust_gamma(inpt, params["gamma"])
        return inpt


def build_train_transforms() -> Callable:
    """The joint image+mask augmentation pipeline described in the module docstring."""
    return v2.Compose([
        v2.RandomHorizontalFlip(0.5),
        v2.RandomAffine(degrees=7, scale=(0.9, 1.1)),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        RandomGamma(0.8, 1.25),
    ])

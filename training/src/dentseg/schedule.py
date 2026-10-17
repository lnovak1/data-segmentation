"""The learning-rate schedule shared by every optimizer: linear warmup, then cosine decay to 0.

This is the schedule of the Celo2 paper's language-model experiments (Moudgil et al., ICLR
2026: 5 % linear warmup, then cosine decay to zero). Using the *same* schedule for AdamW and
for every Celo2 variant means differences between arms come from the update rule, not the
schedule. Celo2 has no learned schedule of its own (it dropped training-progress features
"since we defer step-size tuning to the practitioner").

With ``W = max(1, round(total_steps · warmup_frac))``::

    factor(s) = (s + 1) / W                                   for s < W
    factor(s) = ½ · (1 + cos(π · (s − W) / max(1, T − W)))    otherwise

The optimizer's learning rate at step ``s`` is ``lr · factor(s)``.
"""
from __future__ import annotations

import math

import torch


def warmup_cosine_factor(step: int, total_steps: int, warmup_frac: float = 0.05) -> float:
    """Multiplier of the base learning rate at ``step`` (0-based)."""
    w = max(1, round(total_steps * warmup_frac))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1.0 + math.cos(math.pi * (step - w) / max(1, total_steps - w)))


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int,
                    warmup_frac: float = 0.05) -> torch.optim.lr_scheduler.LambdaLR:
    """A ``LambdaLR`` applying :func:`warmup_cosine_factor`; call ``.step()`` after each optimizer step."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine_factor(s, total_steps, warmup_frac))

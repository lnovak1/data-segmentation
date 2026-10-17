"""AdamW — the classical baseline (Loshchilov & Hutter, "Decoupled Weight Decay
Regularization", ICLR 2019), as implemented by ``torch.optim.AdamW``.

For each parameter θ with gradient g at step t, Adam keeps two exponential moving averages:

    m_t = β₁ m_{t−1} + (1 − β₁) g          first moment: a smoothed gradient (momentum)
    v_t = β₂ v_{t−1} + (1 − β₂) g²         second moment: a per-coordinate gradient scale

Both start at zero, so early on they are biased towards zero; Adam divides by
(1 − β₁ᵗ) and (1 − β₂ᵗ) to correct this (m̂, v̂). The update is

    θ ← θ − lr · ( m̂ / (√v̂ + ε)  +  λ θ )

The λθ term is **decoupled weight decay**: it shrinks the weights directly instead of being
added to the gradient (which Adam's per-coordinate scaling would distort). That is the
difference between AdamW and "Adam with L2".

Defaults and why:

* β₁ = 0.9, β₂ = 0.999, ε = 1e-8 — the values of the AdamW paper and of PyTorch, which the
  Celo2 paper also uses for its AdamW baseline; we keep them so the baseline is standard.
* lr and λ come from the study protocol: lr is swept over ``logspace(-5, -3, 7)``, and λ is
  fixed at 0.1 for every arm (spec 2026-10-17 §8), applied to all parameters.
"""
from __future__ import annotations

from typing import Iterable

import torch


def build(params: Iterable[torch.nn.Parameter], lr: float, weight_decay: float,
          betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> torch.optim.AdamW:
    """A ``torch.optim.AdamW`` with the hyperparameters explained in the module docstring."""
    return torch.optim.AdamW(params, lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)

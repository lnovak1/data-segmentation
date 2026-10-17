"""The gate interface.

A gate is a small ``torch.nn.Module`` that maps a batch of per-element input angles,
shape ``(N, n_inputs)``, to one value per element, z ∈ [−1, 1], shape ``(N,)``. ``GatedCelo2``
turns z into the multiplicative weight s = 1 + z ∈ [0, 2] (spec 2026-10-17 §4.1).
"""
from __future__ import annotations

import torch


class Gate(torch.nn.Module):
    """Abstract gate: ``forward(angles (N, n_inputs)) -> z (N,)`` with z ∈ [−1, 1]."""

    n_inputs: int = 2

    def forward(self, angles: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError


class IdentityGate(Gate):
    """z = 0 everywhere, i.e. s = 1: leaves Celo2's update unchanged (used in tests)."""

    def __init__(self, n_inputs: int = 2) -> None:
        super().__init__()
        self.n_inputs = n_inputs

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        return torch.zeros(angles.shape[0], dtype=angles.dtype, device=angles.device)

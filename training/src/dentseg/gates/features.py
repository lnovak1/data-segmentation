"""Per-element gate inputs, built only from quantities Celo2 already computes.

For a weight tensor (in Celo2's JAX layout) the gate sees, for every element i:

* qubit 0 ← u_i, Celo2's final update (after Newton–Schulz and RMS normalisation);
* qubit 1 ← g_i, the clipped gradient Celo2 used;
* qubit 2 ← m_i, Celo2's momentum at β = 0.9 after this step (3-qubit gates only).

Each input is first divided by its **whole-tensor** RMS, x / √(mean(x²) + 1e−12), so the
gate is blind to the tensor's overall scale (which differs by orders of magnitude between
layers), and then mapped to a rotation angle

    a = 2 · atan(x) ∈ (−π, π).

``atan`` is smooth, monotone and bounded, so a typical element (|x| ≈ 1) lands near ±π/2,
in the middle of the angle range, and outliers saturate instead of wrapping around the
circle. An all-zero tensor (e.g. a gradient that is exactly 0) maps to angle 0 with no NaN.
"""
from __future__ import annotations

import torch


def rms_normalise(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """``x`` divided by its whole-tensor RMS (zero stays zero)."""
    return x * torch.rsqrt(x.square().mean() + eps)


def to_angles(x: torch.Tensor) -> torch.Tensor:
    """``2 · atan(x)``: a smooth, bounded map from ℝ to (−π, π)."""
    return 2 * torch.atan(x)


def gate_angles(step: torch.Tensor, grad: torch.Tensor, mom: torch.Tensor, n_inputs: int) -> torch.Tensor:
    """``(step.numel(), n_inputs)`` angles with columns [u, g, m][:n_inputs]."""
    columns = [step, grad, mom][:n_inputs]
    return torch.stack([to_angles(rms_normalise(c.reshape(-1))) for c in columns], dim=1)

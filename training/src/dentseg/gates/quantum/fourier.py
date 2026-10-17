"""The circuit's exact Fourier form — the bridge between simulator and quantum hardware.

The fact (Schuld, Sweke & Meyer, "Effect of data encoding on the expressive power of
variational quantum machine-learning models", Phys. Rev. A 103, 032430, 2021): when each
input a_k enters a circuit through exactly one rotation RY(a_k), whose generator has
eigenvalues ±½, the expectation value is a trigonometric polynomial with frequencies
{−1, 0, +1} in every input. Written with real functions:

    z(a) = Σ_c  w_c · ∏_k  B_{c_k}(a_k),      B_0 = 1,  B_1 = cos,  B_2 = sin,

with one real coefficient w_c per multi-index c ∈ {0, 1, 2}^d: **3^d terms** (9 for two
qubits, 27 for three). The trainable angles φ only decide the coefficients w.

Why it matters:

* **Hardware.** A trained gate is a fixed function, so it can be *measured* on a quantum
  processor on a grid of input angles and the 3^d coefficients fitted by least squares
  (:func:`fit_coefficients`). The training run then uses :class:`FourierGate` with the
  hardware coefficients — the function the chip actually computes, noise included —
  instead of calling the QPU 14 million times per step (spec 2026-10-17 §6).
* **Verification.** Fitting the simulator's output must reproduce the circuit exactly
  (to 1e-6), which tests the simulator, the fit and the claim above at once.
* **Honesty.** It makes explicit what the circuit is: a constrained parameterisation of a
  27-term trigonometric polynomial. Research question RQ3 tests whether that constraint
  helps, against a classical gate.

Term order: index = Σ_k c_k · 3^k, so qubit 0's factor varies fastest. Grids are axis
midpoints a_j = −π + (j + ½)·2π/K with K = 16 (2 inputs, 256 points) or K = 8 (3 inputs, 512
points); K ≥ 3 points per axis suffice for frequencies ≤ 1, and the larger grid averages
hardware shot noise.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from dentseg.gates.base import Gate

GRID_POINTS = {1: 16, 2: 16, 3: 8}


def fourier_features(angles: torch.Tensor) -> torch.Tensor:
    """``(N, d)`` angles → ``(N, 3**d)`` products of {1, cos, sin}, qubit 0 fastest."""
    feats = torch.ones(angles.shape[0], 1, dtype=angles.dtype, device=angles.device)
    for k in range(angles.shape[1]):
        a = angles[:, k]
        basis = torch.stack([torch.ones_like(a), torch.cos(a), torch.sin(a)], dim=1)  # (N, 3)
        feats = (basis[:, :, None] * feats[:, None, :]).reshape(angles.shape[0], -1)
    return feats


def angle_grid(d: int) -> torch.Tensor:
    """Midpoint grid on (−π, π)^d, float64, qubit 0 varying fastest."""
    k = GRID_POINTS[d]
    axis = -math.pi + (torch.arange(k, dtype=torch.float64) + 0.5) * (2 * math.pi / k)
    return torch.cartesian_prod(*([axis] * d)).reshape(-1, d).flip(1) if d > 1 else axis[:, None]


def fit_coefficients(angles: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Least-squares Fourier coefficients (float64, shape ``(3**d,)``) of samples ``z(angles)``."""
    a = fourier_features(angles.double())
    return torch.linalg.lstsq(a, z.double()[:, None]).solution[:, 0]


def fit_report(angles: torch.Tensor, z: torch.Tensor, coeffs: torch.Tensor, z_reference: torch.Tensor | None = None,
               coeffs_reference: torch.Tensor | None = None) -> dict:
    """How well ``coeffs`` explain ``z``, and (optionally) how far ``z``/``coeffs`` are from a reference."""
    z = z.double()
    pred = fourier_features(angles.double()) @ coeffs.double()
    ss_res = float(((z - pred) ** 2).sum())
    ss_tot = float(((z - z.mean()) ** 2).sum())
    report = {"r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
              "rmse_fit": math.sqrt(ss_res / len(z)), "n_points": len(z)}
    if z_reference is not None:
        report["rmse_vs_reference"] = float(((z - z_reference.double()) ** 2).mean().sqrt())
    if coeffs_reference is not None:
        report["coef_l2_distance"] = float(torch.linalg.vector_norm(coeffs.double() - coeffs_reference.double()))
    return report


class FourierGate(Gate):
    """A gate defined by Fourier coefficients: ``clamp(features(a) · w, −1, 1)``.

    The clamp is a no-op for coefficients fitted from the simulator; it only bounds a noisy
    hardware fit to the range a real ⟨Z⟩ can take.
    """

    def __init__(self, coefficients: torch.Tensor) -> None:
        super().__init__()
        coefficients = torch.as_tensor(coefficients, dtype=torch.float64)
        self.n_inputs = round(math.log(coefficients.numel()) / math.log(3))
        if 3 ** self.n_inputs != coefficients.numel():
            raise ValueError(f"{coefficients.numel()} coefficients is not a power of 3")
        # float32 buffer (moves with the module, also to Apple MPS, which has no float64) plus an
        # exact float64 copy for float64 inputs (verification and fitting).
        self.register_buffer("coefficients", coefficients.float())
        self.coefficients64 = coefficients

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        if angles.dtype == torch.float64:
            w = self.coefficients64.to(angles.device)
        else:
            w = self.coefficients.to(device=angles.device)
            angles = angles.float()
        return (fourier_features(angles) @ w).clamp(-1.0, 1.0)


def save_coefficients(path: Path, coeffs: torch.Tensor, meta: dict) -> None:
    """Write ``{"n_inputs", "coefficients", "meta"}`` as JSON."""
    coeffs = coeffs.double()
    Path(path).write_text(json.dumps({"n_inputs": round(math.log(coeffs.numel()) / math.log(3)),
                                      "coefficients": coeffs.tolist(), "meta": meta}, indent=1))


def load_coefficients(path: Path) -> tuple[torch.Tensor, dict]:
    """Inverse of :func:`save_coefficients`."""
    raw = json.loads(Path(path).read_text())
    return torch.tensor(raw["coefficients"], dtype=torch.float64), raw.get("meta", {})

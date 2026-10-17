"""Celo2 followed by a frozen gate — the third family of the study (spec 2026-10-17 §4).

Celo2 (:mod:`dentseg.optimizers.celo2`) produces, for each weight tensor with ≥ 2 dims, a
normalised step u with unit RMS over the last two axes (JAX layout). ``GatedCelo2`` changes
exactly one thing, through Celo2's ``post_update`` hook, *after* that normalisation and
*before* the learning rate and weight decay are applied::

    a  = angles(u, g, m)               per-element inputs (dentseg.gates.features)
    z  = gate(a) ∈ [−1, 1]             quantum circuit, classical MLP or Fourier form
    s  = 1 + z ∈ [0, 2]                per-element weight
    ũ  = u ⊙ s
    ũ ← ũ · rsqrt(1e−9 + mean(ũ², last two axes))       restore unit RMS, exactly as Celo2 does
    p ← p − lr · (ũ + wd · p)

Why each piece:

* **s ∈ [0, 2] never flips a sign.** The gate can weaken or strengthen each element of
  Celo2's direction, but never reverse it.
* **The RMS restore keeps the step size identical to Celo2's.** Without it, any gain could
  simply be a disguised learning-rate change; with it, gated and plain Celo2 take steps of
  the same size and differ only in direction. (If a gate closes a whole slice, s ≈ 0, the
  1e−9 in the restore keeps the step small instead of blowing rounding noise up to unit RMS.)
* **1-D parameters are untouched:** biases and BatchNorm still use Celo2's AdamW branch.

With ``gate=None`` the optimizer is bit-for-bit plain Celo2. With a gate returning z ≡ 0 it
equals Celo2 to ~1e−7 (not bit-for-bit: the restore re-normalises a step whose RMS is already
1 up to float rounding).

For gate pre-training (``record_hyper=True``) the inputs and the un-gated step of every
tensor are kept, so that :mod:`dentseg.gates.pretrain` can recompute the gated step with
gradients enabled once the next gradient is known (hypergradient descent).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from dentseg.gates.base import Gate
from dentseg.gates.features import gate_angles
from dentseg.optimizers.celo2 import Celo2, UpdateContext

HIST_BINS = 40


def restore_rms(x: torch.Tensor) -> torch.Tensor:
    """``x`` rescaled to unit RMS over its last two axes (Celo2's output normaliser)."""
    return x * torch.rsqrt(1e-9 + x.square().mean(dim=(-2, -1), keepdim=True))


class GatedCelo2(Celo2):
    """Celo2 whose normalised update is re-weighted by a frozen gate (see module docstring)."""

    def __init__(self, params, lr: float, weight_decay: float = 0.0, *, gate: Gate | None,
                 record_hyper: bool = False, param_names: dict | None = None, **celo2_kwargs) -> None:
        super().__init__(params, lr, weight_decay, **celo2_kwargs)
        self.gate = gate
        self.record_hyper = record_hyper
        self.param_names = param_names or {}
        self.records: dict[torch.nn.Parameter, tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_s: dict[torch.nn.Parameter, torch.Tensor] = {}
        self._hists: dict[str, np.ndarray] = {}
        self._reset_stats()
        if gate is not None:
            first = next((p for g in self.param_groups for p in g["params"]), None)
            if first is not None:
                gate.to(first.device)

    def _reset_stats(self) -> None:
        self._sum = self._sumsq = 0.0
        self._count = self._below = self._above = 0

    def post_update(self, step: torch.Tensor, ctx: UpdateContext) -> torch.Tensor:
        if self.gate is None:
            return step
        angles = gate_angles(step, ctx.grad, ctx.mom, self.gate.n_inputs)
        if self.record_hyper:
            self.records[ctx.param] = (angles.detach(), step.detach())
        s = (1 + self.gate(angles).to(step.dtype)).view_as(step)
        # Statistics stay on the device; they are read back only in stats() (every 50 steps),
        # so the step itself never waits for the GPU.
        self._sum = self._sum + s.sum()
        self._sumsq = self._sumsq + s.square().sum()
        self._count += s.numel()
        self._below = self._below + (s < 0.5).sum()
        self._above = self._above + (s > 1.5).sum()
        self._last_s[ctx.param] = s.detach()
        return restore_rms(step * s)

    def accumulate_hypergradient(self, next_grads: dict, lr: float) -> float:
        """Add ∂L(θ_{t+1})/∂φ of the last recorded step to the gate's ``.grad``; return the summed surrogate.

        ``next_grads`` maps each parameter to its gradient at θ_{t+1} (PyTorch layout); ``lr`` is
        the learning rate the recorded step was taken with. Recomputes the gated step one tensor
        at a time with gradients enabled, so autograd memory is bounded by the largest tensor.
        """
        from dentseg.gates.pretrain import surrogate_hyperloss
        from dentseg.optimizers.celo2 import to_jax_layout

        total = 0.0
        with torch.enable_grad():
            for p, (angles, step) in self.records.items():
                grad = next_grads.get(p)
                if grad is None:
                    continue
                j = surrogate_hyperloss(self.gate, angles, step, to_jax_layout(grad).to(step.dtype), lr)
                j.backward()
                total += float(j.detach())
        self.records = {}
        return total

    # ------------------------------------------------------------------ optional protocol
    def stats(self) -> dict[str, float]:
        """Gate statistics since the previous call (then reset)."""
        n = max(self._count, 1)
        mean = float(self._sum) / n
        out = {"s_mean": mean, "s_std": max(float(self._sumsq) / n - mean * mean, 0.0) ** 0.5,
               "frac_s_below_0_5": float(self._below) / n, "frac_s_above_1_5": float(self._above) / n}
        self._reset_stats()
        return out

    def provenance(self) -> dict:
        out = {"celo2_theta_sha256": super().provenance()["celo2_theta_sha256"]}
        if self.gate is not None:
            out = {"gate_kind": getattr(self.gate, "kind", type(self.gate).__name__),
                   "gate_n_inputs": self.gate.n_inputs, "gate_sha256": getattr(self.gate, "sha256", None), **out}
        return out

    def save_snapshot(self, run_dir: Path, fraction: float) -> None:
        """Add a 40-bin histogram of s ∈ [0, 2] per parameter tensor to ``run_dir/gate_hist.npz``."""
        tag = f"f{round(fraction * 100):03d}"
        for p, s in self._last_s.items():
            name = self.param_names.get(p, f"param{id(p)}")
            self._hists[f"{tag}__{name}"] = torch.histc(s.float().cpu(), bins=HIST_BINS, min=0.0, max=2.0).numpy()
        np.savez(Path(run_dir) / "gate_hist.npz", **self._hists)

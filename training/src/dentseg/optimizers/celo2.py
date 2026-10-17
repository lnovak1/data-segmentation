"""Celo2 — a learned optimizer — ported line by line from the official JAX/Optax code.

Reference: Moudgil, Knyazev & Belilovsky, "Celo2: Towards Learned Optimization Free Lunch",
ICLR 2026 (arXiv:2602.19142). Source of truth: ``celo2_optax.py`` in github.com/amoudgl/celo2
at commit ``bb7fd561872f427ce47f97bc97992de009d5b313`` (MIT licence; parts adapted from
google/learned_optimization, Apache-2.0). Weights: :mod:`dentseg.optimizers.celo2_checkpoint`.
``tests/optimizers/test_celo2_matches_jax.py`` proves this port reproduces the official
updates to a relative error of 1e-5 over 50 steps.

What a learned optimizer is
---------------------------
A hand-designed optimizer (SGD, Adam) is a fixed formula from gradient statistics to an
update. Celo2 keeps the *statistics* of classical optimizers but replaces the formula with a
tiny neural network (an MLP: 30 inputs → 8 → 8 → 3, ReLU), applied independently to every
coordinate of every weight tensor. The MLP's weights were *meta-trained* by the authors so
that the training runs it produces reach low loss; we use them frozen.

The update for one weight tensor p (≥ 2 dims) with gradient g, at every step:

1. **Clip** the gradient elementwise to [−1000, 1000].
2. **Accumulate statistics** (exponential moving averages, no bias correction):

   * momentum at three decays β ∈ (0.9, 0.99, 0.999):  m ← β·m + (1−β)·g
   * one second moment at decay 0.95:                  rms ← 0.95·rms + 0.05·g²
   * Adafactor-style *factored* second moments (Shazeer & Stern, ICML 2018) at decays
     (0.9, 0.99, 0.999): instead of a full g² average they keep a per-row and a per-column
     average (``v_row``, ``v_col``) over the two largest axes, and rebuild a normalised
     gradient ``fac_g`` from them.

3. **Build 30 features per coordinate** (table below), each normalised by its RMS over the
   last two axes of p.
4. **Run the MLP.** Only output 0, the *direction*, is used (the official ``exp_mult = 0``
   switches the magnitude output off: "using only the direction coefficient from the MLP
   update is sufficient").
5. **Orthogonalise** the direction with 5 Newton–Schulz iterations over the last two axes
   (quintic coefficients 3.4445, −4.7750, 2.0315, as in the Muon optimizer), which pushes
   the update matrix towards the nearest semi-orthogonal matrix.
6. **Normalise** the update to unit RMS over the last two axes.
7. **Apply** with decoupled weight decay:  p ← p − lr · (step + wd · p).

Parameters with ≤ 1 dim (biases, BatchNorm scales) use a plain AdamW branch with betas
(0.9, 0.95) and eps 1e-8, as the official README does ("AdamW for 1D parameters").

Feature table (order and widths must match the weight file ``w0__0 … w0__13``)::

    #   feature                                           width
    0   g                                                 1
    1   clip(g, −0.1, 0.1)                                1
    2   p                                                 1
    3   m (3 decays)                                      3
    4   rms                                               1
    5   m · rsqrt(rms + 1e-8)                             3
    6   rsqrt(rms + 1e-8)                                 1
    7   fac_g (3 decays)                                  3
    8   g · rsqrt(rms + 1e-8)                             1
    9   v_row broadcast back to p's shape                 3
    10  v_col broadcast back to p's shape                 3
    11  rsqrt(v_row + 1e-8), broadcast                    3
    12  rsqrt(v_col + 1e-8), broadcast                    3
    13  m · row_factor · col_factor                       3
                                                         ---
                                                          30

The one adaptation: weight layout
---------------------------------
JAX/Flax store a convolution kernel as ``(kh, kw, in, out)`` and a dense weight as
``(in, out)``; PyTorch stores them as ``(out, in, kh, kw)`` and ``(out, in)``. Celo2 normalises
and orthogonalises over the **last two** axes, i.e. over the (in, out) matrix of each kernel
tap. Applied naively to PyTorch tensors it would act on 3×3 kernel slices instead. We
therefore permute every ≥ 2-D tensor to the JAX layout (:func:`to_jax_layout`), compute the
update there, and permute back. This is a deliberate, documented choice: Celo2 was
meta-trained only on MLPs and its paper has no CNN results, so how it should treat
convolutions is not specified by the authors.

The ``post_update`` hook
------------------------
:meth:`Celo2.post_update` receives the final normalised step (JAX layout) just before it is
applied. Here it is the identity. It exists so that ``GatedCelo2`` (the quantum / classical
gate study) can subclass Celo2 without touching this port.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch

from dentseg.optimizers.celo2_checkpoint import THETA_SHA256, load_theta

MOMENTUM_DECAYS = (0.9, 0.99, 0.999)
RMS_DECAY = 0.95
ADAFACTOR_DECAYS = (0.9, 0.99, 0.999)
GRAD_CLIP = 1000.0
NS_COEFFS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
NS_EPS = 1e-8


def to_jax_layout(t: torch.Tensor) -> torch.Tensor:
    """PyTorch ``(out, in, *kernel)`` → JAX ``(*kernel, in, out)`` (a view, no copy)."""
    return t.permute(*range(2, t.ndim), 1, 0)


def from_jax_layout(t: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`to_jax_layout`: JAX ``(*kernel, in, out)`` → PyTorch ``(out, in, *kernel)``."""
    n = t.ndim
    return t.permute(n - 1, n - 2, *range(n - 2))


def factored_dims(shape: tuple[int, ...]) -> tuple[int, int] | None:
    """``(d1, d0)``: the second-largest and largest axes (stable for ties); ``None`` below 2 dims."""
    if len(shape) < 2:
        return None
    order = np.argsort(np.asarray(shape), kind="stable")
    return int(order[-2]), int(order[-1])


def _safe_rsqrt(x: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(torch.clamp(x, min=1e-9))


def _second_moment_normalize(x: torch.Tensor, dims: tuple[int, int], eps: float = 1e-9) -> torch.Tensor:
    """``x / RMS(x)`` with the mean of squares taken over ``dims`` (kept for broadcasting)."""
    return x * torch.rsqrt(eps + x.square().mean(dim=dims, keepdim=True))


def newton_schulz(x: torch.Tensor, steps: int = NS_STEPS, eps: float = NS_EPS) -> torch.Tensor:
    """Approximately orthogonalise the matrices formed by the last two axes of ``x``.

    Each iteration maps ``X ← a·X + (b·A + c·A²)·X`` with ``A = X·Xᵀ``; with the coefficients
    above, the singular values of ``X`` (after normalising by its Frobenius norm) are pushed
    towards 1. Wide matrices are processed as-is, tall ones transposed.
    """
    a, b, c = NS_COEFFS
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (torch.linalg.matrix_norm(x, keepdim=True) + eps)
    for _ in range(steps):
        aa = x @ x.transpose(-2, -1)
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x


@dataclass
class UpdateContext:
    """What :meth:`Celo2.post_update` may look at, all in JAX layout (the step's shape).

    ``grad`` is the clipped gradient; ``mom`` the β = 0.9 momentum after this step's update.
    """

    grad: torch.Tensor
    mom: torch.Tensor
    param: torch.nn.Parameter


class Celo2(torch.optim.Optimizer):
    """The Celo2 learned optimizer (see the module docstring for the full algorithm).

    Args:
        params: parameters or parameter groups.
        lr: learning rate (scaled each step by the shared warmup–cosine schedule).
        weight_decay: decoupled weight decay coefficient, for both branches.
        theta: MLP weights; ``None`` loads the pinned official weights.
        orthogonalize: Newton–Schulz on (Celo2) or off (Celo2-base).
        adam_betas, adam_eps: the AdamW branch used for parameters with ≤ 1 dim.
    """

    def __init__(self, params: Iterable, lr: float, weight_decay: float = 0.0, *,
                 theta: dict[str, torch.Tensor] | None = None, orthogonalize: bool = True,
                 adam_betas: tuple[float, float] = (0.9, 0.95), adam_eps: float = 1e-8) -> None:
        defaults = dict(lr=lr, weight_decay=weight_decay, adam_betas=tuple(adam_betas), adam_eps=adam_eps)
        super().__init__(params, defaults)
        self._theta_sha256 = THETA_SHA256 if theta is None else "custom"
        self.theta = load_theta() if theta is None else {k: v.float() for k, v in theta.items()}
        self.orthogonalize = orthogonalize
        self._theta_on: dict[torch.device, dict[str, torch.Tensor]] = {}
        self._decays_on: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    # ------------------------------------------------------------------ hooks / protocol
    def post_update(self, step: torch.Tensor, ctx: UpdateContext) -> torch.Tensor:
        """Last chance to change the normalised step (JAX layout) before it is applied. Identity here."""
        return step

    def provenance(self) -> dict:
        """Which MLP weights produced this run (recorded in ``env.json``)."""
        return {"celo2_theta_sha256": self._theta_sha256}

    # ------------------------------------------------------------------ internals
    def _theta(self, device: torch.device) -> dict[str, torch.Tensor]:
        if device not in self._theta_on:
            self._theta_on[device] = {k: v.to(device) for k, v in self.theta.items()}
        return self._theta_on[device]

    def _decays(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Momentum and Adafactor decay vectors on ``device``, created once (no per-step host copy)."""
        if device not in self._decays_on:
            self._decays_on[device] = (torch.tensor(MOMENTUM_DECAYS, device=device),
                                       torch.tensor(ADAFACTOR_DECAYS, device=device))
        return self._decays_on[device]

    def _init_state(self, p: torch.Tensor, shape: tuple[int, ...]) -> dict:
        state = {"step": 0}
        if len(shape) >= 2:
            d1, d0 = factored_dims(shape)
            row_shape = tuple(s for i, s in enumerate(shape) if i != d0)
            col_shape = tuple(s for i, s in enumerate(shape) if i != d1)
            kw = dict(device=p.device, dtype=torch.float32)
            state.update(mom=torch.zeros(*shape, 3, **kw), rms=torch.zeros(*shape, 1, **kw),
                         v_row=torch.zeros(*row_shape, 3, **kw), v_col=torch.zeros(*col_shape, 3, **kw))
        else:
            state.update(exp_avg=torch.zeros_like(p, memory_format=torch.preserve_format),
                         exp_avg_sq=torch.zeros_like(p, memory_format=torch.preserve_format))
        return state

    def _adamw_step(self, p: torch.Tensor, group: dict, state: dict) -> None:
        """Bias-corrected AdamW, written in the same operation order as ``torch.optim.AdamW``."""
        beta1, beta2 = group["adam_betas"]
        lr, wd, eps = group["lr"], group["weight_decay"], group["adam_eps"]
        state["step"] += 1
        t = state["step"]
        p.mul_(1 - lr * wd)
        state["exp_avg"].lerp_(p.grad, 1 - beta1)
        state["exp_avg_sq"].mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
        bias1, bias2 = 1 - beta1 ** t, 1 - beta2 ** t
        denom = (state["exp_avg_sq"].sqrt() / math.sqrt(bias2)).add_(eps)
        p.addcdiv_(state["exp_avg"], denom, value=-lr / bias1)

    def _celo2_direction(self, p_jax: torch.Tensor, g: torch.Tensor, state: dict) -> torch.Tensor:
        """Steps 2–6 of the algorithm for one ≥ 2-D tensor, in JAX layout; returns the normalised step."""
        shape = tuple(g.shape)
        nd = len(shape)
        dims = (nd - 2, nd - 1)
        d1, d0 = factored_dims(shape)
        dev = g.device
        mom_b, fac_b = self._decays(dev)
        g3 = g.unsqueeze(-1)

        # 2. accumulators
        state["mom"].mul_(mom_b).add_((1 - mom_b) * g3)
        state["rms"].mul_(RMS_DECAY).add_((1 - RMS_DECAY) * g3.square())
        q = g.square() + 1e-30
        state["v_row"].mul_(fac_b).add_((1 - fac_b) * q.mean(dim=d0).unsqueeze(-1))
        state["v_col"].mul_(fac_b).add_((1 - fac_b) * q.mean(dim=d1).unsqueeze(-1))
        m, rms, v_row, v_col = state["mom"], state["rms"], state["v_row"], state["v_col"]

        reduced_d1 = d1 - 1 if d1 > d0 else d1
        row_factor = _safe_rsqrt(v_row / (v_row.mean(dim=reduced_d1, keepdim=True) + 1e-9))
        col_factor = _safe_rsqrt(v_col)
        row_b, col_b = row_factor.unsqueeze(d0), col_factor.unsqueeze(d1)
        fac_g = g3 * row_b * col_b

        # 3. features (order = weight file order w0__0 … w0__13)
        rsqrt = torch.rsqrt(rms + 1e-8)
        row_feat = v_row.unsqueeze(d0).expand(*shape, 3)
        col_feat = v_col.unsqueeze(d1).expand(*shape, 3)
        features = [g3, g3.clamp(-0.1, 0.1), p_jax.unsqueeze(-1), m, rms, m * rsqrt, rsqrt, fac_g, g3 * rsqrt,
                    row_feat, col_feat, torch.rsqrt(row_feat + 1e-8), torch.rsqrt(col_feat + 1e-8),
                    m * row_b * col_b]

        # 4. MLP (first layer split by feature group, exactly like the Haiku module)
        th = self._theta(dev)
        h = th["b0"].expand(*shape, 8).clone()
        for i, f in enumerate(features):
            h = h + _second_moment_normalize(f, dims) @ th[f"w0__{i}"]
        h = torch.relu(h)
        h = torch.relu(h @ th["w1"] + th["b1"])
        out = h @ th["w2"] + th["b2"]
        step = out[..., 0]  # direction; magnitude = exp(0 · out[..., 1]) = 1

        # 5–6. orthogonalise and normalise
        if self.orthogonalize:
            step = newton_schulz(step)
        return _second_moment_normalize(step, dims)

    @torch.no_grad()
    def step(self, closure=None):
        """One optimisation step over every parameter that has a gradient."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim <= 1:
                    if not self.state[p]:
                        self.state[p] = self._init_state(p, tuple(p.shape))
                    self._adamw_step(p, group, self.state[p])
                    continue
                p_jax = to_jax_layout(p)
                g = to_jax_layout(p.grad).float().clamp(-GRAD_CLIP, GRAD_CLIP)
                if not self.state[p]:
                    self.state[p] = self._init_state(p, tuple(g.shape))
                state = self.state[p]
                state["step"] += 1
                step = self._celo2_direction(p_jax.float(), g, state)
                step = self.post_update(step, UpdateContext(grad=g, mom=state["mom"][..., 0], param=p))
                update = from_jax_layout(step).to(p.dtype)
                p.sub_(group["lr"] * (update + group["weight_decay"] * p))
        return loss


def build(params, lr: float, weight_decay: float, orthogonalize: bool = True,
          adam_betas: tuple[float, float] = (0.9, 0.95), adam_eps: float = 1e-8) -> Celo2:
    """Celo2 with the official weights (pinned in :mod:`dentseg.optimizers.celo2_checkpoint`)."""
    return Celo2(params, lr=lr, weight_decay=weight_decay, theta=None, orthogonalize=orthogonalize,
                 adam_betas=tuple(adam_betas), adam_eps=adam_eps)

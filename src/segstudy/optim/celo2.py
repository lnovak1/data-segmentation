"""The Celo2 arm: a learned optimizer (Moudgil, Knyazev & Belilovsky, ICLR 2026; arXiv 2602.19142).

Celo2's update for a parameter is computed by a small MLP whose weights θ_opt were meta-trained by its
authors and are frozen here (``theta.state``, Hugging Face ``amoudgl/celo2``, pinned by SHA-256). We use the
authors' own Optax code (``celo2_optax``, github.com/amoudgl/celo2 at the commit pinned in pyproject.toml),
not a port, so no re-implementation has to be trusted. The rule follows the authors' README, which
``docs/reference/celo2_call.py`` reproduces:

* **Parameters with ≥ 2 dimensions** (conv kernels): ``scale_by_celo2(θ_opt, orthogonalize=True)`` turns the
  gradient and its running statistics into a direction u_t through the MLP, orthogonalised with
  Newton–Schulz iterations over the last two axes; then decoupled weight decay and the schedule:

      θ_t = θ_{t−1} − η_t · ( u_t + λ · θ_{t−1} )

  Flax kernels are (kh, kw, in, out), so "the last two axes" is each kernel tap's in × out matrix, as the
  authors intend; no transpose is needed.
* **1-D parameters** (biases, BatchNorm scale and shift): AdamW with β = (0.9, 0.95) at ``mult_1d`` × η_t,
  as in the README. Orthogonalising a vector is meaningless, which is why Celo2 hands these to AdamW.

Hyperparameters:

* λ = ``weight_decay`` = 0.1 (D13), the same as the AdamW arm.
* ``mult_1d`` = 1.0: the 1-D parameters follow the same schedule as the matrices, with no extra multiplier.
* β = (0.9, 0.95) for the 1-D AdamW: the values in the authors' README example.
* η_t: the shared schedule of :mod:`segstudy.optim.schedule`; the peak η is chosen by the LR screen (D10).
"""

from __future__ import annotations

from pathlib import Path

import jax
import optax
from celo2_optax import load_checkpoint, scale_by_celo2

from segstudy.hashing import sha256_file

BETAS_1D = (0.9, 0.95)


class ThetaError(Exception):
    """``theta.state`` is not the pinned Celo2 weight file."""


def load_theta(path: Path, sha256: str) -> dict:
    """The Celo2 MLP weights, refused unless the file's SHA-256 equals the pinned one."""
    actual = sha256_file(path)
    if actual != sha256:
        raise ThetaError(f"{path}: sha256 {actual} != pinned {sha256}")
    return load_checkpoint(str(path))


def param_labels(params):
    """``"celo2"`` for every parameter with ≥ 2 dimensions, ``"adam"`` for the rest (the README rule)."""
    return jax.tree.map(lambda p: "adam" if p.ndim <= 1 else "celo2", params)


def build_celo2(
    theta: dict, schedule: optax.Schedule, weight_decay: float, mult_1d: float
) -> optax.GradientTransformation:
    """Celo2 on ≥ 2-D parameters, AdamW (0.9, 0.95) at ``mult_1d`` × the schedule on 1-D parameters."""
    return optax.multi_transform(
        {
            "celo2": optax.chain(
                scale_by_celo2(theta, orthogonalize=True),
                optax.add_decayed_weights(weight_decay),
                optax.scale_by_learning_rate(schedule),
            ),
            "adam": optax.adamw(
                lambda step: mult_1d * schedule(step), BETAS_1D[0], BETAS_1D[1], weight_decay=weight_decay
            ),
        },
        param_labels,
    )

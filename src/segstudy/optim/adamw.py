"""The AdamW arm: Adam with decoupled weight decay (Loshchilov & Hutter, ICLR 2019, Algorithm 2).

For every parameter θ with gradient g at step t (all parameters, of any shape):

    m_t = β₁ · m_{t−1} + (1 − β₁) · g_t                 first moment (momentum)
    v_t = β₂ · v_{t−1} + (1 − β₂) · g_t²                second moment (per element)
    m̂_t = m_t / (1 − β₁ᵗ),   v̂_t = v_t / (1 − β₂ᵗ)      bias correction (Kingma & Ba, ICLR 2015)
    θ_t = θ_{t−1} − η_t · ( m̂_t / (√v̂_t + ε) + λ · θ_{t−1} )

The decay term λ·θ is added outside the adaptive scaling: that is what "decoupled" means, and why AdamW
regularises differently from Adam with an L2 penalty.

Hyperparameters:

* β₁ = 0.9, β₂ = 0.999, ε = 1e-8: the defaults of Kingma & Ba (and of Optax). They are the usual choice
  when fine-tuning a pretrained network, so the comparison is against AdamW as it is normally used.
* λ = ``weight_decay`` = 0.1 (D13), the same value as the other arm.
* η_t: the shared schedule of :mod:`segstudy.optim.schedule`; the peak η is chosen by the LR screen (D10).
"""

from __future__ import annotations

import optax

BETAS = (0.9, 0.999)
EPS = 1e-8


def build_adamw(schedule: optax.Schedule, weight_decay: float) -> optax.GradientTransformation:
    """AdamW on every parameter with the shared schedule and decoupled weight decay ``weight_decay``."""
    return optax.adamw(schedule, b1=BETAS[0], b2=BETAS[1], eps=EPS, weight_decay=weight_decay)

"""The learning-rate schedule both arms share (D13).

With peak rate η, total steps T and warm-up W = round(warmup_frac · T):

    η_t = η · t / W                                   for t < W   (linear warm-up from 0)
    η_t = η · ½ · (1 + cos(π · (t − W) / (T − W)))    for W ≤ t ≤ T (cosine decay to 0)

This is the schedule the Celo2 paper sweeps with (cosine with 5% warm-up; Moudgil, Knyazev & Belilovsky,
ICLR 2026), used for AdamW too so the two arms differ only in the update rule. ``warmup_frac`` = 0.05.
"""

from __future__ import annotations

import optax


def make_schedule(lr: float, total_steps: int, warmup_frac: float) -> optax.Schedule:
    """0 → ``lr`` linearly over ``round(warmup_frac · total_steps)`` steps, then cosine to 0 at ``total_steps``."""
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr,
        warmup_steps=round(warmup_frac * total_steps),
        decay_steps=total_steps,
        end_value=0.0,
    )

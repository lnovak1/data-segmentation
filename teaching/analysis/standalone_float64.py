"""The standalone optimizers against the real arms, in float64.

``tests/test_standalone.py`` compares them in float32, where rounding hides differences below about 1e-6.
Here both get the same gradients and the real schedule (optax computes it in float32 even in float64 mode),
so what is left is float64 rounding, unless the two algorithms really differ. It prints the largest
difference from the real parameters over all steps. The result is in
docs/findings/2026-11-01-celo2-vs-adamw-update.md.

Usage, from playground/:
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 .venv/Scripts/python.exe -m analysis.standalone_float64
"""

import jax
import numpy as np
import optax

from segstudy.config import machine_paths
from segstudy.optim import build_optimizer, make_schedule
from segstudy.weights import fetch_theta
from teaching import adamw_standalone, celo2_standalone

SHAPES = {
    "stem": (7, 7, 3, 64),
    "conv": (3, 3, 64, 128),
    "shortcut": (1, 1, 64, 128),
    "head": (3, 3, 16, 1),
    "bias": (1,),
    "bn_scale": (64,),
}
LR, TOTAL_STEPS = 1e-2, 40
HUGE_GRAD_STEP = 7

assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
WARMUP_FRAC, WEIGHT_DECAY, MULT_1D = 0.05, 0.1, 1.0  # the study's values (D13)
THETA_SHA256 = "3cc2eb5faa73dc2636257cff206e5e146ffbfc69f1497cb069173c119fa49159"
theta_file = fetch_theta(THETA_SHA256, machine_paths().weights_dir / "celo2")
real_schedule = make_schedule(LR, TOTAL_STEPS, WARMUP_FRAC)

for arm, standalone in (("adamw", adamw_standalone), ("celo2", celo2_standalone)):
    standalone.schedule = lambda step, lr, total_steps: real_schedule(step)
    real, _ = build_optimizer(
        arm,
        lr=LR,
        total_steps=TOTAL_STEPS,
        warmup_frac=WARMUP_FRAC,
        weight_decay=WEIGHT_DECAY,
        mult_1d=MULT_1D,
        theta_file=theta_file,
        theta_sha256=THETA_SHA256,
    )
    keys = jax.random.split(jax.random.PRNGKey(0), len(SHAPES))
    real_params = ours_params = {
        n: 0.05 * jax.random.normal(k, s) for k, (n, s) in zip(keys, SHAPES.items(), strict=True)
    }
    real_state, ours_state = real.init(real_params), standalone.init(ours_params)
    worst = 0.0
    for step in range(TOTAL_STEPS):
        scale = 1e4 if step == HUGE_GRAD_STEP else 1.0
        keys = jax.random.split(jax.random.PRNGKey(step), len(SHAPES))
        grads = {
            n: scale * (p + 0.1 * jax.random.normal(k, p.shape))
            for k, (n, p) in zip(keys, real_params.items(), strict=True)
        }
        updates, real_state = real.update(grads, real_state, real_params)
        real_params = optax.apply_updates(real_params, updates)
        ours_params, ours_state = standalone.update(ours_params, grads, ours_state, LR, TOTAL_STEPS)
        worst = max(worst, *(float(np.max(np.abs(ours_params[n] - real_params[n]))) for n in SHAPES))
    print(f"{arm}: largest difference {worst:.3e}")

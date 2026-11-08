"""Time each optimizer arm's update step alone, on the real ResNet18-UNet parameter tree (spec §7.6).

Training uses one fused, jitted step, so its per-step times mix the model and the optimizer. Here the
optimizer's ``update`` is jitted on its own and applied to fixed random gradients shaped like the real
parameters: after ``n_warmup`` untimed calls (compilation), each of ``n_steps`` calls is timed with
``block_until_ready``. Two memory figures are recorded: JAX's peak device memory (``None`` on the CPU) and
the optimizer state's exact size, which does not depend on the allocator. JAX's peak is a high-water mark
for the whole process, so the bench stage measures each arm in its own process.
"""

from __future__ import annotations

import time
from pathlib import Path

import jax
import numpy as np

from segstudy.model import init_variables
from segstudy.optim import build_optimizer, state_nbytes

WARMUP_FRAC, WEIGHT_DECAY, MULT_1D = 0.05, 0.1, 1.0  # the study's values (D13); timing does not depend on them


def bench(
    arm: str,
    lr: float,
    *,
    theta_file: Path | None,
    theta_sha256: str | None,
    n_warmup: int = 20,
    n_steps: int = 200,
    input_hw: tuple[int, int] = (512, 512),
) -> dict:
    """Mean and standard deviation (ms) of one jitted ``tx.update`` for ``arm``, plus its memory figures."""
    params = init_variables(jax.random.key(0), input_hw)["params"]
    tx, _ = build_optimizer(
        arm,
        lr=lr,
        total_steps=n_warmup + n_steps,
        warmup_frac=WARMUP_FRAC,
        weight_decay=WEIGHT_DECAY,
        mult_1d=MULT_1D,
        theta_file=theta_file,
        theta_sha256=theta_sha256,
    )
    state = tx.init(params)
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.key(1), len(leaves))
    grads = jax.tree.unflatten(
        treedef, [1e-3 * jax.random.normal(k, p.shape, p.dtype) for k, p in zip(keys, leaves, strict=True)]
    )
    update = jax.jit(tx.update)
    for _ in range(n_warmup):
        _, state = jax.block_until_ready(update(grads, state, params))
    times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        _, state = jax.block_until_ready(update(grads, state, params))
        times.append(1000.0 * (time.perf_counter() - t0))
    device = jax.devices()[0]
    stats = device.memory_stats() or {}
    return {
        "arm": arm,
        "lr": lr,
        "ms_mean": float(np.mean(times)),
        "ms_std": float(np.std(times)),
        "peak_mem_mb": stats["peak_bytes_in_use"] / 2**20 if "peak_bytes_in_use" in stats else None,
        "opt_state_mb": state_nbytes(state) / 2**20,
        "device": str(device),
        "n_steps": n_steps,
    }

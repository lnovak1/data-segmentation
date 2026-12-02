"""Time each optimizer arm's update step alone, on the real ResNet18-UNet parameter tree (spec §7.6).

Training uses one fused, jitted step, so its per-step times mix the model and the optimizer. Here the
optimizer's ``update`` is jitted on its own and applied to fixed random gradients shaped like the real
parameters: after ``n_warmup`` untimed calls (compilation), each of ``n_steps`` calls is timed with
``block_until_ready``. Two memory figures are recorded: JAX's peak device memory (``None`` on the CPU) and
the optimizer state's exact size, which does not depend on the allocator. JAX's peak is a high-water mark
for the whole process, so the bench stage measures each arm in its own process.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from segstudy.model import init_variables
from segstudy.optim import build_optimizer, state_nbytes

WARMUP_FRAC, WEIGHT_DECAY = 0.05, 0.1  # the study's values (D13); timing does not depend on them
# Each arm's own settings (D13, D40). ELO-Celo2's clip and bias correction are extra work per step, so they
# are timed as the arm runs them. Quant-ELO-Celo2 and Quant-Amp-ELO-Celo2 run ELO-Celo2's recipe; only their
# network differs.
ARM_SETTINGS: dict[str, dict] = {
    "celo2": {"mult_1d": 1.0},
    "adamw": {},
    "elo_celo2": {"mult_1d": 20.0, "clip_norm": 1.0, "bias_correction": True},
    "quant_elo_celo2": {"mult_1d": 20.0, "clip_norm": 1.0, "bias_correction": True},
    "quant_amp_elo_celo2": {"mult_1d": 20.0, "clip_norm": 1.0, "bias_correction": True},
}


def bench(
    arm: str,
    lr: float,
    *,
    theta_file: Path | None,
    theta_sha256: str | None,
    n_warmup: int = 20,
    n_steps: int = 200,
    input_hw: tuple[int, int] = (512, 512),
    params: dict | None = None,
) -> dict:
    """Mean and standard deviation (ms) of one jitted ``tx.update`` for ``arm``, plus its memory figures.

    ``params`` is the tree to time on; the default is the real ResNet18-UNet (what the study reports). Tests pass
    a small tree: Celo2's per-element MLP needs gigabytes on the full tree.
    """
    if params is None:
        params = init_variables(jax.random.key(0), input_hw)["params"]
    tx, _ = build_optimizer(
        arm,
        lr=lr,
        total_steps=n_warmup + n_steps,
        warmup_frac=WARMUP_FRAC,
        weight_decay=WEIGHT_DECAY,
        theta_file=theta_file,
        theta_sha256=theta_sha256,
        **ARM_SETTINGS.get(arm, {}),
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


def small_tree() -> dict:
    """A tree with the model's kinds of leaves (a conv kernel, BatchNorm scale and shift) for quick checks."""
    return {"conv": {"kernel": jnp.full((3, 3, 4, 8), 0.01)}, "bn": {"scale": jnp.ones((8,)), "bias": jnp.zeros((8,))}}


def main(argv: list[str] | None = None) -> None:
    """Measure one arm in this process and print the result as JSON (the bench stage runs one process per arm)."""
    p = argparse.ArgumentParser(description="time one optimizer arm's update step")
    p.add_argument("--arm", required=True)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--theta-file", default="")
    p.add_argument("--theta-sha256", default="")
    p.add_argument("--n-warmup", type=int, default=20)
    p.add_argument("--n-steps", type=int, default=200)
    p.add_argument("--size", type=int, default=512)
    p.add_argument(
        "--tree",
        choices=("model", "small"),
        default="model",
        help="model: the real ResNet18-UNet (the study); small: a few-kB tree for quick checks and tests",
    )
    a = p.parse_args(argv)
    result = bench(
        a.arm,
        a.lr,
        theta_file=Path(a.theta_file) if a.theta_file else None,
        theta_sha256=a.theta_sha256 or None,
        n_warmup=a.n_warmup,
        n_steps=a.n_steps,
        input_hw=(a.size, a.size),
        params=small_tree() if a.tree == "small" else None,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()

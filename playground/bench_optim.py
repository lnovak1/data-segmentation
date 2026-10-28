"""Time each optimizer arm's update step alone, on the real ResNet18-UNet parameter tree (spec §7).

Training uses one fused, jitted step, so per-step times there mix the model and the optimizer. Here the
optimizer's ``update`` is jitted on its own and applied to fixed random gradients shaped like the real
parameters: after ``n_warmup`` untimed calls (compilation), each of ``n_steps`` calls is timed with
``block_until_ready``. Peak device memory comes from JAX's memory statistics (``None`` on the CPU).

Usage, from playground/:  python bench_optim.py --config config.cfg   (appends to results/optim_bench.csv)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import time
from pathlib import Path

import jax
import numpy as np

from config import apply_xla_flags, load_config
from model import init_variables
from optim import build_optimizer

BENCH_COLUMNS = ["arm", "lr", "ms_mean", "ms_std", "peak_mem_mb", "device", "n_steps", "time"]


def bench(cfg: dict, arm: str, lr: float, n_warmup: int = 20, n_steps: int = 200) -> dict:
    """Mean and standard deviation (ms) of one jitted ``tx.update`` call for ``arm``."""
    params = init_variables(jax.random.key(0))["params"]
    tx, _ = build_optimizer(cfg, arm, lr, total_steps=n_warmup + n_steps)
    state = tx.init(params)
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.key(1), len(leaves))
    grads = jax.tree.unflatten(treedef, [1e-3 * jax.random.normal(k, p.shape, p.dtype) for k, p in zip(keys, leaves)])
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
    return {"arm": arm, "lr": lr, "ms_mean": float(np.mean(times)), "ms_std": float(np.std(times)),
            "peak_mem_mb": stats["peak_bytes_in_use"] / 2**20 if "peak_bytes_in_use" in stats else None,
            "device": str(device)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config.cfg"))
    parser.add_argument("--n-warmup", type=int, default=20)
    parser.add_argument("--n-steps", type=int, default=200)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    apply_xla_flags(cfg)  # before the first JAX computation
    out = cfg["run"]["results_dir"] / "optim_bench.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with jax.default_matmul_precision(cfg["train"]["matmul_precision"]), out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BENCH_COLUMNS)
        if new:
            writer.writeheader()
        for arm in cfg["run"]["arms"]:
            r = bench(cfg, arm, cfg[f"optim.{arm}"]["lr"][0], args.n_warmup, args.n_steps)
            writer.writerow({**r, "n_steps": args.n_steps, "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
            print(r)


if __name__ == "__main__":
    main()

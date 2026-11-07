"""Time each optimizer arm's update step alone, on the real ResNet18-UNet parameter tree (spec §7).

Training uses one fused, jitted step, so per-step times there mix the model and the optimizer. Here the
optimizer's ``update`` is jitted on its own and applied to fixed random gradients shaped like the real
parameters: after ``n_warmup`` untimed calls (compilation), each of ``n_steps`` calls is timed with
``block_until_ready``. Two memory figures are recorded: the peak device memory from JAX's statistics
(``None`` on the CPU), and the optimizer state's exact size, which does not depend on the allocator.
JAX's peak is a high-water mark for the whole process, so each arm is measured in its own process.

Usage, from playground/:  python bench_optim.py --config config.cfg   (appends to results/optim_bench.csv)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import jax
import numpy as np

from segstudy.config import apply_xla_flags, load_config
from segstudy.legacy.records import append_csv, now
from segstudy.model import init_variables
from segstudy.optim import build_optimizer, state_nbytes

BENCH_COLUMNS = ["arm", "lr", "ms_mean", "ms_std", "peak_mem_mb", "opt_state_mb", "device", "n_steps", "time"]


def bench(cfg: dict, arm: str, lr: float, n_warmup: int = 20, n_steps: int = 200) -> dict:
    """Mean and standard deviation (ms) of one jitted ``tx.update`` call for ``arm``."""
    params = init_variables(jax.random.key(0))["params"]
    o = cfg[f"optim.{arm}"]
    tx, _ = build_optimizer(
        arm,
        lr=lr,
        total_steps=n_warmup + n_steps,
        warmup_frac=cfg["train"]["warmup_frac"],
        weight_decay=o["weight_decay"],
        mult_1d=o.get("mult_1d"),
        theta_file=o.get("theta"),
        theta_sha256=o.get("theta_sha256"),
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
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config.cfg"))
    parser.add_argument("--n-warmup", type=int, default=20)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--arm", help="internal: measure this arm in this process and print the result as JSON")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.arm:
        apply_xla_flags(cfg)  # before the first JAX computation
        with jax.default_matmul_precision(cfg["train"]["matmul_precision"]):
            print(json.dumps(bench(cfg, args.arm, cfg[f"optim.{args.arm}"]["lr"][0], args.n_warmup, args.n_steps)))
        return
    out = cfg["run"]["results_dir"] / "optim_bench.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    for arm in cfg["run"]["arms"]:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            str(args.config),
            "--arm",
            arm,
            "--n-warmup",
            str(args.n_warmup),
            "--n-steps",
            str(args.n_steps),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        append_csv(out, BENCH_COLUMNS, {**r, "n_steps": args.n_steps, "time": now()})
        print(r)


if __name__ == "__main__":
    main()

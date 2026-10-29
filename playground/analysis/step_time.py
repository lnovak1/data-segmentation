"""Train-step time behind the "Cost of determinism" table in docs/findings/2026-10-27-dataset-and-source-facts.md.

Times one full train step (forward, backward, optimizer update) of the ResNet18-UNet on random data, batch 8,
512² crops, under one matmul precision and whatever ``XLA_FLAGS`` the environment sets: 3 warm-up steps, then
the median of 15. The flags are not taken from the config, so each setting can be timed on its own.

Usage, in the WSL GPU environment, from playground/ (the VMM flag is needed under WSL2, see §7):
    XLA_FLAGS="--xla_gpu_experimental_vmm_disabled=true --xla_gpu_deterministic_ops=true" \\
        ~/caries-jax/.venv/bin/python analysis/step_time.py adamw highest
"""
import os
import sys
import time
from functools import partial
from pathlib import Path

PLAYGROUND = Path(__file__).resolve().parents[1]
os.chdir(PLAYGROUND)
sys.path.insert(0, str(PLAYGROUND))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from config import load_config  # noqa: E402
from losses import dice_bce  # noqa: E402
from model import UNetResNet18, init_variables  # noqa: E402
from optim import build_optimizer  # noqa: E402

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
arm, prec = sys.argv[1], sys.argv[2]
cfg = load_config("config.cfg")
with jax.default_matmul_precision(prec):
    v = init_variables(jax.random.key(0), (512, 512))
    tx, _ = build_optimizer(cfg, arm, 1e-4, 1000)
    model = UNetResNet18()

    def loss_fn(params, bs, x, y):
        logits, upd = model.apply({"params": params, "batch_stats": bs}, x, True, mutable=["batch_stats"])
        return dice_bce(logits, y, 1.0, 1.0), upd["batch_stats"]

    @partial(jax.jit, donate_argnums=0)
    def step(state, x, y):
        (loss, bs), g = jax.value_and_grad(loss_fn, has_aux=True)(state["params"], state["batch_stats"], x, y)
        u, o = tx.update(g, state["opt_state"], state["params"])
        return {"params": optax.apply_updates(state["params"], u), "batch_stats": bs, "opt_state": o}, loss

    state = {"params": v["params"], "batch_stats": v["batch_stats"], "opt_state": tx.init(v["params"])}
    x = jax.random.normal(jax.random.key(1), (8, 512, 512, 3))
    y = (jax.random.uniform(jax.random.key(2), (8, 512, 512, 1)) > 0.9).astype(jnp.float32)
    for _ in range(3):
        state, loss = step(state, x, y)
        float(loss)
    ts = []
    for _ in range(15):
        t = time.perf_counter()
        state, loss = step(state, x, y)
        float(loss)
        ts.append(1000 * (time.perf_counter() - t))
det = "deterministic" if "deterministic_ops=true" in os.environ.get("XLA_FLAGS", "") else "non-deterministic"
print(f"{arm:6s} {prec:8s} {det:18s} median {np.median(ts):6.0f} ms/step")

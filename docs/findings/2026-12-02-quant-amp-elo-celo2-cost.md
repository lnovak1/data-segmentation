# The cost of Quant-Amp-ELO-Celo2 on the PC, before any run (2026-12-02)

Stage 3 of the fifth arm (D54): before the arm is queued on the server, the time and the memory of its update
and of a whole training step are measured, and three stop rules are applied. **None of them holds.** The
measurements were made in a scratch clone of the branch `feat/quant-amp-arm` (commit `24a2e38`, sent to the PC
as a git bundle, not pushed), with the study's locked environment (JAX 0.12.0.1, PennyLane 0.45.1) on the
RTX 5070. The server's checkout, its environment and the study's MLflow experiment were not touched.

## 1. The update alone

`python -m segstudy.bench --tree model`: 200 timed updates of the whole ResNet18-UNet parameter tree after 20
untimed ones, each arm in its own process, the three arms one after the other in the same session.

| Arm | One update (ms, mean ± sd) | Optimizer state | Peak device memory |
|---|---|---|---|
| Quant-Amp-ELO-Celo2 | 220.9 ± 0.9 | 219.6 MB | 2,344 MB |
| Quant-ELO-Celo2 | 167.9 ± 1.0 | 219.6 MB | 2,344 MB |
| ELO-Celo2 | 35.0 ± 2.4 | 219.6 MB | 2,344 MB |

- PennyLane compiles and runs the update of every kernel of the model under `jax.jit` on the GPU, the largest
  included (3 × 3 × 512 × 512: 2.4 million circuits in one batch). The first stop rule does not hold.
- The update with the amplitude circuit took 53 ms more than the update of Quant-ELO-Celo2, whose circuit is
  simulated by code written for the study.
- These times are lower than those of the study's record (245.4 ms and 91.0 ms for Quant-ELO-Celo2 and
  ELO-Celo2): this command was run directly, without the deterministic GPU operations that a job of the study
  sets. They are comparable with one another, not with the record.
- The peak memory is the same for the three arms, so it is set by something they share and only bounds the
  update's own need from above (as noted for the fourth arm, `2026-11-16-elo-metatraining-spike.md`).

## 2. A whole training step

The step of the study (`segstudy.train.make_train_step`: forward, backward and update, fused and jitted) with
the study's config: batch 8, 512 × 512, matmul precision `highest`, deterministic GPU operations
(`XLA_FLAGS=--xla_gpu_deterministic_ops=true --xla_gpu_experimental_vmm_disabled=true`, as a job sets them),
each arm with its own settings. 60 timed steps after the compilation and 5 untimed ones, each arm in its own
process, on random images and labels (script below).

| Arm | One step (ms, mean ± sd) | Compilation (s) | Peak device memory (JAX) |
|---|---|---|---|
| Quant-Amp-ELO-Celo2 | 919.8 ± 27.7 | 23.6 | 4,508 MiB |
| Quant-ELO-Celo2 | 885.2 ± 8.9 | 48.9 | 4,509 MiB |
| ELO-Celo2 | 770.9 ± 20.2 | 17.2 | 4,509 MiB |
| AdamW | 724.3 ± 16.6 | 10.6 | 4,362 MiB |

- **Memory: it fits.** The peak that JAX reports for a whole step with the amplitude circuit is 4,508 MiB of
  the 12 GB, the same as the two other learned arms. (`nvidia-smi` showed about 11.5 GB for every arm, AdamW
  included: that is the memory JAX reserves when it starts, not what the step uses.) The second stop rule does
  not hold.
- **Time.** A step took 34.6 ms more than a step of Quant-ELO-Celo2 and 195.5 ms more than a
  step of AdamW.

## 3. The projected time of a run

A run of the study is 12,500 steps, ten validations and the data loading; this measurement has only the steps.
The study's record gives the time that each learned arm added to a step **inside a run**, against AdamW:
67.1 ms for ELO-Celo2 and 218.5 ms for Quant-ELO-Celo2 (runs of 184.6 and 216.2 minutes against 170.6 for
AdamW; the article's cost table, `paper/analysis/out/cost.csv` of the author's working copy). In this
measurement the same two arms added 46.6 ms and 160.9 ms: inside a run the added
time was 1.44 and 1.36 times larger than here.

Applying those two factors to the 195.5 ms that Quant-Amp-ELO-Celo2 added here gives
265 to 282 ms per step in a run, that is a run of about **226 to 229 minutes**
(3 h 45 min to 3 h 50 min), some 10 to 13 minutes more than a Quant-ELO-Celo2 run. The third stop rule (a run
projected above 6 hours) does not hold.

For the 9 to 11 training runs of the arm this is about 34 to 42 hours of GPU; the test evaluation is not in
that figure.

## What this does not measure

- Real images and the data loader; the validations. The projection takes them from the study's record of the
  other arms.
- The training itself: random data, 65 steps, untrained decoder. That the loss stays finite here says only
  that the step runs.
- One session, one process per arm, 60 steps: the standard deviations above are within a process.

## The script of section 2

Run in the scratch clone as `SEGSTUDY_HOME=~/segstudy .venv/bin/python time_steps.py ARM 60`. It is a
measurement script, kept here and not in the code of the study.

```python
"""Time whole training steps of one arm on the real model (a measurement script, not part of the study).

    python time_steps.py ARM [N_STEPS]

The step is the study's own (segstudy.train.make_train_step: forward, backward and the optimizer's update,
fused and jitted), with the study's config (batch size, image size, matmul precision, deterministic GPU
operations, the arm's settings) on random images and labels. The data loader and the validations are not in
it. Prints the mean and the standard deviation of a step and JAX's peak device memory.
"""
import json
import sys
import time
from pathlib import Path

from segstudy.config import apply_xla_flags, load_config, machine_paths

cfg = load_config(Path("configs/coco_person.cfg"))
apply_xla_flags(cfg)  # before the first JAX computation, as a job does

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from segstudy import weights  # noqa: E402
from segstudy.model import init_variables  # noqa: E402
from segstudy.optim import build_optimizer  # noqa: E402
from segstudy.train import make_train_step  # noqa: E402

arm, n_steps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
o, t = cfg[f"optim.{arm}"], cfg["train"]
size, batch = cfg["data"]["image_size"], t["batch_size"]
theta = weights.fetch_arm_theta(arm, o.get("theta_sha256"), machine_paths().weights_dir)
tx, _ = build_optimizer(
    arm, lr=1e-5, total_steps=t["max_steps"], warmup_frac=t["warmup_frac"], weight_decay=o["weight_decay"],
    mult_1d=o.get("mult_1d"), clip_norm=o.get("clip_norm"), bias_correction=o.get("bias_correction"),
    theta_file=theta, theta_sha256=o.get("theta_sha256"),
)
with jax.default_matmul_precision(t["matmul_precision"]):
    variables = init_variables(jax.random.key(0), (size, size))
    state = {"params": variables["params"], "batch_stats": variables["batch_stats"], "opt_state": tx.init(variables["params"])}
    rng = np.random.default_rng(0)
    images = jnp.asarray(rng.normal(size=(batch, size, size, 3)).astype(np.float32))
    labels = jnp.asarray(rng.integers(0, 2, size=(batch, size, size, 1)).astype(np.uint8))
    step = make_train_step(cfg, tx)
    t0 = time.perf_counter()
    state, loss, *_ = step(state, images, labels)
    jax.block_until_ready(loss)
    compile_s = time.perf_counter() - t0
    for _ in range(5):
        state, loss, *_ = step(state, images, labels)
    jax.block_until_ready(loss)
    times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        state, loss, *_ = step(state, images, labels)
        jax.block_until_ready(loss)
        times.append(time.perf_counter() - t0)
stats = jax.devices()[0].memory_stats() or {}
print(json.dumps({
    "arm": arm, "batch": batch, "size": size, "n_steps": n_steps, "compile_s": round(compile_s, 1),
    "step_ms_mean": round(1000 * float(np.mean(times)), 1), "step_ms_sd": round(1000 * float(np.std(times)), 1),
    "peak_mem_mib": round(stats.get("peak_bytes_in_use", 0) / 2**20), "final_loss_finite": bool(np.isfinite(float(loss))),
    "xla_flags": __import__("os").environ.get("XLA_FLAGS"), "matmul_precision": t["matmul_precision"], "device": str(jax.devices()[0]),
}))
```

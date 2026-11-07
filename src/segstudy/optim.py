"""The two optimizer arms of the study (spec §5).

**Celo2** is ``celo2_garden/celo2_call.py`` completed: the official ``celo2_optax`` code (Moudgil, Knyazev
& Belilovsky, ICLR 2026; github.com/amoudgl/celo2 at the commit pinned in the requirements) with the
weights in ``celo2/theta.state``. As in the authors' README, every parameter with ≥ 2 dimensions gets
the learned update — Newton–Schulz-orthogonalised, then decoupled weight decay, then the learning-rate
schedule — and every 1-D parameter (biases, BatchNorm scale and bias) gets AdamW with betas (0.9, 0.95)
at ``mult_1d`` × the schedule. Flax kernels are (kh, kw, in, out), so Celo2's "last two axes" rule acts
on each kernel tap's in×out matrix, as its authors intended; no permutation is needed.

**AdamW** (Loshchilov & Hutter, ICLR 2019) is ``optax.adamw`` with betas (0.9, 0.999), eps 1e-8, on all
parameters.

Both arms share the schedule (linear warm-up over ``warmup_frac`` of the steps, then cosine decay to 0)
and apply weight decay to every parameter. BatchNorm running statistics are not parameters and are
never optimised.
"""

from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path

import jax
import optax
from celo2_optax import load_checkpoint, scale_by_celo2

from segstudy.hashing import sha256_file


class ThetaError(Exception):
    """``theta.state`` is not the pinned Celo2 weight file."""


def state_nbytes(opt_state) -> int:
    """Bytes held by an optimizer state — a deterministic memory figure, unlike allocator peaks."""
    return int(sum(getattr(x, "nbytes", 0) for x in jax.tree.leaves(opt_state)))


def param_labels(params):
    """``"celo2"`` for every parameter with ≥ 2 dimensions, ``"adam"`` for the rest (the README rule)."""
    return jax.tree.map(lambda p: "adam" if p.ndim <= 1 else "celo2", params)


def make_schedule(lr: float, total_steps: int, warmup_frac: float) -> optax.Schedule:
    """0 → ``lr`` linearly over ``round(warmup_frac · total_steps)`` steps, then cosine to 0 at ``total_steps``."""
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr,
        warmup_steps=round(warmup_frac * total_steps),
        decay_steps=total_steps,
        end_value=0.0,
    )


def load_theta(path: Path, sha256: str) -> dict:
    """The Celo2 MLP weights, refused unless the file's SHA-256 equals the pinned one."""
    actual = sha256_file(path)
    if actual != sha256:
        raise ThetaError(f"{path}: sha256 {actual} != pinned {sha256}")
    return load_checkpoint(str(path))


def _celo2_commit() -> str | None:
    try:
        direct_url = metadata.distribution("celo2-optax").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    return json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")


def build_optimizer(cfg: dict, arm: str, lr: float, total_steps: int) -> tuple[optax.GradientTransformation, dict]:
    """The arm's transformation and its provenance (recorded in the run's ``env.json``)."""
    o = cfg[f"optim.{arm}"]
    wd = o["weight_decay"]
    schedule = make_schedule(lr, total_steps, cfg["train"]["warmup_frac"])
    provenance = {
        "arm": arm,
        "lr": lr,
        "weight_decay": wd,
        "total_steps": total_steps,
        "warmup_frac": cfg["train"]["warmup_frac"],
    }
    if arm == "celo2":
        theta = load_theta(o["theta"], o["theta_sha256"])
        mult_1d = o["mult_1d"]
        tx = optax.multi_transform(
            {
                "celo2": optax.chain(
                    scale_by_celo2(theta, orthogonalize=True),
                    optax.add_decayed_weights(wd),
                    optax.scale_by_learning_rate(schedule),
                ),
                "adam": optax.adamw(lambda step: mult_1d * schedule(step), 0.9, 0.95, weight_decay=wd),
            },
            param_labels,
        )
        provenance |= {"mult_1d": mult_1d, "theta_sha256": o["theta_sha256"], "celo2_optax_commit": _celo2_commit()}
    elif arm == "adamw":
        tx = optax.adamw(schedule, b1=0.9, b2=0.999, eps=1e-8, weight_decay=wd)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return tx, provenance

"""The optimizer arms of the study, one module each: Celo2 (:mod:`.celo2`) and AdamW (:mod:`.adamw`), the
primary comparison, and three arms added after its result: ELO-Celo2 (:mod:`.elo_celo2`, D39);
Quant-ELO-Celo2 (:mod:`.quant_elo_celo2`, D43), which is ELO-Celo2 with a simulated quantum layer in its
network and weights meta-trained for this study (D45); and Quant-Amp-ELO-Celo2
(:mod:`.quant_amp_elo_celo2`, D54), the same with another quantum layer, which loads its inputs as amplitudes
and is executed by PennyLane (weights: D56). That module is imported only when its arm is built, so that the
other arms run in a process that never loads PennyLane.

``build_optimizer`` is the only place that chooses between them; the training loop never branches on the
arm. All share the schedule of :mod:`.schedule` and apply weight decay to every parameter. BatchNorm
running statistics are not parameters and are never optimised.
"""

from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path
from typing import Any

import jax
import optax

from segstudy.optim.adamw import build_adamw
from segstudy.optim.celo2 import build_celo2, load_theta
from segstudy.optim.elo_celo2 import build_elo_celo2, load_elo_theta
from segstudy.optim.quant_elo_celo2 import HIDDEN_LAYER, build_quant_elo_celo2, load_quant_theta
from segstudy.optim.schedule import make_schedule
from segstudy.weights import ELO_CELO2_REPO, ELO_CELO2_REVISION

ARMS = ("celo2", "adamw", "elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2")


def state_nbytes(opt_state: Any) -> int:
    """Bytes held by an optimizer state — a deterministic memory figure, unlike allocator peaks."""
    return int(sum(getattr(x, "nbytes", 0) for x in jax.tree.leaves(opt_state)))


def _celo2_commit() -> str | None:
    """The git commit of the installed ``celo2-optax`` (recorded in every run's provenance)."""
    try:
        direct_url = metadata.distribution("celo2-optax").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    return json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")


def build_optimizer(
    arm: str,
    *,
    lr: float,
    total_steps: int,
    warmup_frac: float,
    weight_decay: float,
    mult_1d: float | None = None,
    clip_norm: float | None = None,
    bias_correction: bool | None = None,
    theta_file: Path | None = None,
    theta_sha256: str | None = None,
) -> tuple[optax.GradientTransformation, dict]:
    """The arm's transformation and its provenance (logged with every run)."""
    schedule = make_schedule(lr, total_steps, warmup_frac)
    provenance: dict[str, Any] = {
        "arm": arm,
        "lr": lr,
        "weight_decay": weight_decay,
        "total_steps": total_steps,
        "warmup_frac": warmup_frac,
    }
    if arm == "celo2":
        if theta_file is None or theta_sha256 is None or mult_1d is None:
            raise ValueError("celo2 needs theta_file and theta_sha256 (the pinned theta.state) and mult_1d")
        tx = build_celo2(load_theta(Path(theta_file), theta_sha256), schedule, weight_decay, mult_1d)
        provenance |= {"mult_1d": mult_1d, "theta_sha256": theta_sha256, "celo2_optax_commit": _celo2_commit()}
    elif arm == "adamw":
        tx = build_adamw(schedule, weight_decay)
    elif arm == "elo_celo2":
        if theta_file is None or theta_sha256 is None:
            raise ValueError("elo_celo2 needs theta_file and theta_sha256 (the pinned model.safetensors)")
        if mult_1d is None or clip_norm is None or bias_correction is None:
            raise ValueError("elo_celo2 needs mult_1d, clip_norm and bias_correction (the settings of its recipe, D40)")
        theta = load_elo_theta(Path(theta_file), theta_sha256)
        tx = build_elo_celo2(theta, schedule, weight_decay, mult_1d, clip_norm, bias_correction)
        provenance |= {
            "mult_1d": mult_1d,
            "clip_norm": clip_norm,
            "bias_correction": bias_correction,
            "theta_sha256": theta_sha256,
            "theta_repo": ELO_CELO2_REPO,
            "theta_revision": ELO_CELO2_REVISION,
            "celo2_optax_commit": _celo2_commit(),
        }
    elif arm == "quant_elo_celo2":
        if theta_file is None or theta_sha256 is None:
            raise ValueError("quant_elo_celo2 needs theta_file and theta_sha256 (its pinned meta-trained theta)")
        if mult_1d is None or clip_norm is None or bias_correction is None:
            raise ValueError("quant_elo_celo2 needs mult_1d, clip_norm and bias_correction (ELO-Celo2's recipe, D40)")
        theta = load_quant_theta(Path(theta_file), theta_sha256)
        tx = build_quant_elo_celo2(theta, schedule, weight_decay, mult_1d, clip_norm, bias_correction)
        provenance |= {
            "mult_1d": mult_1d,
            "clip_norm": clip_norm,
            "bias_correction": bias_correction,
            "theta_sha256": theta_sha256,
            "hidden_layer": HIDDEN_LAYER,
            "celo2_optax_commit": _celo2_commit(),
        }
    elif arm == "quant_amp_elo_celo2":
        if theta_file is None or theta_sha256 is None:
            raise ValueError("quant_amp_elo_celo2 needs theta_file and theta_sha256 (its pinned meta-trained theta)")
        if mult_1d is None or clip_norm is None or bias_correction is None:
            raise ValueError(
                "quant_amp_elo_celo2 needs mult_1d, clip_norm and bias_correction (ELO-Celo2's recipe, D40)"
            )
        # Imported here, not at the top: this module loads PennyLane, which executes the arm's circuit, and
        # gives jax.core a name PennyLane needs (quantamp._jax_compat). A process that builds another arm, or
        # only queues jobs or writes the report, must stay exactly as it was before the fifth arm existed.
        from segstudy.optim.quant_amp_elo_celo2 import HIDDEN_LAYER as AMP_HIDDEN_LAYER
        from segstudy.optim.quant_amp_elo_celo2 import build_quant_amp_elo_celo2, load_quant_amp_theta

        theta = load_quant_amp_theta(Path(theta_file), theta_sha256)
        tx = build_quant_amp_elo_celo2(theta, schedule, weight_decay, mult_1d, clip_norm, bias_correction)
        provenance |= {
            "mult_1d": mult_1d,
            "clip_norm": clip_norm,
            "bias_correction": bias_correction,
            "theta_sha256": theta_sha256,
            "hidden_layer": AMP_HIDDEN_LAYER,
            "pennylane_version": metadata.version("pennylane"),  # it executes the circuit at every step (D54)
            "celo2_optax_commit": _celo2_commit(),
        }
    else:
        raise ValueError(f"unknown arm {arm!r} (known: {', '.join(ARMS)})")
    return tx, provenance

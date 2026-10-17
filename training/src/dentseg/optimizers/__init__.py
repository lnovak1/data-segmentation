"""The optimizers under study, behind one dispatch point.

:func:`build_optimizer` is the **only** place in the code base that knows optimizer names;
the training loop (``dentseg.train``) receives an optimizer object and never branches on its
kind. Each optimizer lives in its own self-contained module, so the code can be read side by
side:

* ``adamw.py`` — the classical baseline;
* ``celo2.py`` — our PyTorch port of the learned optimizer Celo2;
* ``gated_celo2.py`` — Celo2 followed by a frozen gate (quantum circuit, classical MLP or
  hardware-fitted Fourier form; see ``dentseg.gates``).

Optional optimizer protocol (used by the training loop through ``getattr``, so plain
``torch.optim`` optimizers need not implement it):

* ``provenance() -> dict`` — merged into the run's ``env.json``;
* ``stats() -> dict[str, float]`` — logged every 50 steps to ``optimizer_stats.csv``;
* ``save_snapshot(run_dir, fraction)`` — called at 0, 25, 50, 75 and 100 % of training.
"""
from __future__ import annotations

import torch

from dentseg.optimizers import adamw, celo2


def build_optimizer(model: torch.nn.Module, optim_cfg: dict) -> torch.optim.Optimizer:
    """Create the optimizer named by ``optim_cfg["name"]`` for ``model``'s parameters."""
    name = optim_cfg["name"]
    if name == "adamw":
        return adamw.build(model.parameters(), lr=optim_cfg["lr"], weight_decay=optim_cfg["weight_decay"],
                           betas=tuple(optim_cfg.get("betas", (0.9, 0.999))), eps=optim_cfg.get("eps", 1e-8))
    if name == "celo2":
        return celo2.build(model.parameters(), lr=optim_cfg["lr"], weight_decay=optim_cfg["weight_decay"],
                           orthogonalize=optim_cfg.get("orthogonalize", True),
                           adam_betas=tuple(optim_cfg.get("adam_betas", (0.9, 0.95))),
                           adam_eps=optim_cfg.get("adam_eps", 1e-8))
    if name == "celo2_gated":
        from dentseg.gates.loading import build_gate
        from dentseg.optimizers.gated_celo2 import GatedCelo2

        return GatedCelo2(model.parameters(), lr=optim_cfg["lr"], weight_decay=optim_cfg["weight_decay"],
                          gate=build_gate(optim_cfg["gate"]),
                          param_names={p: n for n, p in model.named_parameters()},
                          orthogonalize=optim_cfg.get("orthogonalize", True),
                          adam_betas=tuple(optim_cfg.get("adam_betas", (0.9, 0.95))),
                          adam_eps=optim_cfg.get("adam_eps", 1e-8))
    raise ValueError(f"unknown optimizer {name!r}")

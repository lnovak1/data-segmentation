"""Which runs the study makes, and how it fits in a 7-day GPU budget (spec 2026-10-17 §8).

Arms: ``adamw``, ``celo2``, ``celo2_q2``, ``celo2_q3``, ``celo2_mlp`` and — in the final stage
only — ``celo2_qibm``. Weight decay is fixed at 0.1 for every arm; learning rates come from
``logspace(-5, -3, 7)``.

Stages:

* **calib** — one epoch of each arm, to measure seconds per epoch on the training GPU;
* **screen** — seed 0, ⅓ of the final epochs: ``celo2`` and ``adamw`` over the whole lr grid;
  the gate arms over Celo2's best lr and its two grid neighbours (the two nearest inner
  values at a grid edge). The gate restores Celo2's update RMS, so its best step size is
  expected near Celo2's; the article states this budget-driven choice;
* **final** — each arm at its best screen lr (ties → the lower lr), seeds 0…S−1, full epochs;
  ``celo2_qibm`` at the lr of its source arm (the better of q2/q3 on the screen).

**The budget rule.** :func:`plan_budget` picks the largest epoch count E ∈ [30, 60] whose
projected total (pre-training + screen + final) stays within 120 h, leaving 48 h of the
168 h in reserve. If no E fits, it applies the next cut and tries again, always in this
order: (1) final seeds 5 → 3; (2) screen of adamw/celo2 7 → 5 lrs; (3) drop ``celo2_q3``.
``celo2_q2``, ``celo2_mlp`` and ``celo2_qibm`` are never cut — they carry the conclusions.
:func:`replan` re-projects with measured run times during the study and applies further cuts
if needed; every decision is logged to ``results/budget_log.json``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median

import numpy as np

ARMS = ("adamw", "celo2", "celo2_q2", "celo2_q3", "celo2_mlp")
HW_ARM = "celo2_qibm"
GATE_ARMS = ("celo2_q2", "celo2_q3", "celo2_mlp")
NEVER_CUT = ("celo2_q2", "celo2_mlp", "celo2_qibm")
LRS = tuple(float(x) for x in np.logspace(-5, -3, 7))
LRS_REDUCED = tuple(LRS[i] for i in (0, 2, 3, 4, 6))
WD = 0.1
BUDGET_HOURS = 120.0
E_MAX, E_MIN = 60, 30
CUTS = ("seeds_5_to_3", "screen_7_to_5", "drop_q3")
GATE_SCREEN_LRS = 3


class BudgetError(RuntimeError):
    """Even with every cut the projected study exceeds the budget."""


@dataclass(frozen=True)
class Job:
    stage: str
    arm: str
    lr: float
    seed: int
    epochs: int


@dataclass(frozen=True)
class BudgetPlan:
    epochs: int
    final_seeds: int
    screen_lrs: tuple[float, ...]
    drop_q3: bool
    projected_hours: float
    cuts: tuple[str, ...]
    epoch_seconds: dict = field(default_factory=dict, compare=False)

    def as_dict(self) -> dict:
        return {"epochs": self.epochs, "final_seeds": self.final_seeds, "screen_lrs": list(self.screen_lrs),
                "drop_q3": self.drop_q3, "projected_hours": self.projected_hours, "cuts": list(self.cuts),
                "epoch_seconds": dict(self.epoch_seconds)}

    @classmethod
    def from_dict(cls, d: dict) -> "BudgetPlan":
        return cls(d["epochs"], d["final_seeds"], tuple(d["screen_lrs"]), d["drop_q3"], d["projected_hours"],
                   tuple(d["cuts"]), dict(d.get("epoch_seconds", {})))


def run_dir_for(runs_dir: Path, job: Job) -> Path:
    """``runs/<stage>/<arm>/lr{lr:.3e}_seed{seed}``."""
    return Path(runs_dir) / job.stage / job.arm / f"lr{job.lr:.3e}_seed{job.seed}"


def calib_jobs() -> list[Job]:
    """One 1-epoch job per arm at lr 1e-4, to measure time per epoch."""
    return [Job("calib", arm, 1e-4, 0, 1) for arm in ARMS]


def _active_arms(drop_q3: bool) -> list[str]:
    return [a for a in ARMS if not (drop_q3 and a == "celo2_q3")]


def _projection(epoch_seconds: dict, pretrain_hours: float, epochs: int, seeds: int, n_screen: int,
                drop_q3: bool) -> float:
    t = dict(epoch_seconds)
    t.setdefault(HW_ARM, t["celo2_q2"])
    screen_epochs = max(1, round(epochs / 3))
    seconds = 0.0
    for arm in _active_arms(drop_q3):
        n = n_screen if arm in ("adamw", "celo2") else GATE_SCREEN_LRS
        seconds += n * screen_epochs * t[arm] + seeds * epochs * t[arm]
    seconds += seeds * epochs * t[HW_ARM]
    return pretrain_hours + seconds / 3600


def _settings(n_cuts: int) -> tuple[int, tuple[float, ...], bool]:
    cuts = CUTS[:n_cuts]
    return (3 if "seeds_5_to_3" in cuts else 5, LRS_REDUCED if "screen_7_to_5" in cuts else LRS, "drop_q3" in cuts)


def plan_budget(epoch_seconds: dict[str, float], pretrain_hours: float,
                budget_hours: float = BUDGET_HOURS) -> BudgetPlan:
    """The largest E that fits, applying the cuts in order only when needed."""
    for n_cuts in range(len(CUTS) + 1):
        seeds, lrs, drop = _settings(n_cuts)
        for epochs in range(E_MAX, E_MIN - 1, -1):
            hours = _projection(epoch_seconds, pretrain_hours, epochs, seeds, len(lrs), drop)
            if hours <= budget_hours:
                return BudgetPlan(epochs, seeds, lrs, drop, round(hours, 2), CUTS[:n_cuts], dict(epoch_seconds))
    seeds, lrs, drop = _settings(len(CUTS))
    hours = _projection(epoch_seconds, pretrain_hours, E_MIN, seeds, len(lrs), drop)
    raise BudgetError(f"even with every cut and E={E_MIN} the study needs {hours:.1f} h > {budget_hours} h")


def _screen_best(index_rows: list[dict], arm: str) -> float | None:
    rows = [r for r in index_rows if r["stage"] == "screen" and r["optimizer"] == arm]
    if not rows:
        return None
    best = max(rows, key=lambda r: (float(r["best_val_dice"]), -float(r["lr"])))
    return float(best["lr"])


def _nearest_grid_index(lr: float) -> int:
    return int(np.argmin([abs(np.log(lr) - np.log(x)) for x in LRS]))


def screen_jobs(plan: BudgetPlan, index_rows: list[dict], arm: str) -> list[Job]:
    """Screen jobs of one arm (gate arms need the celo2 screen to be complete)."""
    epochs = max(1, round(plan.epochs / 3))
    if arm in ("celo2", "adamw"):
        return [Job("screen", arm, lr, 0, epochs) for lr in plan.screen_lrs]
    if arm not in GATE_ARMS:
        raise ValueError(f"{arm} has no screen")
    done = {_nearest_grid_index(float(r["lr"])) for r in index_rows if r["stage"] == "screen"
            and r["optimizer"] == "celo2"}
    if not {_nearest_grid_index(lr) for lr in plan.screen_lrs} <= done:
        raise RuntimeError("celo2 screen must finish first")
    i = _nearest_grid_index(_screen_best(index_rows, "celo2"))
    lo = min(max(i - 1, 0), len(LRS) - GATE_SCREEN_LRS)
    return [Job("screen", arm, lr, 0, epochs) for lr in LRS[lo:lo + GATE_SCREEN_LRS]]


def qibm_source(index_rows: list[dict], plan: BudgetPlan) -> str:
    """The quantum arm whose circuit goes to hardware: the better of q2 and q3 on the screen (q2 on ties)."""
    if plan.drop_q3:
        return "celo2_q2"
    def best_dice(arm: str) -> float:
        rows = [float(r["best_val_dice"]) for r in index_rows if r["stage"] == "screen" and r["optimizer"] == arm]
        return max(rows) if rows else float("-inf")
    return "celo2_q3" if best_dice("celo2_q3") > best_dice("celo2_q2") else "celo2_q2"


def final_jobs(plan: BudgetPlan, index_rows: list[dict]) -> list[Job]:
    """Final jobs, **seed by seed**: every arm's seed 0, then every arm's seed 1, and so on.

    Each arm runs at its best screen lr; ``celo2_qibm`` at its source arm's lr. Running seed by
    seed (``celo2_q3``, the first arm to be cut, last within each seed) means that if time runs
    out, every arm has the same seeds and the protected arms are never the ones left without
    runs — so the paired tests keep their pairs.
    """
    best = {}
    for arm in _active_arms(plan.drop_q3):
        lr = _screen_best(index_rows, arm)
        if lr is None:
            raise RuntimeError(f"no screen results for {arm}")
        best[arm] = lr
    best[HW_ARM] = best[qibm_source(index_rows, plan)]
    order = [a for a in ("adamw", "celo2", "celo2_q2", "celo2_mlp", HW_ARM, "celo2_q3") if a in best]
    return [Job("final", arm, best[arm], seed, plan.epochs) for seed in range(plan.final_seeds) for arm in order]


def replan(plan: BudgetPlan, finished_rows: list[dict], pretrain_hours: float,
           budget_hours: float = BUDGET_HOURS) -> BudgetPlan:
    """Re-project with measured seconds per epoch; apply the next cuts (E kept) if over budget."""
    measured = dict(plan.epoch_seconds)
    for arm in ARMS:
        per_epoch = [float(r["total_seconds"]) / max(1, int(r["epochs"])) for r in finished_rows
                     if r["optimizer"] == arm and r.get("stage") in ("screen", "final")]
        if per_epoch:
            measured[arm] = median(per_epoch)
    n_cuts = len(plan.cuts)
    while True:
        seeds, lrs, drop = _settings(n_cuts)
        hours = _projection(measured, pretrain_hours, plan.epochs, seeds, len(lrs), drop)
        if hours <= budget_hours:
            return replace(plan, final_seeds=seeds, screen_lrs=lrs, drop_q3=drop, projected_hours=round(hours, 2),
                           cuts=CUTS[:n_cuts], epoch_seconds=measured)
        if n_cuts == len(CUTS):
            raise BudgetError(f"measured times project {hours:.1f} h > {budget_hours} h with every cut applied")
        n_cuts += 1

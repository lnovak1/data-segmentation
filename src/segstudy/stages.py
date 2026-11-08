"""The study's stage rules, fixed before training (spec §7.3–§7.5; D10, D12, D19).

**LR selection (screen → CV).** Each arm is screened on fold 0 over the same half-decade grid. The winner is
the LR with the highest best-checkpoint validation micro Dice; ties go to the smaller LR. If the winner is
at an edge of what has been tried, the next half-decade value beyond it must be run first (at most
``max_extensions`` per side), because the optimum may lie outside the grid. The rule is applied by code, so
no LR is chosen by hand.

**The test lock.** The 5,000 test images are scored once per finished model. A test evaluation refuses to
run unless every CV fold of the arm has finished, the code descends from ``protocol-v1``, and the tree is
clean; a second evaluation of the same CV needs a stated reason and is flagged as a re-evaluation.

**Test evaluation.** Each fold model's best checkpoint is scored on the test set, and so is the *fold
ensemble*: the mean of the five models' 8-bit probability maps, thresholded at ⌈0.5 · 255⌉ = 128.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import numpy as np

from segstudy.config import MachinePaths
from segstudy.data.cache import Cache
from segstudy.data.coco import IGNORE
from segstudy.data.manifest import Manifest
from segstudy.hashing import ids_sha256
from segstudy.metrics import summarize_pixels
from segstudy.model import init_variables
from segstudy.queue import Job
from segstudy.tracking import RunInfo, Tracker
from segstudy.train import EvalResult, evaluate, load_checkpoint, make_eval_step, val_rows, write_per_image

ENSEMBLE_THRESHOLD_U8 = math.ceil(0.5 * 255)


class StageError(Exception):
    """A stage cannot run yet, or its inputs are incomplete; the message says what is missing."""


class TestLockError(StageError):
    """The test set may not be evaluated now; the message names the condition."""

    __test__ = False  # not a pytest test class


@dataclass(frozen=True)
class ScreenResult:
    lr: float
    best_val_dice: float
    run_id: str


@dataclass(frozen=True)
class Selection:
    lr: float | None  # the chosen LR, or None while an extension is owed
    owed_extension: float | None
    note: str


# ------------------------------------------------------------------------------------------- LR rule


def half_decade_neighbor(lr: float, direction: Literal["down", "up"]) -> float:
    """The next value on the ladder …, 1e-6, 3e-6, 1e-5, 3e-5, … below or above ``lr``."""
    exponent = math.floor(math.log10(lr) + 1e-9)
    mantissa = lr / 10**exponent
    if math.isclose(mantissa, 1.0, rel_tol=1e-6):
        value = (3.0, exponent - 1) if direction == "down" else (3.0, exponent)
    elif math.isclose(mantissa, 3.0, rel_tol=1e-6):
        value = (1.0, exponent) if direction == "down" else (1.0, exponent + 1)
    else:
        raise ValueError(f"{lr:g} is not on the half-decade ladder (1 or 3 × 10^k)")
    return float(f"{value[0]:g}e{value[1]}")


def select_lr(results: Sequence[ScreenResult], grid: Sequence[float], max_extensions: int) -> Selection:
    """Apply the screen's selection rule (D10) to the finished screen runs of one arm."""
    if not results:
        raise StageError("no finished screen runs for this arm")
    best = min(results, key=lambda r: (-r.best_val_dice, r.lr))
    tried = sorted(r.lr for r in results)
    lo, hi = min(grid), max(grid)
    for edge, side, beyond in (
        (tried[0], "down", [x for x in tried if x < lo]),
        (tried[-1], "up", [x for x in tried if x > hi]),
    ):
        if math.isclose(best.lr, edge):
            if len(beyond) < max_extensions:
                owed = half_decade_neighbor(best.lr, side)  # type: ignore[arg-type]
                return Selection(None, owed, f"best LR {best.lr:g} is at the {side} edge; run {owed:g} first")
            return Selection(
                best.lr, None, f"best LR {best.lr:g} is at the {side} edge; extension limit ({max_extensions}) reached"
            )
    return Selection(best.lr, None, f"best LR {best.lr:g} is inside the screened range")


# ------------------------------------------------------------------------------------------- test lock


def check_test_lock(
    *,
    finished_folds: Collection[int],
    n_folds: int,
    descends_from_protocol: bool,
    dirty: bool,
    existing_tests: Sequence[RunInfo],
    reason: str | None,
) -> bool:
    """Raise :class:`TestLockError` unless the test set may be evaluated; return True for a re-evaluation."""
    missing = sorted(set(range(n_folds)) - set(finished_folds))
    if missing:
        raise TestLockError(f"CV is incomplete: fold(s) {missing} have not finished")
    if not descends_from_protocol:
        raise TestLockError("the code does not descend from protocol-v1 (the protocol freeze)")
    if dirty:
        raise TestLockError("the working tree has uncommitted changes")
    if existing_tests:
        if reason is None:
            ids = ", ".join(r.run_id for r in existing_tests)
            raise TestLockError(f"this CV was already evaluated on test ({ids}); a re-evaluation needs a reason")
        return True
    return False


# ------------------------------------------------------------------------------------------- test evaluation


def cv_fold_runs(tracker: Tracker, cv_parent_id: str) -> dict[int, str]:
    """``{fold: run id}`` of the CV's finished fold runs (fold 0 is the reused screen run)."""
    parent = tracker.get(cv_parent_id)
    out = {int(c.tags["fold"]): c.run_id for c in tracker.children(cv_parent_id) if c.status == "FINISHED"}
    fold0 = parent.tags.get("fold0_run_id")
    if fold0 and tracker.get(fold0).status == "FINISHED":
        out[0] = fold0
    return out


def _log_eval(
    tracker: Tracker, experiment: str, parent_id: str, name: str, result: EvalResult, tags: dict, out_dir: Path
) -> str:
    run_id = tracker.create_run(experiment, name, parent_id=parent_id, tags=tags)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker.log_rows(run_id, val_rows(result, 0, prefix="test"))
    write_per_image(out_dir / "test_per_image.csv", result)
    summary = {"n_images": len(result.ids), "pixel": summarize_pixels(result.counts), **tags}
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    if result.probs_u8 is not None:
        np.savez_compressed(out_dir / "test_probs.npz", **dict(zip(result.ids, result.probs_u8, strict=True)))
        tracker.log_artifact(run_id, out_dir / "test_probs.npz")
    tracker.log_artifact(run_id, out_dir / "test_per_image.csv")
    tracker.log_artifact(run_id, out_dir / "test_summary.json")
    tracker.set_status(run_id, "FINISHED")
    return run_id


def _ensemble(probs: list[np.ndarray], cache: Cache, ids: Sequence[str]) -> EvalResult:
    mean = np.round(np.mean(np.stack(probs), axis=0)).astype(np.uint8)
    labels = np.asarray(cache.labels["test"][cache.rows("test", ids)])
    valid, truth, pred = labels != IGNORE, labels == 1, mean >= ENSEMBLE_THRESHOLD_U8
    axes = (1, 2)
    counts = np.stack(
        [
            np.sum(pred & truth & valid, axis=axes),
            np.sum(pred & ~truth & valid, axis=axes),
            np.sum(~pred & truth & valid, axis=axes),
            np.sum(~pred & ~truth & valid, axis=axes),
        ],
        axis=1,
    )
    return EvalResult(list(ids), counts.astype(np.int64), np.full(len(ids), np.nan), mean)


def evaluate_test(
    cfg: dict,
    job: Job,
    *,
    tracker: Tracker,
    manifest: Manifest,
    manifest_sha: str,
    cache: Cache,
    paths: MachinePaths,
    device: str = "gpu",
    reevaluation: bool = False,
) -> dict:
    """Score each fold model of ``job``'s arm and their ensemble on the test set, as children of ``job``'s run."""
    info = tracker.get(job.run_id)
    cv_parent_id = info.tags.get("cv_parent_id")
    if not cv_parent_id:
        raise StageError(f"test job {job.run_id} has no cv_parent_id tag")
    n_folds = len(manifest.folds)
    folds = cv_fold_runs(tracker, cv_parent_id)
    missing = sorted(set(range(n_folds)) - set(folds))
    if missing:
        raise StageError(f"CV {cv_parent_id}: fold(s) {missing} have not finished")
    experiment = cfg["study"]["experiment"]
    test_ids = list(manifest.test)
    base_tags = {
        "stage": "test",
        "arm": job.arm or "",
        "test_ids_sha256": ids_sha256(test_ids),
        "manifest_sha256": manifest_sha,
        "reevaluation": str(reevaluation).lower(),
        "git_commit": job.commit,
    }
    tracker.set_tags(job.run_id, {k: v for k, v in base_tags.items() if k != "reevaluation"})
    size = cfg["data"]["image_size"]
    template = {"variables": init_variables(jax.random.key(0), (size, size)), "opt_state": None}
    eval_step = make_eval_step(cfg)
    work = paths.runs_dir / job.run_id
    summary: dict[str, float] = {}
    probs = []
    for k in range(n_folds):
        source = folds[k]
        ckpt = tracker.download(source, "checkpoint_best", work / f"fold{k}" / "download")
        variables = load_checkpoint(ckpt, template)["variables"]
        result = evaluate(
            eval_step, variables, cache, "test", test_ids, cfg["train"]["eval_batch_size"], keep_probs=True
        )
        assert result.probs_u8 is not None
        probs.append(result.probs_u8)
        _log_eval(
            tracker,
            experiment,
            job.run_id,
            f"fold{k}",
            result,
            {**base_tags, "fold": str(k), "source_run_id": source},
            work / f"fold{k}",
        )
        summary[f"fold{k}"] = float(summarize_pixels(result.counts)["micro"]["dice"])
    ensemble = _ensemble(probs, cache, test_ids)
    _log_eval(
        tracker,
        experiment,
        job.run_id,
        "ensemble",
        ensemble,
        {**base_tags, "fold": "ensemble", "source_run_ids": ",".join(folds[k] for k in range(n_folds))},
        work / "ensemble",
    )
    summary["ensemble"] = float(summarize_pixels(ensemble.counts)["micro"]["dice"])
    return summary

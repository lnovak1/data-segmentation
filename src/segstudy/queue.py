"""The job queue, kept in MLflow (spec §9.3).

A **job** is an MLflow run created in status ``SCHEDULED`` whose ``job.*`` tags say what to run: the stage,
the arm, learning rate and fold where the stage needs them, the git commit to run it from, and the config
file at that commit. The worker on the training PC runs the oldest scheduled job; the job's own code, at its
own commit, does the work.
"""

from __future__ import annotations

import math
import socket
from dataclasses import dataclass
from pathlib import Path

from segstudy.optim import ARMS
from segstudy.tracking import RunInfo, Tracker

STAGES = ("manifest", "prepare", "bench", "screen", "cv", "test")
TRAINING_STAGES = ("screen", "cv")
JOB_TAGS = ("job.stage", "job.arm", "job.lr", "job.fold", "job.commit", "job.config")


class JobError(Exception):
    """A job cannot be queued, read or run as asked; the message says why."""


@dataclass(frozen=True)
class Job:
    """What one queued run asks for. ``arm``/``lr``/``fold`` are ``None`` where the stage has none."""

    run_id: str
    stage: str
    arm: str | None
    lr: float | None
    fold: int | None
    commit: str
    config: str

    @classmethod
    def from_run(cls, run: RunInfo) -> Job:
        """Read and check a run's ``job.*`` tags; :class:`JobError` names what is missing or invalid."""
        missing = [t for t in JOB_TAGS if t not in run.tags]
        if missing:
            raise JobError(f"run {run.run_id}: missing tag(s) {', '.join(missing)}")
        t = run.tags
        stage = t["job.stage"]
        if stage not in STAGES:
            raise JobError(f"run {run.run_id}: unknown stage {stage!r} (known: {', '.join(STAGES)})")
        if not t["job.commit"]:
            raise JobError(f"run {run.run_id}: job.commit is empty")
        arm = t["job.arm"] or None
        lr = float(t["job.lr"]) if t["job.lr"] else None
        fold = int(t["job.fold"]) if t["job.fold"] else None
        if stage in (*TRAINING_STAGES, "test") and arm not in ARMS:
            raise JobError(f"run {run.run_id}: stage {stage} needs an arm in {ARMS}, got {arm!r}")
        if stage in TRAINING_STAGES:
            if lr is None or lr <= 0:
                raise JobError(f"run {run.run_id}: stage {stage} needs a positive job.lr")
            if fold is None or fold < 0:
                raise JobError(f"run {run.run_id}: stage {stage} needs a job.fold ≥ 0")
        return cls(run.run_id, stage, arm, lr, fold, t["job.commit"], t["job.config"])


def refresh_parent(tracker: Tracker, parent_id: str) -> None:
    """Recompute a parent run's status from its children: any ``FAILED`` → ``FAILED``; all ``FINISHED`` →
    ``FINISHED``; otherwise (still queued, running or resumable) → ``RUNNING``."""
    statuses = [c.status for c in tracker.children(parent_id)]
    if "FAILED" in statuses:
        status = "FAILED"
    elif statuses and all(s == "FINISHED" for s in statuses):
        status = "FINISHED"
    else:
        status = "RUNNING"
    if tracker.get(parent_id).status != status:
        tracker.set_status(parent_id, status)


# ------------------------------------------------------------------------------------------- submitting

ACTIVE = ("SCHEDULED", "RUNNING", "FINISHED")  # a job in one of these states is never queued again


def _job_tags(
    stage: str, commit: str, config: str, arm: str = "", lr: float | None = None, fold: int | None = None
) -> dict[str, str]:
    return {
        "job.stage": stage,
        "job.arm": arm,
        "job.lr": "" if lr is None else repr(lr),
        "job.fold": "" if fold is None else str(fold),
        "job.commit": commit,
        "job.config": config,
        "job.submitted_from": socket.gethostname(),
    }


def _parent(tracker: Tracker, experiment: str, name: str) -> RunInfo | None:
    found = [r for r in tracker.search(experiment, "tags.role = 'parent'") if r.name == name]
    return found[0] if found else None


def _ensure_parent(tracker: Tracker, experiment: str, name: str, tags: dict[str, str]) -> str:
    existing = _parent(tracker, experiment, name)
    if existing is not None:
        return existing.run_id
    return tracker.create_run(experiment, name, tags={"role": "parent", **tags})


def _same_lr(a: str, b: float) -> bool:
    return bool(a) and math.isclose(float(a), b, rel_tol=1e-9)


def _screen_results(tracker: Tracker, parent_id: str, arm: str, grid: list[float]) -> list:
    """Every screen job of ``arm`` as a :class:`ScreenResult`; refuses until each has a final outcome (D34).

    A finished job scores its best validation micro Dice; a job that diverged (non-finite loss) counts as tried
    with the worst score. A queued, running, killed, or otherwise failed job blocks the selection: picking from
    an incomplete grid would break the equal tuning effort the rule promises.
    """
    from segstudy.stages import ScreenResult

    children = tracker.children(parent_id)
    busy = [c.name for c in children if c.status in ("SCHEDULED", "RUNNING")]
    if busy:
        raise JobError(f"the screen of {arm} still has queued or running jobs: {', '.join(busy)}")
    unfinished = [
        f"{c.name} ({c.status})"
        for c in children
        if c.status == "KILLED"
        or (c.status == "FAILED" and c.tags.get("diverged") != "true")
        or (c.status == "FINISHED" and "best_val_dice" not in c.tags)
    ]
    if unfinished:
        raise JobError(
            f"the screen of {arm} has jobs that did not finish: {', '.join(unfinished)}; resume them "
            "(segstudy resume <run-id>) before the CV"
        )
    results = [
        ScreenResult(
            float(c.tags["job.lr"]), float("-inf") if c.status == "FAILED" else float(c.tags["best_val_dice"]), c.run_id
        )
        for c in children
        if c.status in ("FINISHED", "FAILED")
    ]
    missing = [lr for lr in grid if not any(math.isclose(r.lr, lr, rel_tol=1e-9) for r in results)]
    if missing:
        raise JobError(
            f"the screen of {arm} has no result for LR {', '.join(f'{lr:g}' for lr in missing)}; submit screen first"
        )
    return results


def submit(
    tracker: Tracker,
    *,
    experiment: str,
    stage: str,
    repo: Path,
    config: str = "configs/coco_person.cfg",
    arm: str | None = None,
    extend: str | None = None,
    reason: str | None = None,
) -> list[str]:
    """Queue the jobs of ``stage`` (``SCHEDULED`` runs) and return the new run ids; see spec §9.3.

    Refuses a dirty or unpushed tree. Never queues a job twice: stage-0 jobs are keyed by (stage, commit),
    training and test jobs by (stage, arm, LR, fold), counting jobs that are queued, running or finished.
    """
    from segstudy.config import load_config
    from segstudy.gitinfo import PROTOCOL_TAG, git_state, is_ancestor
    from segstudy.stages import (
        StageError,
        assert_comparable,
        check_test_lock,
        cv_fold_runs,
        earlier_test_evaluations,
        select_lr,
    )

    if stage not in STAGES:
        raise JobError(f"unknown stage {stage!r} (known: {', '.join(STAGES)})")
    state = git_state(repo)
    if state.dirty:
        raise JobError(f"{repo} has uncommitted changes; commit (and push) them first: a job runs from a commit")
    if not state.pushed:
        raise JobError(f"HEAD {state.commit[:12]} is not pushed to origin; push it first: the PC fetches from there")
    cfg = load_config(Path(repo) / config)
    commit, created = state.commit, []
    grid = list(cfg["screen"]["lrs"])

    if stage in ("manifest", "prepare", "bench"):
        if any(
            r.status in ACTIVE and r.tags.get("job.commit") == commit
            for r in tracker.search(experiment, f"tags.`job.stage` = '{stage}'")
        ):
            return []
        name = {"manifest": "manifest/v1", "prepare": "prepare/v1", "bench": "bench"}[stage]
        return [tracker.create_run(experiment, name, tags=_job_tags(stage, commit, config), scheduled=True)]

    arms = [extend] if extend else [arm] if arm else list(ARMS)
    for a in arms:
        if a not in ARMS:
            raise JobError(f"unknown arm {a!r} (known: {', '.join(ARMS)})")
        if stage == "screen":
            parent = _ensure_parent(tracker, experiment, f"screen/{a}", {"stage": "screen", "arm": a})
            children = tracker.children(parent)
            if extend:
                if any(c.status in ("SCHEDULED", "RUNNING") for c in children):
                    continue  # the grid or an extension is still queued or running: nothing new yet
                selection = select_lr(_screen_results(tracker, parent, a, grid), grid, cfg["screen"]["max_extensions"])
                if selection.owed_extension is None:
                    raise JobError(f"the screen of {a} owes no extension ({selection.note})")
                lrs = [selection.owed_extension]
            else:
                lrs = grid
            for lr in lrs:
                if any(c.status in ACTIVE and _same_lr(c.tags.get("job.lr", ""), lr) for c in children):
                    continue
                created.append(
                    tracker.create_run(
                        experiment,
                        f"lr{lr:g}",
                        parent_id=parent,
                        tags=_job_tags("screen", commit, config, a, lr, 0),
                        scheduled=True,
                    )
                )
        elif stage == "cv":
            screen = _parent(tracker, experiment, f"screen/{a}")
            if screen is None:
                raise JobError(f"no screen for {a} yet; submit screen first")
            results = _screen_results(tracker, screen.run_id, a, grid)
            try:
                assert_comparable(
                    [tracker.get(r.run_id) for r in results], ["manifest_sha256", "config_sha256"], f"the screen of {a}"
                )
            except StageError as e:
                raise JobError(str(e)) from e
            selection = select_lr(results, grid, cfg["screen"]["max_extensions"])
            if selection.lr is None:
                raise JobError(f"{a}: {selection.note}; submit screen --extend {a} (an extension is owed) first")
            fold0 = next(
                c
                for c in tracker.children(screen.run_id)
                if c.status == "FINISHED" and _same_lr(c.tags["job.lr"], selection.lr)
            )
            tags = {
                "stage": "cv",
                "arm": a,
                "lr_selected": repr(selection.lr),
                "fold0_run_id": fold0.run_id,
                "screen_run_ids": ",".join(c.run_id for c in tracker.children(screen.run_id)),
                "selection_note": selection.note,
            }
            existing = _parent(tracker, experiment, f"cv/{a}")
            if existing is not None and not _same_lr(existing.tags.get("lr_selected", ""), selection.lr):
                raise JobError(f"cv/{a} was queued with lr {existing.tags.get('lr_selected')}, now {selection.lr:g}")
            parent = existing.run_id if existing else _ensure_parent(tracker, experiment, f"cv/{a}", tags)
            children = tracker.children(parent)
            for k in range(1, cfg["data"]["n_folds"]):
                if any(c.status in ACTIVE and c.tags.get("job.fold") == str(k) for c in children):
                    continue
                created.append(
                    tracker.create_run(
                        experiment,
                        f"fold{k}",
                        parent_id=parent,
                        tags=_job_tags("cv", commit, config, a, selection.lr, k),
                        scheduled=True,
                    )
                )
        else:  # test
            cv = _parent(tracker, experiment, f"cv/{a}")
            if cv is None:
                raise JobError(f"no CV for {a} yet; submit cv and let its {cfg['data']['n_folds']} folds finish")
            earlier = [
                r
                for r in tracker.search(experiment, f"tags.cv_parent_id = '{cv.run_id}'")
                if r.tags.get("job.stage") == "test"
            ]
            if any(r.status in ("SCHEDULED", "RUNNING") for r in earlier):
                continue
            check_test_lock(
                finished_folds=cv_fold_runs(tracker, cv.run_id).keys(),
                n_folds=cfg["data"]["n_folds"],
                descends_from_protocol=is_ancestor(repo, PROTOCOL_TAG, commit),
                dirty=state.dirty,
                existing_tests=earlier_test_evaluations(tracker, experiment, cv.run_id),
                reason=reason,
            )
            tags = {**_job_tags("test", commit, config, a), "cv_parent_id": cv.run_id}
            if reason:
                tags["job.reason"] = reason
            created.append(tracker.create_run(experiment, f"test/{a}", tags=tags, scheduled=True))
    return created


# ------------------------------------------------------------------------------------------- watching


def status(tracker: Tracker, experiment: str, limit: int = 50) -> list[dict[str, str]]:
    """The newest ``limit`` runs of the experiment, with what a person watching the queue needs."""
    rows = []
    for r in tracker.search(experiment, "", order_by=["attributes.start_time DESC"])[:limit]:
        t = r.tags
        rows.append(
            {
                "run_id": r.run_id,
                "name": r.name,
                "status": r.status,
                "stage": t.get("job.stage") or t.get("stage", ""),
                "arm": t.get("job.arm") or t.get("arm", ""),
                "lr": t.get("job.lr", ""),
                "fold": t.get("job.fold", ""),
                "heartbeat": t.get("heartbeat", ""),
                "error": t.get("error", ""),
                "backup_error": t.get("backup_error", ""),
            }
        )
    return rows


def cancel(tracker: Tracker, run_id: str) -> None:
    """A queued job is killed at once; a running one is asked to stop at its next step (it checkpoints)."""
    run = tracker.get(run_id)
    if run.status == "SCHEDULED":
        tracker.set_status(run_id, "KILLED")
    elif run.status == "RUNNING":
        tracker.set_tags(run_id, {"cancel_requested": "true"})
    else:
        raise JobError(f"run {run_id} is {run.status}; only SCHEDULED or RUNNING jobs can be cancelled")


def resume(tracker: Tracker, run_id: str) -> None:
    """Put a ``KILLED`` or ``FAILED`` job back in the queue; a training job continues from its checkpoint.

    The error of the failed attempt moves from the tag ``error`` to ``error_before_resume``: the record stays,
    and the job no longer shows an old error while it runs or after it finishes."""
    run = tracker.get(run_id)
    if run.status not in ("KILLED", "FAILED"):
        raise JobError(f"run {run_id} is {run.status}; only KILLED or FAILED jobs can be resumed")
    tags = {"cancel_requested": "false"}
    if run.tags.get("error"):
        tags |= {"error": "", "error_before_resume": run.tags["error"]}
    tracker.set_tags(run_id, tags)
    tracker.set_status(run_id, "SCHEDULED")

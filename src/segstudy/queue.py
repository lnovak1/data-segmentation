"""The job queue, kept in MLflow (spec §9.3).

A **job** is an MLflow run created in status ``SCHEDULED`` whose ``job.*`` tags say what to run: the stage,
the arm, learning rate and fold where the stage needs them, the git commit to run it from, and the config
file at that commit. The worker on the training PC runs the oldest scheduled job; the job's own code, at its
own commit, does the work.
"""

from __future__ import annotations

from dataclasses import dataclass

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

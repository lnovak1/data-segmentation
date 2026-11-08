"""The worker on the training PC: drains the MLflow job queue one job at a time (spec §9.4; D19, D21).

For each ``SCHEDULED`` run, oldest first, the worker:

1. **validates** it — known stage and arguments; the commit exists on ``origin``; the config file exists at
   that commit; screen, CV and test commits descend from ``protocol-v1``. An invalid job is marked
   ``FAILED`` with the reason in the tag ``error``;
2. **checks out** the commit into a clean worktree (one per commit, reused) and syncs the locked environment
   there, so a job always runs exactly the code it was submitted with;
3. **runs** ``segstudy run-job <run-id>`` in that worktree as a child process — the job's own code does the
   work; a non-zero exit with the run still open marks it ``FAILED``;
4. refreshes the parent run's status and **backs up** the MLflow database (SQLite online backup) and new
   artifact files to ``SEGSTUDY_BACKUP_DIR``. A backup failure is recorded on the job as ``backup_error`` and
   never fails it.

On start, runs left ``RUNNING`` by this host (a crash, a reboot) are run again first; a training job resumes
from its ``checkpoint_last/``. SIGTERM is forwarded to the running job, which checkpoints and stops.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import IO

from segstudy.config import MachinePaths
from segstudy.gitinfo import PROTOCOL_TAG, commit_on_remote, is_ancestor
from segstudy.queue import Job, JobError, refresh_parent
from segstudy.tracking import Tracker

log = logging.getLogger("segstudy.worker")
Runner = Callable[[Path, str], int]
NEEDS_PROTOCOL = ("screen", "cv", "test")


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=check)


class WorkerError(Exception):
    """The worker cannot run (for example, another worker already runs on this machine)."""


class Worker:
    """One process, one GPU, one job at a time — and one worker per machine (a lock file)."""

    def __init__(
        self,
        tracker: Tracker,
        paths: MachinePaths,
        *,
        experiment: str,
        host: str | None = None,
        poll_seconds: float = 30.0,
        runner: Runner | None = None,
        sync_env: bool = True,
        remote: str = "origin",
    ) -> None:
        self.tracker, self.paths, self.experiment = tracker, paths, experiment
        self.host = host or socket.gethostname()
        self.poll_seconds, self.sync_env, self.remote = poll_seconds, sync_env, remote
        self.runner: Runner = runner or self._run_child
        self._child: subprocess.Popen | None = None

    # --------------------------------------------------------------------------------------- picking

    def _fail(self, run_id: str, reason: str) -> None:
        log.warning("job %s refused: %s", run_id, reason)
        self.tracker.set_tags(run_id, {"error": reason[:4000], "worker.host": self.host})
        self.tracker.set_status(run_id, "FAILED")

    def next_job(self) -> Job | None:
        """The oldest valid ``SCHEDULED`` job; unreadable ones are marked ``FAILED`` on the way."""
        for run in self.tracker.search(self.experiment, "attributes.status = 'SCHEDULED'"):
            try:
                return Job.from_run(run)
            except JobError as e:
                self._fail(run.run_id, str(e))
        return None

    def _fetch(self) -> None:
        _git(self.paths.repo_dir, "fetch", "-q", "--tags", self.remote)

    def validate(self, job: Job) -> str | None:
        """Why ``job`` must not run, or ``None``."""
        self._fetch()
        if not commit_on_remote(self.paths.repo_dir, job.commit, self.remote):
            return f"commit {job.commit} is not on {self.remote}; push it and submit again"
        if _git(self.paths.repo_dir, "cat-file", "-e", f"{job.commit}:{job.config}", check=False).returncode:
            return f"config {job.config} does not exist at commit {job.commit[:12]}"
        if job.stage in NEEDS_PROTOCOL and not is_ancestor(self.paths.repo_dir, PROTOCOL_TAG, job.commit):
            return f"stage {job.stage} needs a commit that descends from {PROTOCOL_TAG} (the protocol freeze)"
        return None

    def recover(self) -> list[Job]:
        """Jobs this host left ``RUNNING`` (a crash or reboot): they run again first."""
        out = []
        for run in self.tracker.search(self.experiment, "attributes.status = 'RUNNING'"):
            if run.tags.get("worker.host") == self.host and "job.stage" in run.tags:
                with contextlib.suppress(JobError):
                    out.append(Job.from_run(run))
        return out

    # --------------------------------------------------------------------------------------- running

    def worktree(self, commit: str) -> Path:
        """A clean checkout of ``commit`` (created once, reused), with the locked environment synced."""
        wt = self.paths.worktrees_dir / commit
        if not (wt / ".git").exists():
            self.paths.worktrees_dir.mkdir(parents=True, exist_ok=True)
            _git(self.paths.repo_dir, "worktree", "add", "--detach", str(wt), commit)
        if self.sync_env:
            subprocess.run(["uv", "sync", "--locked", "--extra", "cuda"], cwd=wt, check=True)
        return wt

    def _run_child(self, worktree: Path, run_id: str) -> int:
        """``uv run --no-sync segstudy run-job <run-id>`` in the worktree (the sync already happened)."""
        cmd = [
            "uv",
            "run",
            "--no-sync",
            "--project",
            str(worktree),
            "segstudy",
            "run-job",
            run_id,
            "--repo",
            str(worktree),
        ]
        self._child = subprocess.Popen(cmd, cwd=worktree)
        try:
            return self._child.wait()
        finally:
            self._child = None

    def execute(self, job: Job) -> str:
        """Validate, run and record one job; return its final status."""
        reason = self.validate(job)
        if reason is not None:
            self._fail(job.run_id, reason)
            return "FAILED"
        self.tracker.set_tags(job.run_id, {"worker.host": self.host})
        log.info("job %s: stage %s at %s", job.run_id, job.stage, job.commit[:12])
        try:
            code = self.runner(self.worktree(job.commit), job.run_id)
        except Exception as e:  # a worktree or environment that cannot be prepared
            self._fail(job.run_id, f"could not start the job: {type(e).__name__}: {e}")
            code = None
        info = self.tracker.get(job.run_id)
        if code not in (None, 0) and info.status in ("RUNNING", "SCHEDULED"):
            self._fail(job.run_id, f"the job process ended with exit {code} without recording a result")
        info = self.tracker.get(job.run_id)
        parent = info.tags.get("mlflow.parentRunId")
        if parent:
            with contextlib.suppress(Exception):
                refresh_parent(self.tracker, parent)
        try:
            self.backup()
        except Exception as e:  # D21: a failed backup is reported, never fatal
            log.error("backup failed: %s", e)
            self.tracker.set_tags(job.run_id, {"backup_error": f"{type(e).__name__}: {e}"[:1000]})
        return self.tracker.get(job.run_id).status

    # --------------------------------------------------------------------------------------- backups

    def backup(self) -> None:
        """Copy the MLflow database (consistent online backup) and any new or changed artifact file."""
        dst = self.paths.backup_dir
        dst.mkdir(parents=True, exist_ok=True)
        db = self.paths.mlflow_dir / "mlflow.db"
        if db.exists():
            tmp = dst / "mlflow.db.tmp"
            with contextlib.closing(sqlite3.connect(db)) as src, contextlib.closing(sqlite3.connect(tmp)) as out:
                src.backup(out)
            os.replace(tmp, dst / "mlflow.db")
        artifacts = self.paths.mlflow_dir / "artifacts"
        for path in artifacts.rglob("*") if artifacts.exists() else ():
            if path.is_file():
                target = dst / "artifacts" / path.relative_to(artifacts)
                st = path.stat()
                if target.exists() and target.stat().st_size == st.st_size and target.stat().st_mtime >= st.st_mtime:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)

    # --------------------------------------------------------------------------------------- the loop

    def stop_child(self) -> None:
        """Forward SIGTERM to the running job (it checkpoints and ends ``KILLED``)."""
        if self._child is not None and self._child.poll() is None:
            self._child.send_signal(signal.SIGTERM)

    def _lock(self) -> IO[str]:
        """Hold ``$SEGSTUDY_HOME/run/worker.lock``: a second worker would re-run the live job beside it."""
        path = self.paths.home / "run" / "worker.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise WorkerError(f"another worker is already running on this machine ({path} is locked)") from None
        return handle

    def serve_forever(self, stop: threading.Event) -> None:
        """Take the machine's worker lock, wait for the server, re-run this host's interrupted jobs, then poll
        until ``stop`` is set."""
        lock = self._lock()
        try:
            self.tracker.require_server()
            pending = self.recover()
            while not stop.is_set():
                job = pending.pop(0) if pending else self.next_job()
                if job is None:
                    stop.wait(self.poll_seconds)
                    continue
                self.execute(job)
        finally:
            lock.close()

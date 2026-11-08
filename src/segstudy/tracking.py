"""Every MLflow call of the study goes through :class:`Tracker` (spec §8; D15).

MLflow is the single source of results: each run's parameters, tags (stage, fold, hashes of the code, the
manifest and the id lists it used), metrics and artifacts are logged here, and the report is built from it
alone. It is also the job queue (spec §9.3): a job is a run created in status ``SCHEDULED``.

Only :class:`mlflow.tracking.MlflowClient` is used, with explicit run ids — no "active run" global state —
so parent/child runs (``mlflow.parentRunId``) and scheduled runs are plain data.

The study logs to the MLflow server on the training PC. A local store (SQLite or files) is refused unless
``allow_local=True``, which only the tests pass: nothing ever falls back silently to a local ``./mlruns``.
"""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # keep MLflow's start-up hint out of the run logs

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

MAX_PARAMS, MAX_METRICS, MAX_TAGS = 100, 1000, 100
TERMINAL = ("FINISHED", "FAILED", "KILLED")


class TrackingError(Exception):
    """The tracking server is unreachable, or a local store was used without permission."""


@dataclass(frozen=True)
class MetricRow:
    """One metric value at one optimizer step."""

    key: str
    value: float
    step: int


@dataclass(frozen=True)
class RunInfo:
    """What the study reads back about a run."""

    run_id: str
    experiment_id: str
    name: str
    status: str
    start_time: int
    tags: dict[str, str]
    params: dict[str, str]
    metrics: dict[str, float]


def flatten_config(cfg: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """``{"section.key": value}`` with values as strings (lists joined by ", "), for :meth:`Tracker.log_params`."""
    out = {}
    for section, values in cfg.items():
        for key, value in values.items():
            out[f"{section}.{key}"] = ", ".join(str(v) for v in value) if isinstance(value, list) else str(value)
    return out


def _chunks(items: Sequence[Any], n: int) -> list[Sequence[Any]]:
    return [items[i : i + n] for i in range(0, len(items), n)]


class Tracker:
    """A thin, explicit wrapper around one MLflow tracking URI."""

    def __init__(self, uri: str, *, allow_local: bool = False, artifact_root: Path | None = None) -> None:
        self.uri = uri
        self.remote = uri.startswith(("http://", "https://"))
        if not self.remote and not allow_local:
            raise TrackingError(
                f"{uri} is a local tracking store; the study logs to the MLflow server "
                "(set SEGSTUDY_TRACKING_URI=http://<training-pc>:5000)"
            )
        self.artifact_root = artifact_root
        self.client = MlflowClient(tracking_uri=uri)

    # --------------------------------------------------------------------------------------- server

    def require_server(self, wait_seconds: float = 120.0, interval: float = 2.0) -> None:
        """Wait until ``<uri>/health`` answers 200 (the server may still be starting after a reboot)."""
        if not self.remote:
            return
        deadline = time.monotonic() + wait_seconds
        last = ""
        while True:
            try:
                with urllib.request.urlopen(self.uri.rstrip("/") + "/health", timeout=5) as resp:
                    if resp.status == 200:
                        return
                    last = f"HTTP {resp.status}"
            except (urllib.error.URLError, OSError) as e:
                last = str(e)
            if time.monotonic() >= deadline:
                raise TrackingError(f"MLflow server {self.uri} unreachable after {wait_seconds:.0f} s ({last})")
            time.sleep(interval)

    # --------------------------------------------------------------------------------------- runs

    def experiment_id(self, name: str) -> str:
        """The experiment's id, creating it on first use."""
        exp = self.client.get_experiment_by_name(name)
        if exp is not None:
            return exp.experiment_id
        location = None if self.artifact_root is None else str(Path(self.artifact_root) / name)
        try:
            return self.client.create_experiment(name, artifact_location=location)
        except Exception:  # created concurrently by another process
            exp = self.client.get_experiment_by_name(name)
            if exp is None:
                raise
            return exp.experiment_id

    def create_run(
        self,
        experiment: str,
        name: str,
        *,
        parent_id: str | None = None,
        tags: Mapping[str, Any] | None = None,
        scheduled: bool = False,
    ) -> str:
        """A new run; ``scheduled=True`` leaves it ``SCHEDULED`` (a queued job), otherwise ``RUNNING``."""
        all_tags = {k: str(v) for k, v in (tags or {}).items()}
        if parent_id is not None:
            all_tags["mlflow.parentRunId"] = parent_id
        run = self.client.create_run(self.experiment_id(experiment), run_name=name, tags=all_tags)
        if scheduled:
            self.client.update_run(run.info.run_id, status="SCHEDULED")
        return run.info.run_id

    def set_status(self, run_id: str, status: str) -> None:
        """``RUNNING``/``SCHEDULED`` keep the run open; ``FINISHED``/``FAILED``/``KILLED`` end it."""
        if status in TERMINAL:
            self.client.set_terminated(run_id, status)
        else:
            self.client.update_run(run_id, status=status)

    def set_tags(self, run_id: str, tags: Mapping[str, Any]) -> None:
        items = [RunTag(k, str(v)) for k, v in tags.items()]
        for chunk in _chunks(items, MAX_TAGS):
            self.client.log_batch(run_id, tags=list(chunk))

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        items = [Param(k, str(v)) for k, v in params.items()]
        for chunk in _chunks(items, MAX_PARAMS):
            self.client.log_batch(run_id, params=list(chunk))

    def log_rows(self, run_id: str, rows: Sequence[MetricRow]) -> None:
        now = int(time.time() * 1000)
        items = [Metric(r.key, float(r.value), now, int(r.step)) for r in rows]
        for chunk in _chunks(items, MAX_METRICS):
            self.client.log_batch(run_id, metrics=list(chunk))

    def metric_history(self, run_id: str, key: str) -> list[MetricRow]:
        hist = self.client.get_metric_history(run_id, key)
        return sorted((MetricRow(m.key, m.value, m.step) for m in hist), key=lambda r: r.step)

    def last_step(self, run_id: str, key: str) -> int:
        """The highest step logged for ``key``; −1 if none."""
        hist = self.client.get_metric_history(run_id, key)
        return max((m.step for m in hist), default=-1)

    # --------------------------------------------------------------------------------------- artifacts

    def log_artifact(self, run_id: str, path: Path, artifact_path: str | None = None) -> None:
        """Upload a file, or a directory as ``artifact_path`` (default: its own name)."""
        path = Path(path)
        if path.is_dir():
            self.client.log_artifacts(run_id, str(path), artifact_path or path.name)
        else:
            self.client.log_artifact(run_id, str(path), artifact_path)

    def download(self, run_id: str, artifact_path: str, dst: Path) -> Path:
        Path(dst).mkdir(parents=True, exist_ok=True)
        return Path(self.client.download_artifacts(run_id, artifact_path, str(dst)))

    # --------------------------------------------------------------------------------------- reading

    @staticmethod
    def _info(run: Any) -> RunInfo:
        return RunInfo(
            run_id=run.info.run_id,
            experiment_id=run.info.experiment_id,
            name=run.info.run_name or "",
            status=run.info.status,
            start_time=run.info.start_time or 0,
            tags=dict(run.data.tags),
            params=dict(run.data.params),
            metrics=dict(run.data.metrics),
        )

    def get(self, run_id: str) -> RunInfo:
        return self._info(self.client.get_run(run_id))

    def search(self, experiment: str, filter_string: str = "", order_by: Sequence[str] = ()) -> list[RunInfo]:
        """All runs of ``experiment`` matching ``filter_string``, oldest first unless ``order_by`` says otherwise."""
        exp = self.client.get_experiment_by_name(experiment)
        if exp is None:
            return []
        order = list(order_by) or ["attributes.start_time ASC"]
        out, token = [], None
        while True:
            page = self.client.search_runs(
                [exp.experiment_id], filter_string, max_results=1000, order_by=order, page_token=token
            )
            out += [self._info(r) for r in page]
            token = page.token
            if not token:
                return out

    def children(self, parent_id: str) -> list[RunInfo]:
        """The runs whose ``mlflow.parentRunId`` is ``parent_id``, oldest first."""
        parent = self.client.get_run(parent_id)
        exp = self.client.get_experiment(parent.info.experiment_id)
        return self.search(exp.name, f"tags.mlflow.parentRunId = '{parent_id}'")

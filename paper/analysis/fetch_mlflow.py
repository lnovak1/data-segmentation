"""Pull from MLflow the numbers the article needs beyond ``segstudy report`` (read-only).

``segstudy report`` (``src/segstudy/report.py``) builds the protocol's results: the paired test difference,
the bootstrap, every test metric and the curves. The article also describes *how* the arms got there
(validation score after each validation, training loss, size of the update), what each optimizer costs and
which test images the ensembles disagree on. The cost and the training curves are secondary quantities of
the protocol; the other analyses are post hoc (decision D37). This script only collects their raw material,
``supplementary.py`` turns it into the tables.

Run it from the repository root with the training PC reachable::

    SEGSTUDY_TRACKING_URI=http://<training-pc>:5000 uv run python paper/analysis/fetch_mlflow.py

Nothing is written to MLflow. Four small tables go to ``paper/analysis/data/``:

* ``training_runs.csv`` — the 39 training runs (23 of the learning-rate screens, 16 more for the
  cross-validations): learning rate, best validation micro Dice and its step, and the run's duration.
* ``validation_history.csv`` — validation micro Dice after each of the 10 validations of the 20 fold runs.
* ``train_windows.csv`` — for the same runs, the training loss, update norm and gradient norm averaged over
  the 1,250 steps before each validation.
* ``bench.csv`` — the cost of one optimizer update measured by ``segstudy bench``.

**Which benchmark.** ``segstudy bench`` ran three times: on 2026-11-08 with the two primary arms, on 2026-11-16
with three, after ELO-Celo2 was added (D39), and on 2026-11-19 with all four, after Quant-ELO-Celo2 was added
(D43). The table takes every arm from the newest finished run that measured them all, so the figures come from
one job on one day. The earlier runs stay in MLflow.

The four ensembles' per-image test tables are downloaded to the report's own cache
(``reports/coco_person/.downloads/``, not committed) if they are not there yet.

**Duration of a run.** MLflow's ``start_time`` is when the job was *queued*, so it is not used. The worker
writes the tag ``started`` when the run begins, and MLflow records ``end_time`` when it ends: the duration
is the difference. It includes compilation, the ten validations and the checkpoints.

Like the report, this script is not part of the test suite; ``supplementary.py`` re-checks the tables.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from segstudy.tracking import RunInfo, Tracker

EXPERIMENT = "coco-person"
# The two primary arms, then the added ones (D39, D43, D54). The fifth is reported by the six-page article only.
ARMS = ("celo2", "adamw", "elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2")
# The arms of the update benchmark; the fifth was timed apart (docs/findings/2026-12-02-quant-amp-elo-celo2-cost.md).
BENCH_ARMS = ARMS[:4]
MAX_STEPS = 12_500  # configs/coco_person.cfg: [train] max_steps
WINDOW = 1_250  # configs/coco_person.cfg: [train] eval_every

REPO = Path(__file__).resolve().parents[2]
REPORT = REPO / "reports" / "coco_person"
DATA = Path(__file__).resolve().parent / "data"


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path.relative_to(REPO)} ({len(rows)} rows)")


def minutes(tracker: Tracker, run: RunInfo) -> float:
    """Duration of a run in minutes: the worker's ``started`` tag to MLflow's ``end_time``."""
    started = datetime.fromisoformat(run.tags["started"])
    ended_ms = tracker.client.get_run(run.run_id).info.end_time
    return (ended_ms / 1000 - started.timestamp()) / 60


def per_step(tracker: Tracker, run_id: str, key: str) -> np.ndarray:
    """A metric logged at every optimizer step, as an array indexed by step − 1."""
    rows = tracker.metric_history(run_id, key)
    if [r.step for r in rows] != list(range(1, MAX_STEPS + 1)):
        raise SystemExit(f"run {run_id}: {key} is not logged once per step from 1 to {MAX_STEPS}")
    return np.array([r.value for r in rows])


def training_runs(tracker: Tracker, runs: list[RunInfo]) -> list[dict]:
    """One row per training run: a run of stage screen or cv that has a learning rate (parents have none)."""
    rows = []
    for run in runs:
        tags = run.tags
        if tags.get("stage") not in ("screen", "cv") or "lr" not in tags:
            continue
        if tags.get("superseded_by"):  # stopped and replaced on purpose by a new run (D58: the fifth arm's fold 1)
            continue
        if run.status != "FINISHED":
            raise SystemExit(f"training run {run.run_id} is {run.status}, not FINISHED")
        rows.append(
            {
                "arm": tags["arm"],
                "stage": tags["stage"],
                "fold": tags["fold"],
                "lr": tags["lr"],
                "run_id": run.run_id,
                "best_val_dice": tags["best_val_dice"],
                "best_step": tags["best_step"],
                "started": tags["started"],
                "minutes": f"{minutes(tracker, run):.3f}",
            }
        )
    return sorted(rows, key=lambda r: (r["arm"], float(r["lr"]), r["stage"], int(r["fold"])))


def fold_histories(tracker: Tracker, fold_runs: dict[str, dict[str, str]]) -> tuple[list[dict], list[dict]]:
    """Validation micro Dice per validation, and training statistics per 1,250-step window, for the fold runs."""
    validation, windows = [], []
    for arm in ARMS:
        for fold, run_id in sorted(fold_runs[arm].items()):
            for row in tracker.metric_history(run_id, "val/dice_micro"):
                validation.append({"arm": arm, "fold": fold, "step": row.step, "val_dice_micro": repr(row.value)})
            series = {key: per_step(tracker, run_id, f"train/{key}") for key in ("loss", "update_norm", "grad_norm")}
            for first in range(0, MAX_STEPS, WINDOW):
                window = {key: float(values[first : first + WINDOW].mean()) for key, values in series.items()}
                windows.append(
                    {"arm": arm, "fold": fold, "first_step": first + 1, "last_step": first + WINDOW}
                    | {key: repr(value) for key, value in window.items()}
                )
            print(f"read {arm} fold {fold} ({run_id[:8]})", flush=True)
    return validation, windows


def bench(runs: list[RunInfo]) -> list[dict]:
    """The newest ``segstudy bench`` run that measured every arm: time and memory of one optimizer update on the
    real parameter tree."""
    found = [
        run
        for run in runs
        if run.tags.get("job.stage") == "bench"
        and run.status == "FINISHED"
        and all(f"bench/{arm}/ms_mean" in run.metrics for arm in BENCH_ARMS)
    ]
    if not found:
        raise SystemExit("no finished bench run measured all the arms: run `segstudy submit bench`")
    newest = max(found, key=lambda run: run.tags["started"])
    metrics = newest.metrics
    return [
        {
            "arm": arm,
            "run_id": newest.run_id,
            "update_ms_mean": repr(metrics[f"bench/{arm}/ms_mean"]),
            "update_ms_sd": repr(metrics[f"bench/{arm}/ms_std"]),
            "opt_state_mib": repr(metrics[f"bench/{arm}/opt_state_mb"]),
            "peak_mem_mib": repr(metrics[f"bench/{arm}/peak_mem_mb"]),
        }
        for arm in BENCH_ARMS
    ]


def main() -> None:
    uri = os.environ.get("SEGSTUDY_TRACKING_URI")
    if not uri:
        raise SystemExit("SEGSTUDY_TRACKING_URI is not set: point it at the MLflow server")
    tracker = Tracker(uri)
    tracker.require_server(wait_seconds=10)
    sources = json.loads((REPORT / "sources.json").read_text())  # the run ids the report was built from
    runs = tracker.search(EXPERIMENT)

    write_csv(
        DATA / "training_runs.csv",
        ["arm", "stage", "fold", "lr", "run_id", "best_val_dice", "best_step", "started", "minutes"],
        training_runs(tracker, runs),
    )
    validation, windows = fold_histories(tracker, {arm: sources[arm]["fold_runs"] for arm in ARMS})
    write_csv(DATA / "validation_history.csv", ["arm", "fold", "step", "val_dice_micro"], validation)
    write_csv(
        DATA / "train_windows.csv",
        ["arm", "fold", "first_step", "last_step", "loss", "update_norm", "grad_norm"],
        windows,
    )
    write_csv(
        DATA / "bench.csv",
        ["arm", "run_id", "update_ms_mean", "update_ms_sd", "opt_state_mib", "peak_mem_mib"],
        bench(runs),
    )
    for arm in ARMS:  # the per-image tables of the ensembles, into the report's cache
        dst = REPORT / ".downloads" / arm
        if not (dst / "test_per_image.csv").exists():
            tracker.download(sources[arm]["children"]["ensemble"], "test_per_image.csv", dst)
            print(f"downloaded {arm}'s per-image test table")


if __name__ == "__main__":
    main()

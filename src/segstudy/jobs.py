"""Run one queued job, whatever its stage (spec §7.2–§7.5, §9.3–§9.4).

``segstudy run-job <run-id>`` is what the worker starts, in a clean worktree of the job's commit. It reads
the job's tags, loads the config *at that commit*, marks the run ``RUNNING`` and dispatches:

* ``manifest`` — build the manifest and its leakage audit (:mod:`segstudy.data.build`) and log
  ``manifest.json``, ``audit.json`` and ``audit.html`` as artifacts (the user commits the manifest);
* ``prepare`` — verify and download the manifest's images and build its cache;
* ``bench`` — time each optimizer's update step, each arm in its own process;
* ``screen`` / ``cv`` — one fold run (:func:`segstudy.train.run_fold`);
* ``test`` — check the test lock, then score the fold models and their ensemble on the test set.

While it runs, a heartbeat thread sets the tag ``heartbeat`` and watches for ``cancel_requested``; SIGTERM and
a cancel request both make a training job checkpoint at the current step and end ``KILLED``. Any exception
ends the job ``FAILED`` with the tag ``error``. Every job uploads its log as ``logs/job.log`` and refreshes
its parent run's status.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import jax
from PIL import Image

from segstudy.config import MachinePaths, apply_xla_flags, load_config
from segstudy.data import coco
from segstudy.data.audit import write_audit_page
from segstudy.data.build import build_coco_manifest
from segstudy.data.cache import Cache, build_cache
from segstudy.data.manifest import load_manifest, write_manifest
from segstudy.gitinfo import PROTOCOL_TAG, is_ancestor, is_dirty
from segstudy.model import pretrained_variables
from segstudy.optim import ARMS
from segstudy.queue import Job, refresh_parent
from segstudy.stages import StageError, check_test_lock, cv_fold_runs, evaluate_test
from segstudy.tracking import MetricRow, Tracker
from segstudy.train import Stopped, run_fold
from segstudy.weights import fetch_encoder, fetch_theta

log = logging.getLogger("segstudy.jobs")


def cache_dir_for(paths: MachinePaths, manifest_sha: str) -> Path:
    """The cache folder of one manifest (a new manifest never overwrites an old cache)."""
    return paths.cache_dir / f"manifest-{manifest_sha[:12]}"


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _thumbnail(path: Path) -> bytes:
    with Image.open(path) as src:
        im = src.convert("RGB")
    im.thumbnail((256, 256))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _encoder(cfg: dict, paths: MachinePaths, size: int) -> dict:
    m = cfg["model"]
    encoder_file = (
        fetch_encoder(m["encoder_repo"], m["encoder_revision"], m["encoder_sha256"], paths.weights_dir / "encoder")
        if m["pretrained"]
        else None
    )
    return pretrained_variables(jax.random.key(0), encoder_file, (size, size))


def _stage_manifest(cfg: dict, job: Job, tracker: Tracker, paths: MachinePaths, work: Path) -> None:
    manifest, summary, pairs = build_coco_manifest(
        cfg, paths, job.commit, _encoder(cfg, paths, 256), annotations_url=coco.ANNOTATIONS_URL
    )
    write_manifest(work / "manifest.json", manifest)
    (work / "audit.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    index = {**{i: "train2017" for i in manifest.pool}, **{i: "val2017" for i in manifest.test}}
    write_audit_page(work / "audit.html", pairs, lambda i: _thumbnail(paths.images_dir / index[i] / f"{i}.jpg"))
    for name in ("manifest.json", "audit.json", "audit.html"):
        tracker.log_artifact(job.run_id, work / name)
    tracker.set_tags(
        job.run_id,
        {
            "manifest_pool": len(manifest.pool),
            "manifest_test": len(manifest.test),
            "manifest_groups": len(manifest.groups),
            "manifest_dropped": len(manifest.dropped_test_duplicates),
            "audit_violations": len(summary["violations"]),
        },
    )


def _stage_prepare(cfg: dict, job: Job, tracker: Tracker, paths: MachinePaths) -> None:
    manifest, sha = load_manifest(cfg["study"]["manifest"])
    folder, annotations_sha = coco.fetch_annotations(paths.annotations_dir, coco.ANNOTATIONS_URL)
    if annotations_sha != manifest.annotations_sha256:
        raise StageError(f"annotations zip sha256 {annotations_sha} != manifest {manifest.annotations_sha256}")
    indexes = {s: coco.CocoIndex.from_json(folder / f"instances_{s}.json", s) for s in ("train2017", "val2017")}
    images = [indexes["train2017"].images[i] for i in manifest.pool] + [
        indexes["val2017"].images[i] for i in manifest.test
    ]
    coco.download_images(images, paths.images_dir, expected_sha256=manifest.sha256)
    out = build_cache(manifest, sha, indexes, paths.images_dir, cache_dir_for(paths, sha), cfg["data"]["image_size"])
    tracker.set_tags(job.run_id, {"manifest_sha256": sha, "cache_dir": str(out)})


def _stage_bench(cfg: dict, job: Job, tracker: Tracker, paths: MachinePaths, steps: tuple[int, int]) -> None:
    rows, tags = [], {}
    for arm in ARMS:
        cmd = [
            sys.executable,
            "-m",
            "segstudy.bench",
            "--arm",
            arm,
            "--n-warmup",
            str(steps[0]),
            "--n-steps",
            str(steps[1]),
            "--size",
            str(cfg["data"]["image_size"]),
        ]
        if arm == "celo2":
            sha = cfg["optim.celo2"]["theta_sha256"]
            cmd += ["--theta-file", str(fetch_theta(sha, paths.weights_dir / "celo2")), "--theta-sha256", sha]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)  # one process per arm: clean peaks
        r = json.loads(out.stdout.strip().splitlines()[-1])
        rows += [MetricRow(f"bench/{arm}/{k}", float(r[k]), 0) for k in ("ms_mean", "ms_std", "opt_state_mb")]
        if r["peak_mem_mb"] is not None:
            rows.append(MetricRow(f"bench/{arm}/peak_mem_mb", float(r["peak_mem_mb"]), 0))
        tags[f"bench/{arm}/device"] = r["device"]
    tracker.log_rows(job.run_id, rows)
    tracker.set_tags(job.run_id, tags)


def _stage_train(
    cfg: dict, job: Job, tracker: Tracker, paths: MachinePaths, device: str, stop: threading.Event
) -> None:
    manifest, sha = load_manifest(cfg["study"]["manifest"])
    cache = Cache.open(cache_dir_for(paths, sha), sha)
    run_fold(
        cfg,
        job,
        tracker=tracker,
        manifest=manifest,
        manifest_sha=sha,
        cache=cache,
        paths=paths,
        device=device,
        stop=stop,
    )


def _stage_test(cfg: dict, job: Job, tracker: Tracker, paths: MachinePaths, repo_root: Path, device: str) -> None:
    manifest, sha = load_manifest(cfg["study"]["manifest"])
    info = tracker.get(job.run_id)
    cv_parent = info.tags.get("cv_parent_id")
    if not cv_parent:
        raise StageError(f"test job {job.run_id} has no cv_parent_id tag")
    experiment = cfg["study"]["experiment"]
    earlier = [
        r
        for r in tracker.search(experiment, f"tags.cv_parent_id = '{cv_parent}' and attributes.status = 'FINISHED'")
        if r.run_id != job.run_id and r.tags.get("job.stage") == "test"
    ]
    reevaluation = check_test_lock(
        finished_folds=cv_fold_runs(tracker, cv_parent).keys(),
        n_folds=len(manifest.folds),
        descends_from_protocol=is_ancestor(repo_root, PROTOCOL_TAG, job.commit),
        dirty=is_dirty(repo_root),
        existing_tests=earlier,
        reason=info.tags.get("job.reason") or None,
    )
    tracker.set_tags(job.run_id, {"reevaluation": str(reevaluation).lower()})
    cache = Cache.open(cache_dir_for(paths, sha), sha)
    evaluate_test(
        cfg,
        job,
        tracker=tracker,
        manifest=manifest,
        manifest_sha=sha,
        cache=cache,
        paths=paths,
        device=device,
        reevaluation=reevaluation,
    )


def run_job(
    run_id: str,
    *,
    tracker: Tracker,
    paths: MachinePaths,
    repo_root: Path,
    device: str = "gpu",
    heartbeat_seconds: float = 60.0,
    bench_steps: tuple[int, int] = (20, 200),
) -> str:
    """Run the queued job ``run_id`` and return its final status (see the module docstring)."""
    info = tracker.get(run_id)
    work = paths.runs_dir / run_id
    work.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(work / "job.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(min(root.level, logging.INFO) if root.level else logging.INFO)
    stop, done = threading.Event(), threading.Event()

    def heartbeat() -> None:
        while not done.wait(heartbeat_seconds):
            with contextlib.suppress(Exception):  # a missed heartbeat must not kill the job
                tracker.set_tags(run_id, {"heartbeat": _utc()})
                if tracker.get(run_id).tags.get("cancel_requested") == "true":
                    stop.set()

    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, lambda *_: stop.set())
    beat = threading.Thread(target=heartbeat, daemon=True)
    status = "FAILED"
    try:
        job = Job.from_run(info)
        cfg = load_config(repo_root / job.config)
        apply_xla_flags(cfg)  # before this process's first JAX computation
        tracker.set_status(run_id, "RUNNING")
        tracker.set_tags(run_id, {"heartbeat": _utc(), "started": _utc()})
        beat.start()
        log.info(
            "job %s: stage %s, arm %s, lr %s, fold %s, commit %s",
            run_id,
            job.stage,
            job.arm,
            job.lr,
            job.fold,
            job.commit,
        )
        if job.stage == "manifest":
            _stage_manifest(cfg, job, tracker, paths, work)
        elif job.stage == "prepare":
            _stage_prepare(cfg, job, tracker, paths)
        elif job.stage == "bench":
            _stage_bench(cfg, job, tracker, paths, bench_steps)
        elif job.stage in ("screen", "cv"):
            _stage_train(cfg, job, tracker, paths, device, stop)
        else:
            _stage_test(cfg, job, tracker, paths, repo_root, device)
        status = "FINISHED"
    except Stopped as e:
        log.info("%s", e)
        status = "KILLED"
    except Exception as e:  # every failure is recorded on the run, with its traceback in the log
        log.error("job %s failed:\n%s", run_id, traceback.format_exc())
        with contextlib.suppress(Exception):
            tracker.set_tags(run_id, {"error": f"{type(e).__name__}: {e}"[:4000]})
        status = "FAILED"
    finally:
        done.set()
        if beat.is_alive():
            beat.join(timeout=5)
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        root.removeHandler(handler)
        handler.close()
        with contextlib.suppress(Exception):
            tracker.log_artifact(run_id, work / "job.log", "logs")
        tracker.set_status(run_id, status)
        parent = tracker.get(run_id).tags.get("mlflow.parentRunId")
        if parent:
            with contextlib.suppress(Exception):
                refresh_parent(tracker, parent)
    return status

"""The job runner for every stage (spec §7.2, §9.3–§9.4: heartbeat, cancel, failure records)."""

import json
import shutil
from types import SimpleNamespace

import pytest
from conftest import CFG, TINY_EDITS

from segstudy import jobs
from segstudy.config import load_config, machine_paths
from segstudy.data import coco
from segstudy.data.cache import Cache, CacheError
from segstudy.data.manifest import load_manifest
from segstudy.queue import refresh_parent

pytestmark = pytest.mark.slow


def _write_cfg(root, experiment, **sections):
    import configparser

    parser = configparser.ConfigParser(inline_comment_prefixes=(";",), interpolation=None)
    parser.optionxform = str  # type: ignore[assignment,method-assign]
    parser.read(CFG, encoding="utf-8")
    edits = {
        **TINY_EDITS,
        "study": {"experiment": experiment},
        # the random test encoder makes every pair alike: features link only exact copies, Flickr ids decide alone
        "data": {"image_size": "64", "pool_size": "48", "feature_min_cosine": "0.9999", "flickr_min_cosine": "0.0"},
        **sections,
    }
    for section, values in edits.items():
        for key, value in values.items():
            parser.set(section, key, value)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    with (root / "configs" / "coco_person.cfg").open("w", encoding="utf-8") as f:
        parser.write(f)


@pytest.fixture
def job_env(tracker, experiment, tiny_coco, tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(coco, "ANNOTATIONS_URL", tiny_coco.annotations_url)
    repo = tmp_path / "repo"
    _write_cfg(repo, experiment)
    paths = machine_paths({"SEGSTUDY_HOME": str(tmp_path / "home")})

    def queue_job(stage, arm="", lr="", fold="", parent_id=None, **tags):
        job_tags = {
            "job.stage": stage,
            "job.arm": arm,
            "job.lr": lr,
            "job.fold": fold,
            "job.commit": "c" * 40,
            "job.config": "configs/coco_person.cfg",
            **tags,
        }
        return tracker.create_run(
            experiment, f"{stage}/{arm or 'x'}", parent_id=parent_id, tags=job_tags, scheduled=True
        )

    def install_manifest():
        (repo / "manifests").mkdir(exist_ok=True)
        shutil.copy(tiny_dataset[2], repo / "manifests" / "coco_person_v1.json")

    def run(rid, **kw):
        return jobs.run_job(rid, tracker=tracker, paths=paths, repo_root=repo, device="cpu", **kw)

    return SimpleNamespace(
        tracker=tracker,
        repo=repo,
        paths=paths,
        queue_job=queue_job,
        run=run,
        install_manifest=install_manifest,
        tiny=tiny_coco,
        sha=tiny_dataset[1],
        cfg=lambda: load_config(repo / "configs" / "coco_person.cfg"),
    )


def test_manifest_job_logs_manifest_and_audit(job_env, tmp_path):
    rid = job_env.queue_job("manifest")
    assert job_env.run(rid) == "FINISHED"
    m, _ = load_manifest(job_env.tracker.download(rid, "manifest.json", tmp_path / "m"))
    assert set(m.test) == set(job_env.tiny.val_ids) and len(m.folds) == 5 and m.params["pool_size"] == 48
    within, across = job_env.tiny.near_duplicates
    if within[0] in m.pool and within[1] in m.pool:
        assert m.group_of(within[0]) == m.group_of(within[1])
    assert across[0] not in m.pool  # the train copy of a test image never stays in the pool
    summary = json.loads(job_env.tracker.download(rid, "audit.json", tmp_path / "a").read_text())
    assert summary["violations"] == [] and set(summary["per_fold"]) == {"0", "1", "2", "3", "4"}
    assert "data:image/jpeg;base64," in job_env.tracker.download(rid, "audit.html", tmp_path / "h").read_text()
    uploaded_with_test = {t for t, _ in job_env.tiny.bursts}  # Flickr ids 3 apart from a test photo
    assert not uploaded_with_test & set(m.pool) and uploaded_with_test & set(m.dropped_test_duplicates)
    assert m.params["flickr_max_id_gap"] == 2_000_000 and summary["flickr_links"]["dropped_pool_test"] >= 1
    b, a, t = job_env.tiny.chain  # b is linked to a, a to the test image t; b and t only through a
    assert m.dropped_test_duplicates.get(a) == t and m.dropped_test_duplicates.get(b) == t
    assert m.counts["dropped_through_chain"] >= 1


def test_prepare_job_builds_cache_bound_to_manifest(job_env):
    job_env.install_manifest()
    rid = job_env.queue_job("prepare")
    assert job_env.run(rid) == "FINISHED"
    cache_dir = job_env.tracker.get(rid).tags["cache_dir"]
    assert Cache.open(cache_dir, job_env.sha).size == 64
    with pytest.raises(CacheError):
        Cache.open(cache_dir, "0" * 64)


def test_failed_job_records_error_and_log(job_env, tmp_path):
    rid = job_env.queue_job("screen", arm="adamw", lr="0.001", fold="0")  # no manifest in the repo
    assert job_env.run(rid) == "FAILED"
    info = job_env.tracker.get(rid)
    assert "coco_person_v1.json" in info.tags["error"]
    assert job_env.tracker.download(rid, "logs/job.log", tmp_path / "log").exists()


def test_cancel_request_ends_killed_with_a_checkpoint(job_env):
    job_env.install_manifest()
    assert job_env.run(job_env.queue_job("prepare")) == "FINISHED"
    rid = job_env.queue_job("screen", arm="adamw", lr="0.001", fold="0", cancel_requested="true")
    assert job_env.run(rid, heartbeat_seconds=0.01) == "KILLED"
    assert (job_env.paths.runs_dir / rid / "checkpoint_last" / "state.msgpack").exists()
    assert job_env.tracker.get(rid).tags.get("heartbeat")


def test_test_job_refuses_an_incomplete_cv(job_env):
    job_env.install_manifest()
    assert job_env.run(job_env.queue_job("prepare")) == "FINISHED"
    cv = job_env.tracker.create_run(job_env.cfg()["study"]["experiment"], "cv/adamw", tags={"fold0_run_id": ""})
    rid = job_env.queue_job("test", arm="adamw", cv_parent_id=cv)
    assert job_env.run(rid) == "FAILED"
    assert "fold" in job_env.tracker.get(rid).tags["error"]


@pytest.mark.network
def test_bench_logs_every_arm(job_env):
    rid = job_env.queue_job("bench")
    assert job_env.run(rid, bench_steps=(1, 2), bench_tree="small") == "FINISHED"
    metrics = job_env.tracker.get(rid).metrics
    assert metrics["bench/celo2/opt_state_mb"] > metrics["bench/adamw/opt_state_mb"] > 0
    assert metrics["bench/adamw/ms_mean"] > 0 and metrics["bench/elo_celo2/ms_mean"] > 0
    assert metrics["bench/elo_celo2/opt_state_mb"] >= metrics["bench/celo2/opt_state_mb"]


def test_refresh_parent_finishes_or_fails_parent(tracker, experiment):
    parent = tracker.create_run(experiment, "cv/adamw")
    a, b = (tracker.create_run(experiment, n, parent_id=parent) for n in ("fold1", "fold2"))
    tracker.set_status(a, "FINISHED")
    refresh_parent(tracker, parent)
    assert tracker.get(parent).status == "RUNNING"  # fold2 still running
    tracker.set_status(b, "FINISHED")
    refresh_parent(tracker, parent)
    assert tracker.get(parent).status == "FINISHED"
    c = tracker.create_run(experiment, "fold3", parent_id=parent)
    tracker.set_status(c, "FAILED")
    refresh_parent(tracker, parent)
    assert tracker.get(parent).status == "FAILED"


def test_a_diverged_screen_job_is_tagged(job_env, monkeypatch):  # review C2
    import numpy as np

    from segstudy.data.loader import TrainLoader

    real = TrainLoader.batch_at

    def poisoned(self, step):
        images, labels, ids = real(self, step)
        return images * np.nan, labels, ids

    monkeypatch.setattr(TrainLoader, "batch_at", poisoned)
    job_env.install_manifest()
    assert job_env.run(job_env.queue_job("prepare")) == "FINISHED"
    rid = job_env.queue_job("screen", arm="adamw", lr="0.001", fold="0")
    assert job_env.run(rid) == "FAILED"
    info = job_env.tracker.get(rid)
    assert info.tags["diverged"] == "true" and "non-finite" in info.tags["error"]


def test_shutdown_checkpoints_and_requeues_a_training_job(job_env, monkeypatch):  # review I2
    import os
    import signal

    from segstudy.data.loader import TrainLoader

    real, sent = TrainLoader.batch_at, []

    def terminating(self, step):
        if step == 1 and not sent:
            sent.append(step)
            os.kill(os.getpid(), signal.SIGTERM)  # what stop_server.bat / Ctrl+C deliver
        return real(self, step)

    monkeypatch.setattr(TrainLoader, "batch_at", terminating)
    job_env.install_manifest()
    assert job_env.run(job_env.queue_job("prepare")) == "FINISHED"
    rid = job_env.queue_job("screen", arm="adamw", lr="0.001", fold="0")
    assert job_env.run(rid) == "SCHEDULED"  # back in the queue, oldest first: it resumes on the next start
    info = job_env.tracker.get(rid)
    assert info.status == "SCHEDULED" and info.tags.get("interrupted")
    assert (job_env.paths.runs_dir / rid / "checkpoint_last" / "state.msgpack").exists()
    monkeypatch.setattr(TrainLoader, "batch_at", real)
    assert job_env.run(rid) == "FINISHED"


def test_shutdown_ends_a_non_training_job_promptly(job_env, monkeypatch):  # review I2
    import os
    import signal
    import time

    def slow_build(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(30)

    monkeypatch.setattr(jobs, "build_coco_manifest", slow_build)
    rid = job_env.queue_job("manifest")
    t0 = time.monotonic()
    assert job_env.run(rid) == "SCHEDULED"
    assert time.monotonic() - t0 < 20 and job_env.tracker.get(rid).status == "SCHEDULED"

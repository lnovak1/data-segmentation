"""One fold run on the tiny COCO cache (spec §7.1, §8; §5.5 rows 5, 6, 8; D11, D22, D23)."""

import csv
import os
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from segstudy import train
from segstudy.config import config_sha256, machine_paths
from segstudy.data.loader import TrainLoader
from segstudy.hashing import ids_sha256
from segstudy.model import init_variables
from segstudy.optim import build_optimizer
from segstudy.queue import Job
from segstudy.tracking import MetricRow
from segstudy.train import (
    Stopped,
    TrainError,
    assert_disjoint,
    evaluate,
    load_checkpoint,
    make_eval_step,
    run_fold,
    save_checkpoint,
)

pytestmark = pytest.mark.slow


class StopAfter:
    """A stop flag that turns on after ``n`` checks (run_fold checks once per optimizer step)."""

    def __init__(self, n: int) -> None:
        self.n, self.calls = n, 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.calls >= self.n


@pytest.fixture
def fold_env(tracker, experiment, tiny_cfg, tiny_dataset, tiny_cache, tmp_path):
    manifest, sha, *_ = tiny_dataset
    paths = machine_paths({"SEGSTUDY_HOME": str(tmp_path / "home")})

    def make_job(arm="adamw", fold=0, lr=1e-3, name=None):
        tags = {
            "job.stage": "screen",
            "job.arm": arm,
            "job.lr": str(lr),
            "job.fold": str(fold),
            "job.commit": "c" * 40,
            "job.config": "configs/coco_person.cfg",
        }
        rid = tracker.create_run(experiment, name or f"{arm}-fold{fold}", tags=tags)
        return Job.from_run(tracker.get(rid))

    def run(job, cfg=None, manifest_sha=None, **kw):
        return run_fold(
            cfg or tiny_cfg,
            job,
            tracker=tracker,
            manifest=manifest,
            manifest_sha=manifest_sha or sha,
            cache=tiny_cache,
            paths=paths,
            device=kw.pop("device", "cpu"),
            **kw,
        )

    return SimpleNamespace(
        make_job=make_job, run=run, paths=paths, manifest=manifest, sha=sha, cfg=tiny_cfg, tracker=tracker
    )


def _best_params(env, job):
    template = {"variables": init_variables(jax.random.key(0), (64, 64)), "opt_state": None}
    return load_checkpoint(env.paths.runs_dir / job.run_id / "checkpoint_best", template)


def test_fold_run_logs_tags_params_metrics_artifacts(fold_env, tmp_path):
    job = fold_env.make_job()
    result = fold_env.run(job)
    info = fold_env.tracker.get(job.run_id)
    train_ids, val_ids = fold_env.manifest.fold_ids(0)
    t = info.tags
    assert t["stage"] == "screen" and t["dataset"] == "coco_person" and t["arm"] == "adamw" and t["fold"] == "0"
    assert t["seed"] == "0" and t["lr"] == "0.001" and t["git_commit"] == "c" * 40
    assert t["manifest_sha256"] == fold_env.sha and t["manifest_version"] == "1"
    assert t["train_ids_sha256"] == ids_sha256(train_ids) and t["val_ids_sha256"] == ids_sha256(val_ids)
    assert t["config_sha256"] == config_sha256(fold_env.cfg, "adamw")
    assert int(t["best_step"]) == result.best_step in (2, 4, 6) and float(t["best_val_dice"]) == result.best_val_dice
    assert info.params["train.max_steps"] == "6"
    assert [r.step for r in fold_env.tracker.metric_history(job.run_id, "val/dice_micro")] == [2, 4, 6]
    assert [r.step for r in fold_env.tracker.metric_history(job.run_id, "train/loss")] == [1, 2, 3, 4, 5, 6]
    for key in ("train/lr", "train/grad_norm", "train/update_norm", "train/step_ms", "val/loss", "val/iou_mean"):
        assert fold_env.tracker.metric_history(job.run_id, key), key
    out = tmp_path / "dl"
    assert (fold_env.tracker.download(job.run_id, "checkpoint_best", out) / "state.msgpack").exists()
    for name in ("config.json", "env.json"):
        assert fold_env.tracker.download(job.run_id, name, out).exists()
    with fold_env.tracker.download(job.run_id, "val_per_image.csv", out).open() as f:
        rows = list(csv.DictReader(f))
    assert [r["image_id"] for r in rows] == val_ids and {"tp", "fp", "fn", "tn", "dice", "loss"} <= set(rows[0])


def test_evaluation_leaves_params_and_batch_stats_identical(tiny_cfg, tiny_cache, tiny_manifest):  # leak path 5
    variables = init_variables(jax.random.key(1), (64, 64))
    before = [np.asarray(x).copy() for x in jax.tree.leaves(variables)]
    _, val = tiny_manifest.fold_ids(0)
    result = evaluate(make_eval_step(tiny_cfg), variables, tiny_cache, "pool", val, 4, keep_probs=True)
    assert all(np.array_equal(a, np.asarray(b)) for a, b in zip(before, jax.tree.leaves(variables), strict=True))
    assert result.ids == val and result.counts.shape == (len(val), 4) and result.probs_u8.shape == (len(val), 64, 64)


def test_assert_disjoint_names_shared_ids():
    with pytest.raises(TrainError, match="x2"):
        assert_disjoint(["x1", "x2"], ["x2", "x3"])
    assert_disjoint(["a"], ["b"])


def test_resume_equals_uninterrupted_and_logs_each_step_once(fold_env):
    a = fold_env.make_job(name="uninterrupted")
    ra = fold_env.run(a)
    b = fold_env.make_job(name="interrupted")
    with pytest.raises(Stopped):
        fold_env.run(b, stop=StopAfter(3))  # stops after step 3, between validations at 2 and 4
    assert load_checkpoint(fold_env.paths.runs_dir / b.run_id / "checkpoint_last", _template(fold_env))["step"] == 3
    rb = fold_env.run(b)
    assert (ra.best_step, ra.best_val_dice) == (rb.best_step, rb.best_val_dice)
    for x, y in zip(
        jax.tree.leaves(_best_params(fold_env, a)["variables"]),
        jax.tree.leaves(_best_params(fold_env, b)["variables"]),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    hist_a = fold_env.tracker.metric_history(a.run_id, "train/loss")
    hist_b = fold_env.tracker.metric_history(b.run_id, "train/loss")
    assert [r.step for r in hist_b] == [1, 2, 3, 4, 5, 6] and [r.value for r in hist_b] == [r.value for r in hist_a]
    assert [r.step for r in fold_env.tracker.metric_history(b.run_id, "val/loss")] == [2, 4, 6]


def _template(env):
    v = init_variables(jax.random.key(0), (64, 64))
    tx, _ = build_optimizer("adamw", lr=1e-3, total_steps=6, warmup_frac=0.05, weight_decay=0.1)
    return {"variables": v, "opt_state": tx.init(v["params"])}


def test_resume_refuses_changed_config_or_manifest(fold_env, tmp_cfg):
    from conftest import TINY_EDITS

    from segstudy.config import load_config

    job = fold_env.make_job()
    with pytest.raises(Stopped):
        fold_env.run(job, stop=StopAfter(3))
    changed = load_config(tmp_cfg({**TINY_EDITS, "loss": {"bce_weight": "0.5", "dice_weight": "1.0"}}))
    with pytest.raises(TrainError, match="config_sha256"):
        fold_env.run(job, cfg=changed)
    with pytest.raises(TrainError, match="manifest_sha256"):
        fold_env.run(job, manifest_sha="e" * 64)


def test_non_finite_loss_fails_and_keeps_checkpoint_last(fold_env, monkeypatch):
    real = TrainLoader.batch_at

    def poisoned(self, step):
        images, labels, ids = real(self, step)
        return (images * np.nan if step == 3 else images), labels, ids

    monkeypatch.setattr(TrainLoader, "batch_at", poisoned)
    job = fold_env.make_job()
    with pytest.raises(TrainError, match=r"non-finite loss .* step 4"):
        fold_env.run(job)
    assert load_checkpoint(fold_env.paths.runs_dir / job.run_id / "checkpoint_last", _template(fold_env))["step"] == 2


def test_crash_during_checkpoint_write_keeps_previous(tmp_path, monkeypatch):  # Review Focus 5
    template = _template(None)
    rows = [MetricRow("train/loss", 0.5, 2)]
    save_checkpoint(tmp_path, template["variables"], template["opt_state"], 2, rows, meta={"best_step": 2})
    real = os.replace

    def failing(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", failing)
    with pytest.raises(OSError):
        save_checkpoint(tmp_path, template["variables"], template["opt_state"], 4, [])
    monkeypatch.setattr(os, "replace", real)
    back = load_checkpoint(tmp_path, template)
    assert back["step"] == 2 and back["pending"] == rows and back["meta"] == {"best_step": 2}


def test_gpu_required_unless_cpu(fold_env, monkeypatch):
    monkeypatch.setattr(train, "_gpu_available", lambda: False)
    with pytest.raises(TrainError, match="GPU"):
        fold_env.run(fold_env.make_job(), device="gpu")


@pytest.mark.network
def test_celo2_fold_run(fold_env):
    job = fold_env.make_job(arm="celo2")
    result = fold_env.run(job)
    assert result.steps == 6 and np.isfinite(result.best_val_dice)
    assert fold_env.tracker.get(job.run_id).tags["config_sha256"] == config_sha256(fold_env.cfg, "celo2")


@pytest.mark.gpu
def test_gpu_resume_equals_uninterrupted(fold_env):  # review I5: resume equality on the PC's GPU
    from conftest import skip_or_fail

    if not train._gpu_available():
        skip_or_fail("no GPU", "SEGSTUDY_REQUIRE_GPU")
    a = fold_env.make_job(name="gpu-uninterrupted")
    ra = fold_env.run(a, device="gpu")
    b = fold_env.make_job(name="gpu-interrupted")
    with pytest.raises(Stopped):
        fold_env.run(b, device="gpu", stop=StopAfter(3))
    rb = fold_env.run(b, device="gpu")
    assert (ra.best_step, ra.best_val_dice) == (rb.best_step, rb.best_val_dice)
    for x, y in zip(
        jax.tree.leaves(_best_params(fold_env, a)["variables"]),
        jax.tree.leaves(_best_params(fold_env, b)["variables"]),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_crash_after_checkpoint_before_metrics_sent_logs_each_step_once(fold_env, monkeypatch):  # review I6
    """D32's case: checkpoint_last is written, then sending its rows fails part-way. The resume must send exactly
    the rows MLflow lacks — every step of every metric once."""
    job = fold_env.make_job(name="crash-after-checkpoint")
    real = type(fold_env.tracker).log_rows
    calls = []

    def flaky(self, run_id, rows):
        calls.append(len(rows))
        if len(calls) == 2:  # the flush after the second validation: send half of it, then the network dies
            real(self, run_id, rows[: len(rows) // 2])
            raise ConnectionError("network down")
        return real(self, run_id, rows)

    monkeypatch.setattr(type(fold_env.tracker), "log_rows", flaky)
    with pytest.raises(ConnectionError):
        fold_env.run(job)
    monkeypatch.setattr(type(fold_env.tracker), "log_rows", real)
    fold_env.run(job)
    for key in ("train/loss", "train/lr", "train/grad_norm", "train/update_norm", "train/step_ms"):
        assert [r.step for r in fold_env.tracker.metric_history(job.run_id, key)] == [1, 2, 3, 4, 5, 6], key
    for key in ("val/loss", "val/dice_micro", "val/recall_mean"):
        assert [r.step for r in fold_env.tracker.metric_history(job.run_id, key)] == [2, 4, 6], key

"""Test-set evaluation of a finished CV (spec §7.5, §8; D12)."""

import csv

import numpy as np
import pytest
from conftest import TINY_EDITS

from segstudy.config import load_config, machine_paths
from segstudy.hashing import ids_sha256
from segstudy.queue import Job
from segstudy.stages import StageError, cv_fold_runs, evaluate_test
from segstudy.train import run_fold

pytestmark = pytest.mark.slow
JOB = {"job.commit": "c" * 40, "job.config": "configs/coco_person.cfg"}


@pytest.fixture
def finished_cv(tracker, tmp_cfg, tiny_dataset, tiny_cache, tmp_path):
    manifest, sha, *_ = tiny_dataset
    cfg = load_config(
        tmp_cfg(
            {
                **TINY_EDITS,
                "train": {**TINY_EDITS["train"], "max_steps": "2", "eval_every": "2"},
                "study": {"experiment": f"exp-test-stage-{tmp_path.name}"},
            }
        )
    )
    experiment = cfg["study"]["experiment"]
    paths = machine_paths({"SEGSTUDY_HOME": str(tmp_path / "home")})

    def fold_run(fold, parent_id=None, stage="cv"):
        tags = {**JOB, "job.stage": stage, "job.arm": "adamw", "job.lr": "0.001", "job.fold": str(fold)}
        rid = tracker.create_run(experiment, f"fold{fold}", parent_id=parent_id, tags=tags)
        run_fold(
            cfg,
            Job.from_run(tracker.get(rid)),
            tracker=tracker,
            manifest=manifest,
            manifest_sha=sha,
            cache=tiny_cache,
            paths=paths,
            device="cpu",
        )
        tracker.set_status(rid, "FINISHED")
        return rid

    fold0 = fold_run(0, stage="screen")
    cv = tracker.create_run(experiment, "cv/adamw", tags={"fold0_run_id": fold0, "lr_selected": "0.001"})
    folds = {0: fold0, **{k: fold_run(k, cv) for k in range(1, 5)}}
    test = tracker.create_run(
        experiment,
        "test/adamw",
        tags={**JOB, "job.stage": "test", "job.arm": "adamw", "job.lr": "", "job.fold": "", "cv_parent_id": cv},
    )
    return {
        "cfg": cfg,
        "manifest": manifest,
        "sha": sha,
        "paths": paths,
        "cv": cv,
        "folds": folds,
        "job": Job.from_run(tracker.get(test)),
        "cache": tiny_cache,
    }


def test_cv_fold_runs_includes_the_reused_screen_run(tracker, finished_cv):
    assert cv_fold_runs(tracker, finished_cv["cv"]) == finished_cv["folds"]


def test_evaluate_test_logs_each_fold_and_the_ensemble(tracker, finished_cv, tmp_path):
    e = finished_cv
    summary = evaluate_test(
        e["cfg"],
        e["job"],
        tracker=tracker,
        manifest=e["manifest"],
        manifest_sha=e["sha"],
        cache=e["cache"],
        paths=e["paths"],
        device="cpu",
    )
    children = {c.name: c for c in tracker.children(e["job"].run_id)}
    assert set(children) == {"fold0", "fold1", "fold2", "fold3", "fold4", "ensemble"} and set(summary) == set(children)
    test_ids = list(e["manifest"].test)
    for name, c in children.items():
        assert c.status == "FINISHED" and c.tags["test_ids_sha256"] == ids_sha256(test_ids), name
        assert c.tags["stage"] == "test" and c.tags["reevaluation"] == "false"
        assert "test/dice_micro" in c.metrics and not any(k.startswith(("train/", "val/")) for k in c.metrics)
    for k in range(5):
        assert children[f"fold{k}"].tags["source_run_id"] == e["folds"][k]
    maps = {
        name: np.load(tracker.download(c.run_id, "test_probs.npz", tmp_path / name)) for name, c in children.items()
    }
    for image_id in test_ids[:5]:
        mean = np.round(np.mean([maps[f"fold{k}"][image_id] for k in range(5)], axis=0)).astype(np.uint8)
        np.testing.assert_array_equal(maps["ensemble"][image_id], mean)
    with tracker.download(children["ensemble"].run_id, "test_per_image.csv", tmp_path / "csv").open() as f:
        assert [r["image_id"] for r in csv.DictReader(f)] == test_ids


def test_evaluate_test_refuses_an_incomplete_cv(tracker, finished_cv):
    e = finished_cv
    tracker.set_status(e["folds"][3], "FAILED")
    with pytest.raises(StageError, match=r"\[3\]"):
        evaluate_test(
            e["cfg"],
            e["job"],
            tracker=tracker,
            manifest=e["manifest"],
            manifest_sha=e["sha"],
            cache=e["cache"],
            paths=e["paths"],
            device="cpu",
        )


def test_evaluate_test_streams_one_pass_at_the_configured_precision(tracker, finished_cv, monkeypatch):
    """Review C1/I4: the test set is read once (all fold models per batch, so no fold's maps are held in memory)
    and every model call runs under the config's matmul precision."""
    import jax

    from segstudy import stages
    from segstudy.data.loader import iter_eval

    passes, precisions = [], []

    def counting_iter_eval(*args, **kwargs):
        passes.append(1)
        yield from iter_eval(*args, **kwargs)

    real_make = stages.make_eval_step

    def recording_make(cfg):
        step = real_make(cfg)

        def wrapped(*args):
            precisions.append(jax.config.jax_default_matmul_precision)
            return step(*args)

        return wrapped

    monkeypatch.setattr(stages, "iter_eval", counting_iter_eval, raising=False)
    monkeypatch.setattr(stages, "make_eval_step", recording_make)
    e = finished_cv
    evaluate_test(
        e["cfg"],
        e["job"],
        tracker=tracker,
        manifest=e["manifest"],
        manifest_sha=e["sha"],
        cache=e["cache"],
        paths=e["paths"],
        device="cpu",
    )
    assert len(passes) == 1
    assert precisions and set(precisions) == {e["cfg"]["train"]["matmul_precision"]}


def test_evaluate_test_refuses_gpu_without_a_gpu(tracker, finished_cv, monkeypatch):
    from segstudy import train

    monkeypatch.setattr(train, "_gpu_available", lambda: False)
    e = finished_cv
    with pytest.raises(StageError, match="GPU"):
        evaluate_test(
            e["cfg"],
            e["job"],
            tracker=tracker,
            manifest=e["manifest"],
            manifest_sha=e["sha"],
            cache=e["cache"],
            paths=e["paths"],
            device="gpu",
        )


def test_evaluate_test_refuses_fold_runs_from_another_manifest(tracker, finished_cv):  # review I8
    e = finished_cv
    tracker.set_tags(e["folds"][2], {"manifest_sha256": "f" * 64})
    with pytest.raises(StageError, match="manifest_sha256"):
        evaluate_test(
            e["cfg"],
            e["job"],
            tracker=tracker,
            manifest=e["manifest"],
            manifest_sha=e["sha"],
            cache=e["cache"],
            paths=e["paths"],
            device="cpu",
        )

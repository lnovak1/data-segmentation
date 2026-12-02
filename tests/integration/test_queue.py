"""Queueing jobs from the Mac (spec §9.3; D10, D19)."""

import pytest

from segstudy import cli
from segstudy.queue import JobError, cancel, resume, status, submit
from segstudy.stages import TestLockError

GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]


def _submit(tracker, repo_env, experiment, stage, **kw):
    return submit(tracker, experiment=experiment, stage=stage, repo=repo_env.clone, **kw)


def _finish_screen(tracker, experiment, dice_by_arm):
    """Mark every queued screen job FINISHED with the given best validation Dice per LR."""
    for arm, dice in dice_by_arm.items():
        for run in tracker.search(experiment, f"tags.`job.stage` = 'screen' and tags.`job.arm` = '{arm}'"):
            lr = float(run.tags["job.lr"])
            tracker.set_tags(run.run_id, {"best_val_dice": repr(dice[GRID.index(lr)] if lr in GRID else 0.0)})
            tracker.set_status(run.run_id, "FINISHED")


def test_submit_refuses_dirty_or_unpushed(tracker, repo_env, experiment):
    (repo_env.clone / "scratch.py").write_text("x = 1\n")
    with pytest.raises(JobError, match="uncommitted"):
        _submit(tracker, repo_env, experiment, "screen")
    repo_env.git("add", "scratch.py")
    repo_env.git("commit", "-q", "-m", "scratch")
    with pytest.raises(JobError, match="not pushed"):
        _submit(tracker, repo_env, experiment, "screen")


def test_screen_submit_creates_parents_and_five_jobs_per_arm(tracker, repo_env, experiment):
    ids = _submit(tracker, repo_env, experiment, "screen")
    runs = [tracker.get(i) for i in ids]
    assert len(ids) == 25 and {r.status for r in runs} == {"SCHEDULED"}
    assert {r.tags["job.fold"] for r in runs} == {"0"} and {r.tags["job.commit"] for r in runs} == {
        repo_env.tagged_commit
    }
    assert sorted(float(r.tags["job.lr"]) for r in runs if r.tags["job.arm"] == "celo2") == GRID
    parents = {tracker.get(r.tags["mlflow.parentRunId"]).name for r in runs}
    assert parents == {
        "screen/celo2",
        "screen/adamw",
        "screen/elo_celo2",
        "screen/quant_elo_celo2",
        "screen/quant_amp_elo_celo2",
    }


def test_the_added_arm_can_be_queued_alone(tracker, repo_env, experiment):
    """How ELO-Celo2 joins a study whose other arms are finished: ``submit screen --arm elo_celo2``."""
    ids = _submit(tracker, repo_env, experiment, "screen", arm="elo_celo2")
    runs = [tracker.get(i) for i in ids]
    assert sorted(float(r.tags["job.lr"]) for r in runs) == GRID and {r.tags["job.arm"] for r in runs} == {"elo_celo2"}


def test_submit_twice_queues_nothing_new(tracker, repo_env, experiment):  # Review Focus 4
    assert len(_submit(tracker, repo_env, experiment, "screen")) == 25
    assert _submit(tracker, repo_env, experiment, "screen") == []
    assert len(_submit(tracker, repo_env, experiment, "manifest")) == 1
    assert _submit(tracker, repo_env, experiment, "manifest") == []


def test_cv_refuses_while_extension_owed_then_queues_four_folds(tracker, repo_env, experiment):
    _submit(tracker, repo_env, experiment, "screen", arm="adamw")
    _finish_screen(tracker, experiment, {"adamw": [0.9, 0.5, 0.4, 0.3, 0.2]})  # best at the lower edge
    with pytest.raises(JobError, match="extension"):
        _submit(tracker, repo_env, experiment, "cv", arm="adamw")
    ext = _submit(tracker, repo_env, experiment, "screen", extend="adamw")
    assert len(ext) == 1 and float(tracker.get(ext[0]).tags["job.lr"]) == pytest.approx(3e-6)
    assert _submit(tracker, repo_env, experiment, "screen", extend="adamw") == []  # already queued
    tracker.set_tags(ext[0], {"best_val_dice": "0.1"})
    tracker.set_status(ext[0], "FINISHED")  # the extension loses: 1e-5 is now interior
    folds = _submit(tracker, repo_env, experiment, "cv", arm="adamw")
    runs = [tracker.get(i) for i in folds]
    assert sorted(int(r.tags["job.fold"]) for r in runs) == [1, 2, 3, 4]
    assert {float(r.tags["job.lr"]) for r in runs} == {1e-5}
    parent = tracker.get(runs[0].tags["mlflow.parentRunId"])
    assert parent.name == "cv/adamw" and float(parent.tags["lr_selected"]) == 1e-5
    fold0 = tracker.get(parent.tags["fold0_run_id"])
    assert float(fold0.tags["job.lr"]) == 1e-5 and fold0.tags["job.fold"] == "0"


def test_cv_refuses_while_screen_runs(tracker, repo_env, experiment):
    _submit(tracker, repo_env, experiment, "screen", arm="adamw")
    with pytest.raises(JobError, match="screen"):
        _submit(tracker, repo_env, experiment, "cv", arm="adamw")


def test_test_submit_prechecks_lock(tracker, repo_env, experiment):
    with pytest.raises(JobError, match="fold"):
        _submit(tracker, repo_env, experiment, "test", arm="adamw")
    _submit(tracker, repo_env, experiment, "screen", arm="adamw")
    _finish_screen(tracker, experiment, {"adamw": [0.1, 0.5, 0.4, 0.3, 0.2]})
    _submit(tracker, repo_env, experiment, "cv", arm="adamw")
    with pytest.raises(TestLockError, match="fold"):
        _submit(tracker, repo_env, experiment, "test", arm="adamw")


def test_cancel_and_resume(tracker, experiment):
    rid = tracker.create_run(experiment, "job", tags={"job.stage": "manifest"}, scheduled=True)
    cancel(tracker, rid)
    assert tracker.get(rid).status == "KILLED"
    resume(tracker, rid)
    assert tracker.get(rid).status == "SCHEDULED"
    tracker.set_status(rid, "RUNNING")
    cancel(tracker, rid)
    assert tracker.get(rid).tags["cancel_requested"] == "true" and tracker.get(rid).status == "RUNNING"
    tracker.set_status(rid, "FINISHED")
    with pytest.raises(JobError, match="FINISHED"):
        resume(tracker, rid)
    with pytest.raises(JobError, match="FINISHED"):
        cancel(tracker, rid)


def test_resume_moves_the_old_error_out_of_the_way(tracker, experiment):
    """A job that failed and was queued again must not show its old error beside RUNNING or FINISHED; the
    message is kept under another tag, so the record of the failed attempt is not lost."""
    rid = tracker.create_run(experiment, "job", tags={"job.stage": "manifest"}, scheduled=True)
    tracker.set_tags(rid, {"error": "stage screen needs an arm"})
    tracker.set_status(rid, "FAILED")
    resume(tracker, rid)
    tags = tracker.get(rid).tags
    assert tags["error"] == "" and tags["error_before_resume"] == "stage screen needs an arm"
    assert [r["error"] for r in status(tracker, experiment) if r["run_id"] == rid] == [""]


def test_resume_of_a_job_without_an_error_adds_no_error_tags(tracker, experiment):
    rid = tracker.create_run(experiment, "job", tags={"job.stage": "manifest"}, scheduled=True)
    cancel(tracker, rid)
    resume(tracker, rid)
    assert not {"error", "error_before_resume"} & set(tracker.get(rid).tags)


def test_status_lists_jobs_newest_first(tracker, repo_env, experiment):
    _submit(tracker, repo_env, experiment, "manifest")
    rows = status(tracker, experiment)
    assert rows[0]["stage"] == "manifest" and rows[0]["status"] == "SCHEDULED"
    assert {"run_id", "name", "arm", "lr", "fold", "heartbeat", "error", "backup_error"} <= set(rows[0])


def test_cli_submit_requires_tracking_uri(monkeypatch, capsys):
    monkeypatch.delenv("SEGSTUDY_TRACKING_URI", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["submit", "screen"])
    assert exit_info.value.code == 2 and "SEGSTUDY_TRACKING_URI" in capsys.readouterr().err


def test_cv_refuses_a_killed_or_failed_screen_job(tracker, repo_env, experiment):  # review C2
    ids = _submit(tracker, repo_env, experiment, "screen", arm="adamw")
    _finish_screen(tracker, experiment, {"adamw": [0.1, 0.5, 0.4, 0.3, 0.2]})
    tracker.set_status(ids[2], "KILLED")
    with pytest.raises(JobError, match="did not finish"):
        _submit(tracker, repo_env, experiment, "cv", arm="adamw")
    tracker.set_status(ids[2], "FAILED")  # failed for a reason other than divergence
    with pytest.raises(JobError, match=tracker.get(ids[2]).name):
        _submit(tracker, repo_env, experiment, "cv", arm="adamw")


def test_cv_treats_a_diverged_lr_as_tried_and_worst(tracker, repo_env, experiment):  # review C2
    ids = _submit(tracker, repo_env, experiment, "screen", arm="adamw")
    _finish_screen(tracker, experiment, {"adamw": [0.1, 0.2, 0.3, 0.5, 0.9]})
    top = next(i for i in ids if float(tracker.get(i).tags["job.lr"]) == 1e-3)
    tracker.set_tags(top, {"diverged": "true"})
    tracker.set_status(top, "FAILED")  # 1e-3 diverged: 3e-4 wins and is interior
    folds = _submit(tracker, repo_env, experiment, "cv", arm="adamw")
    assert {float(tracker.get(i).tags["job.lr"]) for i in folds} == {3e-4}


def _finished_cv(tracker, experiment):
    fold0 = tracker.create_run(experiment, "lr0.001", tags={"fold": "0"})
    tracker.set_status(fold0, "FINISHED")
    cv = tracker.create_run(experiment, "cv/adamw", tags={"role": "parent", "fold0_run_id": fold0})
    for k in range(1, 5):
        rid = tracker.create_run(experiment, f"fold{k}", parent_id=cv, tags={"fold": str(k)})
        tracker.set_status(rid, "FINISHED")
    return cv


def test_a_failed_test_job_with_logged_results_counts_for_the_lock(tracker, repo_env, experiment):  # review I7
    cv = _finished_cv(tracker, experiment)
    earlier = tracker.create_run(experiment, "test/adamw", tags={"job.stage": "test", "cv_parent_id": cv})
    child = tracker.create_run(experiment, "fold0", parent_id=earlier)
    tracker.set_status(child, "FINISHED")  # fold 0 was already scored on test ...
    tracker.set_status(earlier, "FAILED")  # ... before the job died
    with pytest.raises(TestLockError, match="reason"):
        _submit(tracker, repo_env, experiment, "test", arm="adamw")
    ids = _submit(tracker, repo_env, experiment, "test", arm="adamw", reason="the first evaluation crashed")
    assert len(ids) == 1 and tracker.get(ids[0]).tags["job.reason"] == "the first evaluation crashed"


def test_cv_refuses_screen_runs_from_different_manifests(tracker, repo_env, experiment):  # review I8
    ids = _submit(tracker, repo_env, experiment, "screen", arm="adamw")
    _finish_screen(tracker, experiment, {"adamw": [0.1, 0.5, 0.4, 0.3, 0.2]})
    for k, rid in enumerate(ids):
        tracker.set_tags(rid, {"manifest_sha256": "v2" if k == 3 else "v1", "config_sha256": "c"})
    with pytest.raises(JobError, match="manifest_sha256"):
        _submit(tracker, repo_env, experiment, "cv", arm="adamw")

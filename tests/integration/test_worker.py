"""The worker on the training PC (spec §9.4; D19, D21)."""

import sqlite3
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from segstudy.config import machine_paths
from segstudy.tracking import Tracker
from segstudy.worker import Worker

HOST = "test-pc"


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def worker_env(repo_env, tmp_path):
    home = tmp_path / "home"
    paths = machine_paths({"SEGSTUDY_HOME": str(home), "SEGSTUDY_BACKUP_DIR": str(tmp_path / "backup")})
    paths.mlflow_dir.mkdir(parents=True)
    tracker = Tracker(
        f"sqlite:///{paths.mlflow_dir / 'mlflow.db'}", allow_local=True, artifact_root=paths.mlflow_dir / "artifacts"
    )
    _git(tmp_path, "clone", "-q", str(repo_env.remote), str(paths.repo_dir))
    calls = []

    def runner(worktree, run_id):
        calls.append((worktree, run_id))
        tracker.set_status(run_id, "RUNNING")
        tracker.set_status(run_id, "FINISHED")
        return 0

    worker = Worker(
        tracker, paths, experiment="coco-person", host=HOST, poll_seconds=0.05, runner=runner, sync_env=False
    )

    def queue(
        stage="screen", commit=None, arm="adamw", lr="0.001", fold="0", config="configs/coco_person.cfg", parent_id=None
    ):
        tags = {
            "job.stage": stage,
            "job.arm": arm,
            "job.lr": lr,
            "job.fold": fold,
            "job.commit": commit or repo_env.tagged_commit,
            "job.config": config,
        }
        return tracker.create_run(
            "coco-person", f"{stage}-{len(calls)}", parent_id=parent_id, tags=tags, scheduled=True
        )

    def orphan_commit(with_config: bool) -> str:
        repo_env.git("checkout", "-q", "--orphan", f"orphan-{with_config}")
        repo_env.git("rm", "-rq", "--cached", ".")
        if not with_config:
            (repo_env.clone / "configs" / "coco_person.cfg").unlink()
        (repo_env.clone / "other.txt").write_text("x")
        repo_env.git("add", "-A")
        repo_env.git("commit", "-q", "-m", "orphan")
        repo_env.git("push", "-q", "origin", f"orphan-{with_config}")
        commit = repo_env.git("rev-parse", "HEAD")
        repo_env.git("checkout", "-q", "-f", "main")
        return commit

    return SimpleNamespace(
        tracker=tracker,
        paths=paths,
        worker=worker,
        calls=calls,
        queue=queue,
        orphan_commit=orphan_commit,
        repo_env=repo_env,
    )


def test_runs_queued_job_at_its_commit(worker_env):
    rid = worker_env.queue()
    job = worker_env.worker.next_job()
    assert job is not None and job.run_id == rid
    assert worker_env.worker.execute(job) == "FINISHED"
    worktree, ran = worker_env.calls[0]
    assert ran == rid and _git(worktree, "rev-parse", "HEAD") == worker_env.repo_env.tagged_commit
    assert worker_env.tracker.get(rid).tags["worker.host"] == HOST
    assert worker_env.worker.next_job() is None


def test_unknown_stage_is_failed_with_reason(worker_env):
    rid = worker_env.queue(stage="train")
    assert worker_env.worker.next_job() is None
    info = worker_env.tracker.get(rid)
    assert info.status == "FAILED" and "stage" in info.tags["error"]


@pytest.mark.parametrize(
    "bad, reason", [("unpushed_commit", "origin"), ("before_protocol", "protocol-v1"), ("missing_config", "config")]
)
def test_invalid_jobs_fail_with_reason(worker_env, bad, reason):
    if bad == "unpushed_commit":
        rid = worker_env.queue(commit="1" * 40)
    elif bad == "before_protocol":
        rid = worker_env.queue(commit=worker_env.orphan_commit(with_config=True))
    else:
        rid = worker_env.queue(stage="manifest", arm="", lr="", fold="", commit=worker_env.orphan_commit(False))
    assert worker_env.worker.execute(worker_env.worker.next_job()) == "FAILED"
    info = worker_env.tracker.get(rid)
    assert reason in info.tags["error"] and worker_env.calls == []


def test_nonzero_exit_marks_failed(worker_env):
    worker_env.worker.runner = lambda worktree, run_id: 3
    rid = worker_env.queue()
    assert worker_env.worker.execute(worker_env.worker.next_job()) == "FAILED"
    assert "exit 3" in worker_env.tracker.get(rid).tags["error"]


def test_recover_returns_own_running_jobs_only(worker_env):
    mine, theirs = worker_env.queue(), worker_env.queue()
    for rid, host in ((mine, HOST), (theirs, "other-pc")):
        worker_env.tracker.set_tags(rid, {"worker.host": host})
        worker_env.tracker.set_status(rid, "RUNNING")
    assert [j.run_id for j in worker_env.worker.recover()] == [mine]


def test_cancelled_job_is_not_run(worker_env):
    rid = worker_env.queue()
    worker_env.tracker.set_status(rid, "KILLED")
    assert worker_env.worker.next_job() is None


def test_backup_copies_database_and_artifacts(worker_env, tmp_path):
    rid = worker_env.queue()
    (tmp_path / "a.txt").write_text("artifact")
    worker_env.tracker.log_artifact(rid, tmp_path / "a.txt")
    worker_env.worker.backup()
    backup = worker_env.paths.backup_dir
    with sqlite3.connect(backup / "mlflow.db") as con:
        assert con.execute("select count(*) from runs").fetchone()[0] >= 1
    assert [p.read_text() for p in (backup / "artifacts").rglob("a.txt")] == ["artifact"]


def test_backup_failure_does_not_fail_job(worker_env):
    worker_env.paths.backup_dir.parent.mkdir(parents=True, exist_ok=True)
    worker_env.paths.backup_dir.write_text("not a folder")
    rid = worker_env.queue()
    assert worker_env.worker.execute(worker_env.worker.next_job()) == "FINISHED"
    assert worker_env.tracker.get(rid).tags["backup_error"]


def test_parent_is_refreshed_after_its_last_child(worker_env):
    parent = worker_env.tracker.create_run("coco-person", "cv/adamw", tags={"role": "parent"})
    rid = worker_env.queue(parent_id=parent)
    worker_env.worker.execute(worker_env.worker.next_job())
    assert worker_env.tracker.get(rid).status == "FINISHED" and worker_env.tracker.get(parent).status == "FINISHED"


def test_serve_forever_drains_the_queue_and_stops(worker_env):
    ids = [worker_env.queue(fold=str(k)) for k in range(2)]
    stop = threading.Event()
    thread = threading.Thread(target=worker_env.worker.serve_forever, args=(stop,), daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not all(worker_env.tracker.get(i).status == "FINISHED" for i in ids):
        time.sleep(0.05)
    stop.set()
    thread.join(timeout=10)
    assert not thread.is_alive() and [r for _, r in worker_env.calls] == ids


def test_a_second_worker_refuses_to_start(worker_env):  # review I1
    import fcntl

    from segstudy.worker import WorkerError

    lock = worker_env.paths.home / "run" / "worker.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the first worker
        stop = threading.Event()
        stop.set()
        with pytest.raises(WorkerError, match="already running"):
            worker_env.worker.serve_forever(stop)

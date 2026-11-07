from pathlib import Path

from segstudy.config import machine_paths


def test_machine_paths_defaults():
    p = machine_paths({})
    assert p.home == Path("~/segstudy").expanduser() and p.tracking_uri is None
    assert p.backup_dir == Path("/mnt/d/segstudy-backup")
    assert p.cache_dir == p.home / "data" / "coco" / "cache"
    assert p.images_dir == p.home / "data" / "coco" / "images"
    assert p.annotations_dir == p.home / "data" / "coco" / "annotations"
    assert p.weights_dir == p.home / "weights" and p.mlflow_dir == p.home / "mlflow"
    assert p.repo_dir == p.home / "repo" and p.worktrees_dir == p.home / "worktrees" and p.logs_dir == p.home / "logs"


def test_machine_paths_overrides():
    q = machine_paths({"SEGSTUDY_HOME": "/x", "SEGSTUDY_TRACKING_URI": "http://pc:5000", "SEGSTUDY_BACKUP_DIR": "/b"})
    assert q.home == Path("/x") and q.tracking_uri == "http://pc:5000" and q.runs_dir == Path("/x/runs")
    assert q.backup_dir == Path("/b")


def test_empty_tracking_uri_is_none():
    assert machine_paths({"SEGSTUDY_TRACKING_URI": ""}).tracking_uri is None

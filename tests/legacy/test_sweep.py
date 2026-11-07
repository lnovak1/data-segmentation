import json
import shutil
import subprocess

from segstudy.legacy import sweep as sweep_module
from segstudy.legacy import train
from segstudy.config import expand_runs, load_config
from conftest import tiny_edits
from segstudy.legacy.sweep import sweep


def _fake_processes(monkeypatch, cfg_path, fail_arm=None):
    """Replace ``subprocess.run``: record each command; ``fail_arm`` exits 1 after writing FAILED.json."""
    cfg, calls = load_config(cfg_path), []

    def fake(cmd, **kwargs):
        calls.append(cmd)
        arm = cmd[cmd.index("--arm") + 1]
        if arm == fail_arm:
            spec = next(s for s in expand_runs(cfg) if s.arm == arm)
            d = train.run_dir_for(cfg, spec)
            d.mkdir(parents=True, exist_ok=True)
            (d / "FAILED.json").write_text(json.dumps({"error": "TrainError: non-finite loss"}))
            return subprocess.CompletedProcess(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(sweep_module.subprocess, "run", fake)
    return calls


def test_each_run_is_its_own_process(monkeypatch, cfg_path, tiny_data_dir):
    calls = _fake_processes(monkeypatch, cfg_path)
    statuses = sweep(cfg_path, tiny_data_dir, "cpu")
    assert [st for _, st in statuses] == ["done", "done"] and len(calls) == 2
    assert [c[c.index("--arm") + 1] for c in calls] == ["celo2", "adamw"]
    assert all(c[1].endswith("train.py") and c[c.index("--device") + 1] == "cpu" for c in calls)
    assert float(calls[0][calls[0].index("--lr") + 1]) == 1e-4 and calls[0][calls[0].index("--seed") + 1] == "0"


def test_existing_done_is_skipped(monkeypatch, cfg_path, tiny_data_dir):
    calls = _fake_processes(monkeypatch, cfg_path)
    cfg = load_config(cfg_path)
    done = train.run_dir_for(cfg, next(s for s in expand_runs(cfg) if s.arm == "adamw"))
    done.mkdir(parents=True)
    shutil.copyfile(cfg_path, done / "config.cfg")
    (done / "DONE.json").write_text("{}")
    assert [st for _, st in sweep(cfg_path, tiny_data_dir, "cpu")] == ["done", "skipped"] and len(calls) == 1


def test_done_with_different_settings_is_a_conflict(monkeypatch, cfg_path, tiny_data_dir, tmp_path, tmp_cfg):
    calls = _fake_processes(monkeypatch, cfg_path)
    cfg = load_config(cfg_path)
    done = train.run_dir_for(cfg, next(s for s in expand_runs(cfg) if s.arm == "adamw"))
    done.mkdir(parents=True)
    old = tmp_path / "old" / "config.cfg"
    old.parent.mkdir()
    shutil.copyfile(tmp_cfg(tiny_edits(train={"epochs": "40"})), old)
    shutil.copyfile(old, done / "config.cfg")
    (done / "DONE.json").write_text("{}")
    tmp_cfg(tiny_edits())  # back to the 2-epoch config the sweep runs with
    statuses = [st for _, st in sweep(cfg_path, tiny_data_dir, "cpu")]
    assert statuses == ["done", "conflict: train.epochs"] and len(calls) == 1


def test_failure_is_reported_and_sweep_continues(monkeypatch, cfg_path, tiny_data_dir):
    _fake_processes(monkeypatch, cfg_path, fail_arm="celo2")
    assert [st for _, st in sweep(cfg_path, tiny_data_dir, "cpu")] == ["failed: TrainError: non-finite loss", "done"]

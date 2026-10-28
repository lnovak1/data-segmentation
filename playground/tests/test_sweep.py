from pathlib import Path

import train
from config import expand_runs, load_config
from sweep import sweep


def test_runs_every_spec_and_skips_done(monkeypatch, cfg_path, tiny_data_dir):
    calls = []
    monkeypatch.setattr(train, "run", lambda cfg, spec, **kw: calls.append(spec) or Path("x"))
    statuses = sweep(cfg_path, tiny_data_dir, "cpu")
    assert [s.arm for s in calls] == ["celo2", "adamw"] and all(st == "done" for _, st in statuses)


def test_existing_done_is_skipped(monkeypatch, cfg_path, tiny_data_dir):
    calls = []
    monkeypatch.setattr(train, "run", lambda cfg, spec, **kw: calls.append(spec) or Path("x"))
    cfg = load_config(cfg_path)
    done = train.run_dir_for(cfg, next(s for s in expand_runs(cfg) if s.arm == "adamw"))
    done.mkdir(parents=True)
    (done / "DONE.json").write_text("{}")
    assert [st for _, st in sweep(cfg_path, tiny_data_dir, "cpu")] == ["done", "skipped"]
    assert [s.arm for s in calls] == ["celo2"]


def test_failure_is_reported_and_sweep_continues(monkeypatch, cfg_path, tiny_data_dir):
    def boom(cfg, spec, **kw):
        if spec.arm == "celo2":
            raise train.TrainError("non-finite loss")
        return Path("x")

    monkeypatch.setattr(train, "run", boom)
    assert [st for _, st in sweep(cfg_path, tiny_data_dir, "cpu")] == ["failed: non-finite loss", "done"]

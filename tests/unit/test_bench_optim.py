import csv
import json
import subprocess

from segstudy import bench as bench_optim
from segstudy.bench import bench


def test_bench_returns_positive_timing_and_state_size(cfg):
    r = bench(cfg, "adamw", 1e-4, n_warmup=1, n_steps=2)
    assert r["ms_mean"] > 0 and r["arm"] == "adamw" and r["opt_state_mb"] > 0
    assert set(r) == {"arm", "lr", "ms_mean", "ms_std", "peak_mem_mb", "opt_state_mb", "device"}


def test_main_runs_each_arm_in_its_own_process(monkeypatch, cfg_path, tmp_path):
    calls = []

    def fake(cmd, **kwargs):
        calls.append(cmd)
        arm = cmd[cmd.index("--arm") + 1]
        out = {
            "arm": arm,
            "lr": 1e-4,
            "ms_mean": 1.0,
            "ms_std": 0.1,
            "peak_mem_mb": None,
            "opt_state_mb": 2.0,
            "device": "cpu",
        }
        return subprocess.CompletedProcess(cmd, 0, stdout="log line\n" + json.dumps(out) + "\n")

    monkeypatch.setattr(bench_optim.subprocess, "run", fake)
    bench_optim.main(["--config", str(cfg_path), "--n-warmup", "1", "--n-steps", "2"])
    assert [c[c.index("--arm") + 1] for c in calls] == ["celo2", "adamw"]
    with (tmp_path / "results" / "optim_bench.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["arm"] for r in rows] == ["celo2", "adamw"] and rows[0]["opt_state_mb"] == "2.0"

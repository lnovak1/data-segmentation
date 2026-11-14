"""Optimizer update timing and memory (spec §7.6)."""

import pytest
from conftest import ELO_THETA_FILE, ELO_THETA_SHA256, THETA_SHA256

from segstudy.bench import bench, small_tree

SMALL = small_tree()  # Celo2's per-element MLP needs gigabytes on the full model tree; the checks here do not


def test_bench_adamw_returns_positive_timing_and_state_size():
    r = bench("adamw", 1e-4, theta_file=None, theta_sha256=None, n_warmup=1, n_steps=2, params=SMALL)
    assert r["ms_mean"] > 0 and r["arm"] == "adamw" and r["opt_state_mb"] > 0 and r["n_steps"] == 2
    assert set(r) == {"arm", "lr", "ms_mean", "ms_std", "peak_mem_mb", "opt_state_mb", "device", "n_steps"}


@pytest.mark.network
def test_bench_celo2_state_is_larger(theta_file):
    kw = {"n_warmup": 1, "n_steps": 2, "params": SMALL}
    celo2 = bench("celo2", 1e-4, theta_file=theta_file, theta_sha256=THETA_SHA256, **kw)
    adamw = bench("adamw", 1e-4, theta_file=None, theta_sha256=None, **kw)
    assert celo2["opt_state_mb"] > adamw["opt_state_mb"]


@pytest.mark.network
def test_bench_elo_celo2_runs_with_its_recipe():
    r = bench(
        "elo_celo2", 1e-4, theta_file=ELO_THETA_FILE, theta_sha256=ELO_THETA_SHA256, n_warmup=1, n_steps=2, params=SMALL
    )
    assert r["arm"] == "elo_celo2" and r["ms_mean"] > 0 and r["opt_state_mb"] > 0

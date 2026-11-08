"""The checks that can only run on the training PC exist, and fail instead of skipping when required (review I5)."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _pytest(*args, **env):
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={**os.environ, **env},
    )


def test_gpu_marker_collects_the_gpu_checks():
    out = _pytest("--collect-only", "-m", "gpu", "tests")
    assert "test_gpu_allocates_one_block_of_more_than_4_gib" in out.stdout
    assert "test_gpu_resume_equals_uninterrupted" in out.stdout


def test_required_parity_fails_without_the_reference(tmp_path):
    out = _pytest("tests/parity", SEGSTUDY_REQUIRE_PARITY="1", SEGSTUDY_SMP_REFERENCE=str(tmp_path / "missing"))
    assert out.returncode == 1 and "failed" in out.stdout


def test_required_gpu_fails_without_a_gpu():
    import jax

    if any(d.platform == "gpu" for d in jax.devices()):  # on the PC this check is meaningless
        return
    out = _pytest("-m", "gpu", "tests/unit/test_env.py", SEGSTUDY_REQUIRE_GPU="1", JAX_PLATFORMS="cpu")
    assert out.returncode == 1 and "failed" in out.stdout

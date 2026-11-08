"""The training-server scripts (spec §9.2): the WSL side can be checked here; the Windows side is linted in CI."""

import shutil
import subprocess
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parents[2] / "server"


@pytest.mark.parametrize("script", ["bootstrap.sh", "start.sh", "stop.sh"])
def test_shell_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(SERVER / "wsl" / script)], capture_output=True).returncode == 0


def test_start_dry_run_prints_the_mlflow_and_worker_commands(tmp_path):
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "SEGSTUDY_HOME": str(tmp_path / "home"),
        "SEGSTUDY_DRY_RUN": "1",
        "SEGSTUDY_ALLOWED_HOSTS": "mlflow.example",
    }
    out = subprocess.run(["bash", str(SERVER / "wsl" / "start.sh")], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    mlflow, worker = out.stdout.strip().splitlines()
    home = tmp_path / "home"
    assert f"--backend-store-uri sqlite:///{home}/mlflow/mlflow.db" in mlflow
    assert f"--artifacts-destination {home}/mlflow/artifacts" in mlflow and "--serve-artifacts" in mlflow
    assert "--host 0.0.0.0 --port 5000" in mlflow and "100.*" in mlflow and "mlflow.example" in mlflow
    assert worker.endswith("segstudy worker") and f"--project {home}/repo" in worker


@pytest.mark.parametrize("script", ["install_server.ps1", "start_server.ps1", "start_server.bat", "stop_server.bat"])
def test_windows_scripts_exist(script):
    assert (SERVER / "windows" / script).read_text().strip()


@pytest.mark.skipif(shutil.which("flock") is None, reason="flock(1) is Linux-only (runs in CI and on the PC)")
def test_start_refuses_a_second_server(tmp_path):  # review I1
    home = tmp_path / "home"
    (home / "run").mkdir(parents=True)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SEGSTUDY_HOME": str(home), "SEGSTUDY_DRY_RUN": "1"}
    holder = subprocess.Popen(["flock", str(home / "run" / "server.lock"), "sleep", "10"])
    try:
        import time

        time.sleep(0.5)
        out = subprocess.run(["bash", str(SERVER / "wsl" / "start.sh")], env=env, capture_output=True, text=True)
        assert out.returncode == 1 and "already running" in out.stderr
    finally:
        holder.kill()

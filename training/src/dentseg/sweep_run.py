"""Running sweep jobs: build each job's configuration, resume safely, finish final runs.

* :func:`job_config` — the merged configuration of one job: ``configs/base.yaml`` +
  ``configs/optim/<arm>.yaml`` + the job's lr, seed and epochs, weight decay 0.1, and the
  output folders. For ``celo2_qibm`` the gate's Fourier coefficients are pointed at the
  hardware results of its source arm.
* :func:`run_job` — skip a job whose folder has ``DONE.json``; delete an unfinished folder
  (a crash mid-run) and train it again from scratch.
* :func:`finish_final_run` — the single test-set evaluation of a final run, then the
  flatness diagnostic; both skipped if already present, so a resumed sweep never evaluates
  the test set twice.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from dentseg.config import load_config
from dentseg.evaluate import evaluate_run
from dentseg.flatness import flatness_for_run
from dentseg.sweep_select import HW_ARM, WD, Job, run_dir_for
from dentseg.train import resolve_device, train

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def job_config(job: Job, runs_dir: Path, results_dir: Path, data_root: Path, qibm_source: str | None = None,
               extra: list[str] | tuple = ()) -> dict:
    """The full configuration of ``job``."""
    overrides = [f"optim.lr={job.lr!r}", f"optim.weight_decay={WD}", f"train.seed={job.seed}",
                 f"train.epochs={job.epochs}", f"data.root={data_root}", f"output.runs_dir={runs_dir}",
                 f"output.results_dir={results_dir}", *extra]
    if job.arm == HW_ARM:
        if qibm_source is None:
            raise ValueError("celo2_qibm needs its source arm")
        overrides.append(f"optim.gate.coefficients={Path(results_dir) / 'quantum_hw' / qibm_source / 'fourier_hw.json'}")
    return load_config(CONFIGS / "base.yaml", CONFIGS / "optim" / f"{job.arm}.yaml", overrides)


def run_job(job: Job, runs_dir: Path, results_dir: Path, data_root: Path, qibm_source: str | None = None,
            extra: list[str] | tuple = ()) -> Path:
    """Train ``job`` unless already done; restart it from scratch if a previous attempt was cut short."""
    run_dir = run_dir_for(runs_dir, job)
    if (run_dir / "DONE.json").exists():
        return run_dir
    if run_dir.exists():
        shutil.rmtree(run_dir)
    train(job_config(job, runs_dir, results_dir, data_root, qibm_source, extra), run_dir, job.stage)
    return run_dir


def finish_final_run(run_dir: Path, data_root: Path) -> None:
    """Evaluate on test once (``allow_test=True``) and compute the flatness diagnostic once."""
    if not (run_dir / "test_summary.json").exists():
        evaluate_run(run_dir, "test", allow_test=True)
    if not (run_dir / "flatness.json").exists():
        flatness_for_run(run_dir, data_root, resolve_device("auto"))

"""Run every arm × learning rate × seed that ``config.cfg`` lists, in order (spec §6).

Each run is its own ``python train.py ...`` process, so per-run figures that JAX keeps per process — the
peak device memory above all — never leak from one arm into the next, and every run starts with fresh
XLA state. A finished run (``DONE.json``) is ``"skipped"`` if the keys that define it
(:func:`config.run_diff`) are unchanged, and reported as ``"conflict: <keys>"`` if they differ — it is
never silently reused under other settings. A run that exits with an error is reported with the error
its ``FAILED.json`` recorded, and the sweep moves on; Ctrl-C stops the sweep.

The first run uses the shipped config's single values; the later scenario (each arm's LR sweep, then the
best LR × 3 seeds) is only an edit of the ``lr`` and ``seeds`` lines.

Usage, from playground/:  python sweep.py --config config.cfg [--data-dir PATH] [--device gpu|cpu]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from segstudy.config import RunSpec, expand_runs, load_config
from segstudy.legacy.train import config_mismatch, run_dir_for

TRAIN = Path(__file__).resolve().with_name("train.py")


def sweep(config_path: Path, data_dir: Path | None, device: str) -> list[tuple[RunSpec, str]]:
    """Each run's status: ``"done"``, ``"skipped"``, ``"conflict: <keys>"`` or ``"failed: <error>"``."""
    config_path = Path(config_path)
    cfg = load_config(config_path)
    statuses = []
    for spec in expand_runs(cfg):
        run_dir = run_dir_for(cfg, spec)
        if (run_dir / "DONE.json").exists():
            changed = config_mismatch(run_dir, cfg, spec.arm)
            statuses.append((spec, f"conflict: {', '.join(changed)}" if changed else "skipped"))
            continue
        cmd = [sys.executable, str(TRAIN), "--config", str(config_path), "--arm", spec.arm, "--lr", repr(spec.lr),
               "--seed", str(spec.seed), "--device", device]
        if data_dir is not None:
            cmd += ["--data-dir", str(data_dir)]
        proc = subprocess.run(cmd)  # output goes straight to the console
        if proc.returncode == 0:
            statuses.append((spec, "done"))
        else:
            failed = run_dir / "FAILED.json"
            error = json.loads(failed.read_text())["error"] if failed.exists() else f"exit code {proc.returncode}"
            statuses.append((spec, f"failed: {error}"))
    return statuses


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config.cfg"))
    parser.add_argument("--data-dir", type=Path, help="default: data.dir from the config")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args(argv)
    for spec, status in sweep(args.config, args.data_dir, args.device):
        print(f"{spec.arm:6s} {spec.name:22s} {status}")


if __name__ == "__main__":
    main()

"""Run every arm × learning rate × seed that ``config.cfg`` lists, in order (spec §6).

A run whose folder already has ``DONE.json`` is skipped; an unfinished one resumes (see ``train.run``). A
run that stops with a :class:`train.TrainError` (a non-finite loss, a changed config) is reported and the
sweep moves on; any other error stops the sweep. The first run uses the shipped config's single values;
the later scenario (each arm's LR sweep, then the best LR × 3 seeds) is only an edit of the ``lr`` and
``seeds`` lines.

Usage, from playground/:  python sweep.py --config config.cfg [--data-dir PATH] [--device gpu|cpu]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import train
from config import RunSpec, apply_xla_flags, expand_runs, load_config


def sweep(config_path: Path, data_dir: Path | None, device: str) -> list[tuple[RunSpec, str]]:
    """Each run's status: ``"done"``, ``"skipped"`` (already finished) or ``"failed: <message>"``."""
    cfg = load_config(config_path)
    statuses = []
    for spec in expand_runs(cfg):
        if (train.run_dir_for(cfg, spec) / "DONE.json").exists():
            statuses.append((spec, "skipped"))
            continue
        try:
            train.run(cfg, spec, config_path=Path(config_path), data_dir=data_dir or cfg["data"]["dir"], device=device)
            statuses.append((spec, "done"))
        except train.TrainError as e:
            statuses.append((spec, f"failed: {e}"))
    return statuses


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config.cfg"))
    parser.add_argument("--data-dir", type=Path, help="default: data.dir from the config")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args(argv)
    apply_xla_flags(load_config(args.config))  # before the first JAX computation
    for spec, status in sweep(args.config, args.data_dir, args.device):
        print(f"{spec.arm:6s} {spec.name:22s} {status}")


if __name__ == "__main__":
    main()

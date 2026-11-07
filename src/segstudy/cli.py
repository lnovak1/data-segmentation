"""``segstudy``: the study's one command line (spec §9.3).

Subcommands are added as the study grows; each one is a thin wrapper around a library function, so every
behaviour is tested without the CLI. Machine paths come from the environment (:func:`config.machine_paths`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from segstudy import weights
from segstudy.config import load_config, machine_paths


def _fetch_weights(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    paths = machine_paths()
    m = cfg["model"]
    encoder = weights.fetch_encoder(
        m["encoder_repo"], m["encoder_revision"], m["encoder_sha256"], paths.weights_dir / "encoder"
    )
    theta = weights.fetch_theta(cfg["optim.celo2"]["theta_sha256"], paths.weights_dir / "celo2")
    print(f"encoder: {encoder}")
    print(f"celo2 theta: {theta}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="segstudy", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fw = sub.add_parser("fetch-weights", help="download the pinned encoder and Celo2 weights and check their hashes")
    fw.add_argument("--config", type=Path, default=Path("configs/coco_person.cfg"))
    fw.set_defaults(func=_fetch_weights)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)

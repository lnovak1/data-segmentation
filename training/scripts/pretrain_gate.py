"""Pre-train one study gate on the train-split proxy (run from the repository root).

    python training/scripts/pretrain_gate.py --arm celo2_q2 --data data/cariesxrays [--episodes 4 --steps 1000]

Reads the ``gate`` block of ``training/configs/optim/<arm>.yaml`` (with ``weights`` set to
null, i.e. a fresh gate), writes ``gates/<arm>/`` and resumes after the last finished
episode if interrupted. See :mod:`dentseg.gates.pretrain` for the method.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from dentseg.gates.pretrain import pretrain_gate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=["celo2_q2", "celo2_q3", "celo2_mlp"])
    parser.add_argument("--data", type=Path, default=Path("data/cariesxrays"))
    parser.add_argument("--configs", type=Path, default=Path("training/configs/optim"))
    parser.add_argument("--out", type=Path, default=Path("gates"))
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)
    gate_cfg = yaml.safe_load((args.configs / f"{args.arm}.yaml").read_text())["gate"]
    out = pretrain_gate({**gate_cfg, "weights": None}, args.data, args.out / args.arm, episodes=args.episodes,
                        steps=args.steps, device=args.device, num_workers=args.num_workers)
    print(f"{out}: {(out / 'phi.sha256').read_text().strip()}")


if __name__ == "__main__":
    main()

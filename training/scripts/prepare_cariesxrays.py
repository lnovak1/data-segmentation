"""Command-line entry point for preparing CariesXrays (run from the repository root).

Subcommands are added as the data pipeline grows; each is a thin wrapper over
``dentseg.data``:

* ``extract --src base2 --out data/cariesxrays [--force] [--workers N]``
* ``split --data data/cariesxrays [--seed 20261011]`` (needs ``groups.json``)
* ``cache --data data/cariesxrays [--long-side 1536]``
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dentseg.data.cache import build_cache
from dentseg.data.extract import extract_dataset
from dentseg.data.splits import DEFAULT_SEED, write_splits


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract", help="extract images, boxes and box-masks from the archives")
    p.add_argument("--src", type=Path, default=Path("base2"))
    p.add_argument("--out", type=Path, default=Path("data/cariesxrays"))
    p.add_argument("--force", action="store_true", help="rewrite existing PNGs")
    p.add_argument("--workers", type=int, default=os.cpu_count())

    p = sub.add_parser("split", help="group-disjoint stratified train/val/test splits")
    p.add_argument("--data", type=Path, default=Path("data/cariesxrays"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p = sub.add_parser("cache", help="resized copy of images, masks and boxes")
    p.add_argument("--data", type=Path, default=Path("data/cariesxrays"))
    p.add_argument("--long-side", type=int, default=1536)

    args = parser.parse_args(argv)
    if args.command == "extract":
        report = extract_dataset(args.src, args.out, force=args.force, workers=args.workers)
        print(json.dumps(report, indent=1))
    elif args.command == "split":
        splits = write_splits(args.data, seed=args.seed)
        print(json.dumps({name: len(ids) for name, ids in splits.items()}))
    elif args.command == "cache":
        path = build_cache(args.data, long_side=args.long_side)
        print(f"{path}: {len(list((path / 'images').glob('*.png')))} images")


if __name__ == "__main__":
    main()

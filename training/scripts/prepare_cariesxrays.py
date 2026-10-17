"""Command-line entry point for preparing CariesXrays (run from the repository root).

Subcommands are added as the data pipeline grows; each is a thin wrapper over
``dentseg.data``:

* ``extract --src base2 --out data/cariesxrays [--force] [--workers N]``
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dentseg.data.extract import extract_dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract", help="extract images, boxes and box-masks from the archives")
    p.add_argument("--src", type=Path, default=Path("base2"))
    p.add_argument("--out", type=Path, default=Path("data/cariesxrays"))
    p.add_argument("--force", action="store_true", help="rewrite existing PNGs")
    p.add_argument("--workers", type=int, default=os.cpu_count())

    args = parser.parse_args(argv)
    if args.command == "extract":
        report = extract_dataset(args.src, args.out, force=args.force, workers=args.workers)
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

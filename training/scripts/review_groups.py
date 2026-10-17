"""Same-patient grouping workflow (run from the repository root).

1. ``candidates --data data/cariesxrays [--k 10] [--max-phash 12]``
   proposes and ranks likely same-patient pairs (``grouping/candidates.csv``).
2. ``sheet --data data/cariesxrays [--min-inliers 15] [--max-phash 12] [--max-pairs 3000]``
   writes the review page ``grouping/review/index.html``; a person reviews and exports
   ``group_decisions.json``.
3. ``finalize --data data/cariesxrays --decisions data/cariesxrays/group_decisions.json``
   writes ``groups.json`` and the grouping report.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from dentseg.data.grouping import build_candidates, finalize_groups
from dentseg.data.review_sheet import write_review_sheet


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("candidates", help="propose and rank same-patient pairs")
    p.add_argument("--data", type=Path, default=Path("data/cariesxrays"))
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--max-phash", type=int, default=12)

    p = sub.add_parser("sheet", help="write the HTML review page")
    p.add_argument("--data", type=Path, default=Path("data/cariesxrays"))
    p.add_argument("--min-inliers", type=int, default=15)
    p.add_argument("--max-phash", type=int, default=12)
    p.add_argument("--max-pairs", type=int, default=3000)

    p = sub.add_parser("finalize", help="build groups.json from the exported decisions")
    p.add_argument("--data", type=Path, default=Path("data/cariesxrays"))
    p.add_argument("--decisions", type=Path, default=Path("data/cariesxrays/group_decisions.json"))

    args = parser.parse_args(argv)
    if args.command == "candidates":
        path = build_candidates(args.data, k=args.k, max_phash=args.max_phash)
        rows = list(csv.DictReader(path.open()))
        strong = sum(int(r["inliers"]) >= 15 for r in rows)
        print(f"{path}: {len(rows)} candidate pairs, {strong} with inliers >= 15")
    elif args.command == "sheet":
        index = write_review_sheet(args.data, args.min_inliers, args.max_phash, args.max_pairs)
        n = len(list((index.parent / "pairs").glob("*.jpg")))
        print(f"{index.resolve()} ({n} pair images)")
    elif args.command == "finalize":
        report = finalize_groups(args.data, args.decisions)
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

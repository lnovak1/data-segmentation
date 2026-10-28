"""Stage A without the manual review: set aside every image similar to another, split the rest (spec §3).

The 6,000 CariesXrays images come from 5,380 patients and carry no patient ids, so repeat visits must not
reach two splits. dentseg's ``review_groups.py candidates`` ranks every candidate pair by geometric
verification (ORB keypoints matched with a RANSAC homography inside the dentition region:
``grouping/candidates.csv``, column ``inliers``), and ``review_groups.py sheet`` puts the most likely
repeats on the review page.

**"Similar" means a pair on that review page** (the user's definition): dentseg's sheet rule — ``inliers``
≥ 15 or perceptual-hash distance ≤ 12, in the ranked order of ``candidates.csv``, the first 3,000 pairs.
Every image in one of those pairs is **set aside**: listed, with its pairs and connected groups, in
``set_aside.json`` for a later revision, and left out of every split. The remaining images are each their
own patient group (``groups.json``) and are split by dentseg's ``make_splits`` — whole groups, stratified
by lesion count — at the CariesXrays paper's ratios: 20% test and 10% validation.

Run with dentseg's venv (it provides ``make_splits``), from playground/:
    ../training/.venv/Scripts/python tools/set_aside_similar.py --data ../data/cariesxrays
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

TEST_FRACTION, VAL_FRACTION = 0.2, 0.1
# dentseg's review_sheet.write_review_sheet defaults: the pairs its review page shows
SHEET_MIN_INLIERS, SHEET_MAX_PHASH, SHEET_MAX_PAIRS = 15, 12, 3000


def read_candidates(data_dir: Path) -> list[dict]:
    """``grouping/candidates.csv`` rows, in dentseg's ranked order."""
    with (Path(data_dir) / "grouping" / "candidates.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def review_page_pairs(rows: list[dict], min_inliers: int = SHEET_MIN_INLIERS, max_phash: int = SHEET_MAX_PHASH,
                      max_pairs: int = SHEET_MAX_PAIRS) -> list[dict]:
    """The pairs dentseg's review page shows: its selection rule, in candidates order, capped."""
    return [r for r in rows if int(r["inliers"]) >= min_inliers or int(r["phash_distance"]) <= max_phash][:max_pairs]


def similar_groups(pairs: list[dict]) -> list[list[str]]:
    """Connected components of ``pairs`` (sorted ids, largest group first)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in pairs:
        parent[find(r["a"])] = find(r["b"])
    members: dict[str, list[str]] = {}
    for image_id in parent:
        members.setdefault(find(image_id), []).append(image_id)
    return sorted((sorted(m) for m in members.values()), key=lambda m: (-len(m), m[0]))


def split_sizes(n_images: int) -> tuple[int, int]:
    """``(n_test, n_val)`` at the paper's ratios."""
    return round(TEST_FRACTION * n_images), round(VAL_FRACTION * n_images)


def write_set_aside(data_dir: Path, pairs: list[dict], rule: dict) -> dict:
    """Write ``set_aside.json`` and ``groups.json`` (the remaining images only); return the counts."""
    data_dir = Path(data_dir)
    all_ids = sorted(json.loads((data_dir / "boxes.json").read_text()))
    groups = similar_groups(pairs)
    aside = sorted(i for g in groups for i in g)
    (data_dir / "set_aside.json").write_text(json.dumps({
        "rule": rule, "images": aside, "groups": groups,
        "pairs": [{"a": r["a"], "b": r["b"], "inliers": int(r["inliers"]), "cosine": float(r["cosine"]),
                   "phash_distance": int(r["phash_distance"])} for r in pairs]}, indent=1) + "\n")
    remaining = sorted(set(all_ids) - set(aside))
    (data_dir / "groups.json").write_text(json.dumps({i: i for i in remaining}, indent=1, sort_keys=True) + "\n")
    return {"images": len(all_ids), "set_aside": len(aside), "remaining": len(remaining)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("../data/cariesxrays"))
    args = parser.parse_args()
    from dentseg.data.splits import DEFAULT_SEED, assert_group_disjoint, lesion_stratum, make_splits

    rule = {"name": "dentseg review page", "min_inliers": SHEET_MIN_INLIERS, "max_phash": SHEET_MAX_PHASH,
            "max_pairs": SHEET_MAX_PAIRS, "source": "grouping/candidates.csv in ranked order",
            "note": "every image in a pair on the review page; kept out of all splits for a later revision"}
    summary = write_set_aside(args.data, review_page_pairs(read_candidates(args.data)), rule)
    groups = json.loads((args.data / "groups.json").read_text())
    n_boxes = {i: len(b) for i, b in json.loads((args.data / "boxes.json").read_text()).items()}
    n_test, n_val = split_sizes(len(groups))
    splits = make_splits(groups, n_boxes, n_test=n_test, n_val=n_val, seed=DEFAULT_SEED)
    assert_group_disjoint(splits, groups)
    (args.data / "splits.json").write_text(json.dumps(splits, indent=1) + "\n")
    report_path = args.data / "prep_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["set_aside"] = {**summary, "rule": rule}
    report["splits"] = {name: {"images": len(ids), "by_stratum": dict(Counter(lesion_stratum(n_boxes[i]) for i in ids))}
                        for name, ids in splits.items()}
    report["splits_seed"] = DEFAULT_SEED
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({**summary, **{k: len(v) for k, v in splits.items()}}))


if __name__ == "__main__":
    main()

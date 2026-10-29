"""Paired comparison of two finished runs, behind the results in docs/findings/.

For each split, reads both runs' ``<split>_per_image.csv`` (scored with each run's best checkpoint),
pairs the images by id, and prints micro Dice (pooled pixels) and mean Dice (mean over images) for
each run, their difference A - B, and a paired bootstrap over images: the 95% percentile interval of
the difference and the share of resamples in which A is ahead. The bootstrap measures how much the
difference moves with the choice of evaluation images only; it says nothing about seed-to-seed noise,
which needs more seeds.

Usage, from playground/:
    .venv/Scripts/python.exe -I analysis/compare_runs.py runs/celo2/lr0.0001_seed0 runs/adamw/lr0.0001_seed0
"""
import csv
import sys
from pathlib import Path

import numpy as np

N_RESAMPLES, SEED = 10_000, 0


def per_image(run_dir: Path, split: str) -> dict[str, dict[str, float]]:
    with (run_dir / f"{split}_per_image.csv").open(newline="") as f:
        return {r["image_id"]: {k: float(v) for k, v in r.items() if k != "image_id"} for r in csv.DictReader(f)}


def micro_dice(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    """Pooled Dice along the last axis."""
    return 2 * tp.sum(-1) / (2 * tp.sum(-1) + fp.sum(-1) + fn.sum(-1))


STATS = {
    "micro dice": (lambda c, ix: micro_dice(c["tp"][ix], c["fp"][ix], c["fn"][ix])),
    "mean dice": (lambda c, ix: c["dice"][ix].mean(-1)),
}


def paired_bootstrap(a_dir: Path, b_dir: Path) -> list[dict]:
    """One row per split and metric: ``split, metric, a, b, diff, lo, hi, a_ahead, n_images``."""
    rng = np.random.default_rng(SEED)
    out = []
    for split in ("val", "test"):
        a, b = per_image(a_dir, split), per_image(b_dir, split)
        if a.keys() != b.keys():
            raise SystemExit(f"{split}: the two runs scored different images")
        ids = sorted(a)
        col = {run: {k: np.array([rows[i][k] for i in ids]) for k in ("tp", "fp", "fn", "dice")}
               for run, rows in (("a", a), ("b", b))}
        idx = rng.integers(0, len(ids), (N_RESAMPLES, len(ids)))
        full = np.arange(len(ids))
        for name, stat in STATS.items():
            va, vb = stat(col["a"], full), stat(col["b"], full)
            diff = stat(col["a"], idx) - stat(col["b"], idx)
            lo, hi = np.percentile(diff, [2.5, 97.5])
            out.append({"split": split, "metric": name, "a": va, "b": vb, "diff": va - vb, "lo": lo, "hi": hi,
                        "a_ahead": (diff > 0).mean(), "n_images": len(ids)})
    return out


def main(a_dir: Path, b_dir: Path) -> None:
    print(f"A = {a_dir}\nB = {b_dir}\npaired bootstrap: {N_RESAMPLES} resamples of images, seed {SEED}\n")
    print(f"{'split':5} {'metric':10} {'A':>7} {'B':>7} {'A - B':>8} {'95% interval':>19} {'A ahead':>8}")
    rows = paired_bootstrap(a_dir, b_dir)
    for split in ("val", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        for r in split_rows:
            print(f"{split:5} {r['metric']:10} {r['a']:7.4f} {r['b']:7.4f} {r['diff']:+8.4f} "
                  f"[{r['lo']:+.4f}, {r['hi']:+.4f}] {r['a_ahead']:8.1%}")
        print(f"{'':5} n_images {split_rows[0]['n_images']}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))

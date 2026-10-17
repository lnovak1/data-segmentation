"""Tables and statistics for the article, recomputed from the saved run files only.

Nothing here needs a GPU or a model: every number comes from ``results/*.csv``, the run
folders and the hardware folders, so the article can be rebuilt (and audited) at any time.

Statistics, and why:

* **Mean ± sample std over seeds** for each arm (seeds are the unit of replication: the
  optimiser's randomness).
* **Paired tests across seeds** (seed k of arm A vs seed k of arm B share data order and
  initialisation): the Wilcoxon signed-rank test (exact) as the primary, distribution-free
  test, with the paired t-test alongside. With 5 pairs the smallest possible two-sided
  Wilcoxon p is 0.0625 (3 pairs: 0.25) — so with this budget the test cannot reach 0.05,
  which the article states instead of hiding.
* **Bootstrap 95 % CI over test images** of the micro-Dice difference between two arms,
  resampling images (each image's counts summed over the arm's seeds): this captures the
  variability due to *which* images are in the test set.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import yaml
from scipy import stats

from dentseg.metrics import PixelCounts

PAIRS = (("celo2_q2", "celo2"), ("celo2_q2", "celo2_mlp"), ("celo2_qibm", "celo2_q2"), ("celo2", "adamw"),
         ("celo2_q3", "celo2"))
METRICS = ("box_dice_micro", "expert_dice_micro", "ap_iou30_box", "ap_iou50_box")
MIN_P_NOTE = {5: "with 5 pairs the smallest possible two-sided Wilcoxon p is 0.0625",
              3: "with 3 pairs the smallest possible two-sided Wilcoxon p is 0.25"}


def _float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def read_csv(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def final_rows(test_rows: list[dict]) -> list[dict]:
    """Final-stage rows only, one per run folder (the last one wins if a run was re-evaluated)."""
    by_run: dict[str, dict] = {}
    for r in test_rows:
        if r.get("stage") == "final":
            by_run[r["run_dir"]] = r
    return list(by_run.values())


def final_table(test_rows: list[dict]) -> list[dict]:
    """Per arm: number of seeds and mean/std of each test metric (blank values are ignored)."""
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in test_rows:
        by_arm[r["optimizer"]].append(r)
    out = []
    for arm, rows in by_arm.items():
        row = {"arm": arm, "n_seeds": len(rows)}
        for m in METRICS:
            vals = np.array([v for v in (_float(r.get(m)) for r in rows) if not math.isnan(v)])
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else math.nan
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else math.nan
        out.append(row)
    return out


def paired_tests(test_rows: list[dict], metric: str, pairs=PAIRS) -> list[dict]:
    """Wilcoxon (exact) and paired t-test of ``metric`` for each pair of arms, paired by seed."""
    by = defaultdict(dict)
    for r in test_rows:
        v = _float(r.get(metric))
        if not math.isnan(v):
            by[r["optimizer"]][int(r["seed"])] = v
    out = []
    for a, b in pairs:
        if a not in by or b not in by:
            out.append({"a": a, "b": b, "metric": metric, "n_pairs": 0, "mean_diff": math.nan,
                        "wilcoxon_p": math.nan, "ttest_p": math.nan, "note": "skipped: missing arm"})
            continue
        seeds = sorted(set(by[a]) & set(by[b]))
        x, y = np.array([by[a][s] for s in seeds]), np.array([by[b][s] for s in seeds])
        try:
            w = float(stats.wilcoxon(x, y, method="exact").pvalue)
        except ValueError:  # e.g. all differences zero
            w = math.nan
        t = float(stats.ttest_rel(x, y).pvalue) if len(seeds) > 1 else math.nan
        out.append({"a": a, "b": b, "metric": metric, "n_pairs": len(seeds), "mean_diff": float((x - y).mean()),
                    "wilcoxon_p": w, "ttest_p": t, "note": MIN_P_NOTE.get(len(seeds), "")})
    return out


def bootstrap_diff_ci(counts_a: list[PixelCounts], counts_b: list[PixelCounts], n_boot: int = 10000,
                      seed: int = 0) -> tuple[float, float]:
    """95 % percentile CI of micro-Dice(a) − micro-Dice(b), resampling images (aligned lists)."""
    def arr(counts):
        return np.array([[c.tp, c.fp, c.fn] for c in counts], dtype=float)

    a, b = arr(counts_a), arr(counts_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))

    def micro_dice(m):
        s = m[idx].sum(axis=1)
        denom = 2 * s[:, 0] + s[:, 1] + s[:, 2]
        return np.where(denom > 0, 2 * s[:, 0] / np.maximum(denom, 1e-12), 1.0)

    diff = micro_dice(a) - micro_dice(b)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float(lo), float(hi)


def per_image_counts(run_dirs: list[Path], label_set: str = "box", split: str = "test") -> dict[str, PixelCounts]:
    """Per image, the pixel counts summed over the given runs (one arm's seeds)."""
    total: dict[str, PixelCounts] = {}
    for run in run_dirs:
        for r in read_csv(Path(run) / f"{split}_per_image.csv"):
            if r["label_set"] == label_set:
                c = PixelCounts(int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"]))
                total[r["image_id"]] = total.get(r["image_id"], PixelCounts(0, 0, 0, 0)) + c
    return total


def sensitivity_table(index_rows: list[dict]) -> list[dict]:
    """Screen results: arm, lr, best val Dice (the learning-rate sensitivity curves)."""
    return [{"arm": r["optimizer"], "lr": _float(r["lr"]), "best_val_dice": _float(r["best_val_dice"])}
            for r in index_rows if r["stage"] == "screen"]


def _arm_of(run: Path) -> str:
    optim = yaml.safe_load((Path(run) / "config.yaml").read_text())["optim"]
    return optim.get("arm", optim.get("name"))


def cost_table(run_dirs: list[Path]) -> list[dict]:
    """Per arm: median optimizer-step and forward/backward times, and peak memory."""
    by = defaultdict(lambda: {"opt": [], "fb": [], "mem": []})
    for run in run_dirs:
        arm = _arm_of(run)
        for r in read_csv(Path(run) / "steps.csv"):
            by[arm]["opt"].append(_float(r["opt_step_ms"]))
            by[arm]["fb"].append(_float(r["fwd_bwd_ms"]))
        by[arm]["mem"] += [_float(r["peak_mem_mb"]) for r in read_csv(Path(run) / "system.csv")]
    return [{"arm": arm, "opt_step_ms_median": median(v["opt"]), "fwd_bwd_ms_median": median(v["fb"]),
             "peak_mem_mb_max": max(v["mem"])} for arm, v in by.items()]


def flatness_table(run_dirs: list[Path]) -> list[dict]:
    """Per arm: mean/std over seeds of the Hutchinson trace estimate."""
    by = defaultdict(list)
    for run in run_dirs:
        path = Path(run) / "flatness.json"
        if path.exists():
            by[_arm_of(run)].append(json.loads(path.read_text())["trace_mean"])
    return [{"arm": arm, "n_seeds": len(v), "trace_mean_mean": float(np.mean(v)),
             "trace_mean_std": float(np.std(v, ddof=1)) if len(v) > 1 else math.nan} for arm, v in by.items()]


def hardware_table(hw_dirs: list[Path]) -> list[dict]:
    """Per hardware run: backend, qubits, CZ count, depth, fit quality and calibration medians."""
    out = []
    for d in hw_dirs:
        d = Path(d)
        tr = json.loads((d / "transpile.json").read_text())
        fit = json.loads((d / "fourier_hw.json").read_text())["meta"]["fit"]
        cal = json.loads((d / "calibration.json").read_text())
        job = json.loads((d / "job.json").read_text())
        q = list(cal["qubits"].values())

        def med(key, scale=1.0):
            vals = [v[key] * scale for v in q if v.get(key) is not None]
            return median(vals) if vals else math.nan

        two_q = [v for v in cal.get("two_qubit_errors", {}).values() if v is not None]
        out.append({"arm": d.name, "backend": tr["backend"], "job_id": job.get("job_id"),
                    "physical_qubits": " ".join(map(str, tr["physical_qubits"])), "cz_count": tr["cz_count"],
                    "depth": tr["depth"], "r2": fit.get("r2"), "rmse_vs_reference": fit.get("rmse_vs_reference"),
                    "coef_l2_distance": fit.get("coef_l2_distance"), "t1_median_us": med("t1", 1e6),
                    "t2_median_us": med("t2", 1e6), "readout_error_median": med("readout_error"),
                    "cz_error_median": median(two_q) if two_q else math.nan})
    return out

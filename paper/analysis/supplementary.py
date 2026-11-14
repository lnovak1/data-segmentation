"""The article's supplementary tables, computed from files only (no MLflow, no GPU).

Inputs: the tables of ``fetch_mlflow.py`` (``paper/analysis/data/``), the report (``reports/coco_person/``),
its cache of the two ensembles' per-image test counts, and the manifest. Outputs, in ``paper/analysis/out/``:

* ``convergence.csv`` — validation micro Dice after each validation: mean and sd over the five folds of each
  arm, and the difference paired by fold (article Table V).
* ``steps_to_target.csv`` — the first validation at which each fold run reaches a given validation score.
* ``training_dynamics.csv`` — training loss, update norm and gradient norm per 1,250-step window.
* ``cost.csv`` — duration of the training runs, cost of one optimizer update, size of the model
  (article Table VI).
* ``cv_validation.csv`` — best validation score of each arm and their difference paired by fold.
* ``strata.csv`` and ``image_counts.csv`` — the two fold ensembles on person-free images and on images with
  a small or a large person (article Table VII).

**Protocol or post hoc.** ``cost.csv`` and the scores of ``cv_validation.csv`` are quantities the protocol
lists as secondary ("optimizer update time and memory; wall-clock time", "the cross-validated validation
scores") and that ``segstudy report`` does not tabulate. **Everything else is post hoc** (decision D37): the
differences by step, the steps to a target, the training dynamics and the breakdown by person size were
not planned in the protocol, so they describe the result and suggest explanations; they do not test
anything. The confirmatory numbers are the report's (``primary.csv``, ``bootstrap.csv``,
``metrics_summary.csv``).

Run it from the repository root::

    uv run python paper/analysis/supplementary.py

The statistics are the study's own (``segstudy.stats``); the two that are new — a bootstrap of a per-image
mean and the per-image Dice — follow the same conventions and are a few lines each, below. The script is
not covered by the test suite; it asserts the facts it relies on (same images in both tables, the report's
bootstrap reproduced exactly).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import jax
import numpy as np

from segstudy.model import init_variables
from segstudy.stats import BOOTSTRAP_SEED, micro_dice, paired_bootstrap, paired_fold_difference

ARMS = ("celo2", "adamw")
FOLDS = range(5)
TARGETS = (0.80, 0.83, 0.84, 0.85, 0.86)  # validation micro Dice levels for steps_to_target.csv

REPO = Path(__file__).resolve().parents[2]
REPORT = REPO / "reports" / "coco_person"
MANIFEST = REPO / "manifests" / "coco_person_v1.json"
DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "out"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {(OUT / name).relative_to(REPO)} ({len(rows)} rows)")


def mean_sd(values: np.ndarray) -> tuple[float, float]:
    """Mean and sample standard deviation (n − 1), as everywhere in the study."""
    return float(np.mean(values)), float(np.std(values, ddof=1))


# ------------------------------------------------------------------------------------- course of training


def by_fold(rows: list[dict[str, str]], column: str, step_column: str) -> dict[str, dict[int, np.ndarray]]:
    """``{arm: {step: values of the five folds, in fold order}}`` from a long table."""
    out: dict[str, dict[int, np.ndarray]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for step in sorted({int(r[step_column]) for r in rows}):
            sel = sorted(
                (int(r["fold"]), float(r[column])) for r in rows if r["arm"] == arm and int(r[step_column]) == step
            )
            if [fold for fold, _ in sel] != list(FOLDS):
                raise SystemExit(f"{arm}, step {step}: expected one value per fold")
            out[arm][step] = np.array([value for _, value in sel])
    return out


def convergence() -> None:
    """Validation micro Dice at each validation; a positive difference means Celo2 is ahead."""
    val = by_fold(read_csv(DATA / "validation_history.csv"), "val_dice_micro", "step")
    rows = []
    for step in val["celo2"]:
        celo2, adamw = val["celo2"][step], val["adamw"][step]
        diff = paired_fold_difference(celo2, adamw)
        rows.append(
            {
                "step": step,
                "celo2_mean": f"{mean_sd(celo2)[0]:.6f}",
                "celo2_sd": f"{mean_sd(celo2)[1]:.6f}",
                "adamw_mean": f"{mean_sd(adamw)[0]:.6f}",
                "adamw_sd": f"{mean_sd(adamw)[1]:.6f}",
                "diff_mean": f"{diff['mean']:.6f}",
                "diff_sd": f"{diff['sd']:.6f}",
                "folds_celo2_ahead": int(np.sum(celo2 > adamw)),
            }
        )
    write_csv("convergence.csv", rows)

    targets = []
    for target in TARGETS:
        for arm in ARMS:
            first = [min((s for s, v in val[arm].items() if v[fold] >= target), default="") for fold in FOLDS]
            targets.append({"target": target, "arm": arm} | {f"fold{fold}": first[fold] for fold in FOLDS})
    write_csv("steps_to_target.csv", targets)


def training_dynamics() -> None:
    """Training loss, ‖update‖₂ and ‖gradient‖₂ averaged over each window, then over folds.

    The update norm is the global L2 norm of what is added to the parameters in one step (learning rate
    and weight decay included), so it compares how far each optimizer moves at its own learning rate.
    """
    table = read_csv(DATA / "train_windows.csv")
    rows = []
    for column in ("loss", "update_norm", "grad_norm"):
        values = by_fold(table, column, "last_step")
        for last_step in values["celo2"]:
            celo2, adamw = values["celo2"][last_step], values["adamw"][last_step]
            rows.append(
                {
                    "quantity": column,
                    "first_step": last_step - 1249,
                    "last_step": last_step,
                    "celo2_mean": f"{mean_sd(celo2)[0]:.6f}",
                    "celo2_sd": f"{mean_sd(celo2)[1]:.6f}",
                    "adamw_mean": f"{mean_sd(adamw)[0]:.6f}",
                    "adamw_sd": f"{mean_sd(adamw)[1]:.6f}",
                    "folds_celo2_lower": int(np.sum(celo2 < adamw)),
                }
            )
        # All 12,500 steps: the windows have equal length, so the mean of the window means is the run's mean.
        celo2 = np.mean([values["celo2"][s] for s in values["celo2"]], axis=0)
        adamw = np.mean([values["adamw"][s] for s in values["adamw"]], axis=0)
        rows.append(
            {
                "quantity": column,
                "first_step": 1,
                "last_step": 12500,
                "celo2_mean": f"{mean_sd(celo2)[0]:.6f}",
                "celo2_sd": f"{mean_sd(celo2)[1]:.6f}",
                "adamw_mean": f"{mean_sd(adamw)[0]:.6f}",
                "adamw_sd": f"{mean_sd(adamw)[1]:.6f}",
                "folds_celo2_lower": int(np.sum(celo2 < adamw)),
            }
        )
    write_csv("training_dynamics.csv", rows)


# ------------------------------------------------------------------------------------- cost


def cost() -> None:
    """Run durations, the isolated optimizer update, and the size of the model the optimizers act on."""
    runs = read_csv(DATA / "training_runs.csv")
    bench = {r["arm"]: r for r in read_csv(DATA / "bench.csv")}
    params = init_variables(jax.random.PRNGKey(0))["params"]
    leaves = jax.tree.leaves(params)
    n_params = sum(leaf.size for leaf in leaves)
    n_matrix = sum(leaf.size for leaf in leaves if leaf.ndim >= 2)  # what Celo2's learned rule updates (D13)
    params_mib = n_params * 4 / 2**20  # float32

    rows = [
        {"quantity": "trainable parameters", "celo2": n_params, "adamw": n_params, "ratio": ""},
        {"quantity": "of which in tensors with >= 2 axes", "celo2": n_matrix, "adamw": n_matrix, "ratio": ""},
        {
            "quantity": "tensors with >= 2 axes / with 1 axis",
            "celo2": f"{sum(leaf.ndim >= 2 for leaf in leaves)} / {sum(leaf.ndim < 2 for leaf in leaves)}",
            "adamw": "",
            "ratio": "",
        },
        {
            "quantity": "parameters as float32 (MiB)",
            "celo2": f"{params_mib:.2f}",
            "adamw": f"{params_mib:.2f}",
            "ratio": "",
        },
    ]
    for label, column in (
        ("optimizer update mean (ms)", "update_ms_mean"),
        ("optimizer update sd (ms)", "update_ms_sd"),
        ("optimizer state (MiB)", "opt_state_mib"),
        ("peak device memory of the update (MiB)", "peak_mem_mib"),
    ):
        celo2, adamw = float(bench["celo2"][column]), float(bench["adamw"][column])
        ratio = "" if column == "update_ms_sd" else f"{celo2 / adamw:.3f}"  # a ratio of two sds says nothing
        rows.append({"quantity": label, "celo2": f"{celo2:.3f}", "adamw": f"{adamw:.3f}", "ratio": ratio})
    state = {arm: float(bench[arm]["opt_state_mib"]) / params_mib for arm in ARMS}
    rows.append(
        {
            "quantity": "optimizer state / parameters",
            "celo2": f"{state['celo2']:.3f}",
            "adamw": f"{state['adamw']:.3f}",
            "ratio": "",
        }
    )

    minutes = {arm: np.array([float(r["minutes"]) for r in runs if r["arm"] == arm]) for arm in ARMS}
    stats = {arm: mean_sd(minutes[arm]) for arm in ARMS}
    for label, value in (
        ("training runs", {arm: str(len(minutes[arm])) for arm in ARMS}),
        ("run duration mean (min)", {arm: f"{stats[arm][0]:.2f}" for arm in ARMS}),
        ("run duration sd (min)", {arm: f"{stats[arm][1]:.2f}" for arm in ARMS}),
        ("run duration shortest (min)", {arm: f"{minutes[arm].min():.2f}" for arm in ARMS}),
        ("run duration longest (min)", {arm: f"{minutes[arm].max():.2f}" for arm in ARMS}),
        ("all runs (GPU-hours)", {arm: f"{minutes[arm].sum() / 60:.2f}" for arm in ARMS}),
    ):
        ratio = f"{stats['celo2'][0] / stats['adamw'][0]:.4f}" if label == "run duration mean (min)" else ""
        rows.append({"quantity": label, "celo2": value["celo2"], "adamw": value["adamw"], "ratio": ratio})
    extra = (stats["celo2"][0] - stats["adamw"][0]) * 60_000 / 12_500  # ms per optimizer step
    rows.append({"quantity": "extra time per step in a run (ms)", "celo2": f"{extra:.1f}", "adamw": "", "ratio": ""})
    rows.append(
        {
            "quantity": "both arms (GPU-hours)",
            "celo2": f"{(minutes['celo2'].sum() + minutes['adamw'].sum()) / 60:.2f}",
            "adamw": "",
            "ratio": "",
        }
    )
    write_csv("cost.csv", rows)


# ------------------------------------------------------------------------------------- validation scores


def cv_validation() -> None:
    """Best validation micro Dice of each fold run (the report's ``cv_validation.csv``), paired by fold."""
    table = read_csv(REPORT / "cv_validation.csv")
    best = {
        arm: np.array(
            [float(r["best_val_dice"]) for r in sorted(table, key=lambda r: int(r["fold"])) if r["arm"] == arm]
        )
        for arm in ARMS
    }
    diff = paired_fold_difference(best["celo2"], best["adamw"])
    rows = [
        {
            "quantity": f"{arm} best validation micro Dice",
            "mean": f"{mean_sd(best[arm])[0]:.6f}",
            "sd": f"{mean_sd(best[arm])[1]:.6f}",
            "lo": "",
            "hi": "",
        }
        for arm in ARMS
    ]
    rows.append(
        {
            "quantity": "celo2 - adamw, paired by fold",
            "mean": f"{diff['mean']:.6f}",
            "sd": f"{diff['sd']:.6f}",
            "lo": f"{diff['lo']:.6f}",
            "hi": f"{diff['hi']:.6f}",
        }
    )
    write_csv("cv_validation.csv", rows)


# ------------------------------------------------------------------------------------- test images


def per_image(arm: str) -> tuple[list[str], np.ndarray]:
    """Image ids and N×4 ``[tp, fp, fn, tn]`` counts of an arm's fold ensemble on the test set."""
    path = REPORT / ".downloads" / arm / "test_per_image.csv"
    if not path.exists():
        raise SystemExit(f"{path.relative_to(REPO)} is missing: run fetch_mlflow.py (or `segstudy report`) first")
    rows = read_csv(path)
    return [r["image_id"] for r in rows], np.array([[int(r[k]) for k in ("tp", "fp", "fn", "tn")] for r in rows])


def image_dice(counts: np.ndarray) -> np.ndarray:
    """Dice of each image; 1 when there is nothing to find and nothing predicted (``segstudy.metrics``)."""
    tp, fp, fn = counts[:, 0], counts[:, 1], counts[:, 2]
    den = 2 * tp + fp + fn
    return np.where(den == 0, 1.0, 2 * tp / np.maximum(den, 1))


def bootstrap_mean(a: np.ndarray, b: np.ndarray, n_resamples: int = 10_000, seed: int = BOOTSTRAP_SEED) -> dict:
    """95% percentile interval of mean(a) − mean(b) over resampled images (paired: the same images).

    The per-image counterpart of :func:`segstudy.stats.paired_bootstrap`, with the same generator, seed and
    number of resamples (D29).
    """
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    means = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(axis=1) for _ in range(0, n_resamples, 500)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def strata() -> None:
    """The two ensembles on person-free images and on images with a small or a large person.

    An image is *person-free* when it has no person pixel (tp + fn = 0); otherwise *small* or *large* by its
    person fraction (tp + fn) / (all valid pixels) against the manifest's median, the threshold that
    stratified the folds (D06) — here measured at the evaluation resolution, so the group sizes differ by a
    few images from the manifest's, which were measured on the original annotations.
    """
    (ids_c, celo2), (ids_a, adamw) = per_image("celo2"), per_image("adamw")
    if ids_c != ids_a or len(ids_c) != 5000:
        raise SystemExit("the two ensembles were not scored on the same 5,000 test images")
    truth = celo2[:, 0] + celo2[:, 2]
    if not np.array_equal(truth, adamw[:, 0] + adamw[:, 2]):
        raise SystemExit("the two tables disagree on the ground truth")
    report = read_csv(REPORT / "bootstrap.csv")[0]
    check = paired_bootstrap(celo2, adamw)
    if not np.allclose([check["diff"], check["lo"], check["hi"]], [float(report[k]) for k in ("diff", "lo", "hi")]):
        raise SystemExit("the report's bootstrap is not reproduced from the cached per-image tables")

    median = json.loads(MANIFEST.read_text())["params"]["median_person_fraction"]
    fraction = truth / celo2.sum(axis=1)
    groups = {
        "all": np.ones(len(truth), bool),
        "person-free": truth == 0,
        "with person": truth > 0,
        "small person": (truth > 0) & (fraction <= median),
        "large person": fraction > median,
    }
    dice = {"celo2": image_dice(celo2), "adamw": image_dice(adamw)}
    rows, counts = [], []

    def add(group: str, quantity: str, c: float, a: float, interval: dict | None) -> None:
        rows.append(
            {
                "group": group,
                "images": int(groups[group].sum()),
                "quantity": quantity,
                "celo2": f"{c:.6f}",
                "adamw": f"{a:.6f}",
                "diff": f"{c - a:.6f}",
                "lo": "" if interval is None else f"{interval['lo']:.6f}",
                "hi": "" if interval is None else f"{interval['hi']:.6f}",
            }
        )

    for group, mask in groups.items():
        c, a = celo2[mask], adamw[mask]
        if group == "person-free":  # Dice is 0 or 1 here: 1 only if not a single pixel is predicted
            clean_c, clean_a = (c[:, 1] == 0).astype(float), (a[:, 1] == 0).astype(float)
            add(group, "share predicted empty", clean_c.mean(), clean_a.mean(), bootstrap_mean(clean_c, clean_a))
            counts += [
                {"group": group, "count": "empty in both", "images": int(np.sum((clean_c == 1) & (clean_a == 1)))},
                {
                    "group": group,
                    "count": "empty only in celo2",
                    "images": int(np.sum((clean_c == 1) & (clean_a == 0))),
                },
                {
                    "group": group,
                    "count": "empty only in adamw",
                    "images": int(np.sum((clean_c == 0) & (clean_a == 1))),
                },
                {"group": group, "count": "empty in neither", "images": int(np.sum((clean_c == 0) & (clean_a == 0)))},
            ]
        else:
            add(group, "micro Dice", micro_dice(c), micro_dice(a), paired_bootstrap(c, a))
            for name, k in (("micro precision", 1), ("micro recall", 2)):
                add(
                    group,
                    name,
                    c[:, 0].sum() / (c[:, 0] + c[:, k]).sum(),
                    a[:, 0].sum() / (a[:, 0] + a[:, k]).sum(),
                    None,
                )
            if group != "all":
                counts.append(
                    {
                        "group": group,
                        "count": "missed by both (tp = 0)",
                        "images": int(np.sum((c[:, 0] == 0) & (a[:, 0] == 0))),
                    }
                )
        add(
            group,
            "mean per-image Dice",
            dice["celo2"][mask].mean(),
            dice["adamw"][mask].mean(),
            bootstrap_mean(dice["celo2"][mask], dice["adamw"][mask]),
        )
        better, worse = dice["celo2"][mask] > dice["adamw"][mask], dice["celo2"][mask] < dice["adamw"][mask]
        counts += [
            {"group": group, "count": "celo2 has the higher Dice", "images": int(better.sum())},
            {"group": group, "count": "adamw has the higher Dice", "images": int(worse.sum())},
            {"group": group, "count": "same Dice", "images": int(mask.sum() - better.sum() - worse.sum())},
        ]
    for arm, table in (("celo2", celo2), ("adamw", adamw)):
        for name, k in (("tp", 0), ("fp", 1), ("fn", 2)):
            counts.append({"group": "all", "count": f"{arm} {name} pixels", "images": int(table[:, k].sum())})
    write_csv("strata.csv", rows)
    write_csv("image_counts.csv", counts)


def main() -> None:
    convergence()
    training_dynamics()
    cost()
    cv_validation()
    strata()


if __name__ == "__main__":
    main()

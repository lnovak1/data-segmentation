"""The article's supplementary tables, computed from files only (no MLflow, no GPU).

Inputs: the tables of ``fetch_mlflow.py`` (``paper/analysis/data/``), the report (``reports/coco_person/``),
its cache of the four ensembles' per-image test counts, and the manifest. Outputs, in ``paper/analysis/out/``:

* ``convergence.csv`` — validation micro Dice after each validation: mean and sd over the five folds of each
  arm, and the difference paired by fold (article Table V).
* ``steps_to_target.csv`` — the first validation at which each fold run reaches a given validation score.
* ``training_dynamics.csv`` — training loss, update norm and gradient norm per 1,250-step window.
* ``cost.csv`` — duration of the training runs, cost of one optimizer update, size of the model
  (article Table VI).
* ``cv_validation.csv`` — best validation score of each arm and their difference paired by fold.
* ``strata.csv`` and ``image_counts.csv`` — the fold ensembles on person-free images and on images with
  a small or a large person.

**Four arms, five pairs.** Celo2 and AdamW are the primary arms; ELO-Celo2 was added after their result was
known (decision D39) and Quant-ELO-Celo2 after that (D43). Every table has one column per arm. A difference is
always *first − second* of a pair. The columns of the primary pair, Celo2 − AdamW, keep the plain names they
had before the third arm (``diff_mean``, ``folds_celo2_ahead``, ``diff``, ``lo``, ``hi``, ``ratio``); the
columns of the added pairs (:data:`ADDED_PAIRS`) carry the pair in their name (``elo_celo2_minus_adamw_mean``,
``folds_elo_celo2_ahead_of_adamw``). Nothing that existed before the fourth arm was renamed or reordered: its
columns and rows are appended. Quant-ELO-Celo2 − ELO-Celo2 is the comparison planned for the fourth arm (D44).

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

ARMS = ("celo2", "adamw", "elo_celo2", "quant_elo_celo2")
PRIMARY = ("celo2", "adamw")  # the comparison fixed before training (D12)
ADDED = ("elo_celo2", "quant_elo_celo2")  # the arms added after the primary result (D39, D43), in that order
ADDED_PAIRS = (  # first − second, for the added arms; the third is the fourth arm's planned comparison (D44)
    ("elo_celo2", "adamw"),
    ("elo_celo2", "celo2"),
    ("quant_elo_celo2", "elo_celo2"),
    ("quant_elo_celo2", "adamw"),
)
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
    """Validation micro Dice at each validation; a positive difference means the first arm of the pair is ahead."""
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
        for arm in ADDED:  # each added arm's own columns, then its pairs: appended, in the order the arms joined
            rows[-1] |= {
                f"{arm}_mean": f"{mean_sd(val[arm][step])[0]:.6f}",
                f"{arm}_sd": f"{mean_sd(val[arm][step])[1]:.6f}",
            }
            for first, second in (pair for pair in ADDED_PAIRS if pair[0] == arm):
                pair = paired_fold_difference(val[first][step], val[second][step])
                rows[-1] |= {
                    f"{first}_minus_{second}_mean": f"{pair['mean']:.6f}",
                    f"{first}_minus_{second}_sd": f"{pair['sd']:.6f}",
                    f"folds_{first}_ahead_of_{second}": int(np.sum(val[first][step] > val[second][step])),
                }
    write_csv("convergence.csv", rows)

    targets = []
    for target in TARGETS:
        for arm in ARMS:
            first = [min((s for s, v in val[arm].items() if v[fold] >= target), default="") for fold in FOLDS]
            targets.append({"target": target, "arm": arm} | {f"fold{fold}": first[fold] for fold in FOLDS})
    write_csv("steps_to_target.csv", targets)


def added_arms(values: dict[str, np.ndarray]) -> dict:
    """The added arms' columns of ``training_dynamics.csv``: for each, its mean and sd over folds, and on how
    many folds its value is the lower one against each arm that joined before it."""
    out: dict[str, str | int] = {}
    for arm in ADDED:
        out |= {f"{arm}_mean": f"{mean_sd(values[arm])[0]:.6f}", f"{arm}_sd": f"{mean_sd(values[arm])[1]:.6f}"}
        for earlier in ARMS[: ARMS.index(arm)]:
            out[f"folds_{arm}_lower_than_{earlier}"] = int(np.sum(values[arm] < values[earlier]))
    return out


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
                | added_arms({arm: values[arm][last_step] for arm in ARMS})
            )
        # All 12,500 steps: the windows have equal length, so the mean of the window means is the run's mean.
        celo2 = np.mean([values["celo2"][s] for s in values["celo2"]], axis=0)
        adamw = np.mean([values["adamw"][s] for s in values["adamw"]], axis=0)
        whole_run = {arm: np.mean([values[arm][s] for s in values[arm]], axis=0) for arm in ARMS}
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
            | added_arms(whole_run)
        )
    write_csv("training_dynamics.csv", rows)


# ------------------------------------------------------------------------------------- cost


def cost() -> None:
    """Run durations, the isolated optimizer update, and the size of the model the optimizers act on.

    ``ratio`` is Celo2 / AdamW, ``ratio_elo_celo2`` is ELO-Celo2 / AdamW and ``ratio_quant_elo_celo2`` is
    Quant-ELO-Celo2 / AdamW.
    """
    runs = read_csv(DATA / "training_runs.csv")
    bench = {r["arm"]: r for r in read_csv(DATA / "bench.csv")}
    if len({r["run_id"] for r in bench.values()}) != 1 or set(bench) != set(ARMS):
        raise SystemExit("bench.csv must hold the four arms measured in one benchmark run")
    params = init_variables(jax.random.PRNGKey(0))["params"]
    leaves = jax.tree.leaves(params)
    n_params = sum(leaf.size for leaf in leaves)
    n_matrix = sum(leaf.size for leaf in leaves if leaf.ndim >= 2)  # what the learned rule updates (D13, D40)
    params_mib = n_params * 4 / 2**20  # float32

    def line(quantity: str, values: dict[str, str] | str, ratios: dict[str, str] | None = None) -> dict:
        """One row. ``values`` is one value per arm, or a single value of the whole study (written in the first
        column). ``ratios`` is each learned optimizer's value divided by AdamW's, where that means something."""
        per_arm = values if isinstance(values, dict) else dict.fromkeys(ARMS, "") | {"celo2": values}
        ratios = ratios or {}
        return (
            {"quantity": quantity}
            | {arm: per_arm[arm] for arm in ARMS[:3]}
            | {"ratio": ratios.get("celo2", ""), "ratio_elo_celo2": ratios.get("elo_celo2", "")}
            | {
                "quant_elo_celo2": per_arm["quant_elo_celo2"],
                "ratio_quant_elo_celo2": ratios.get("quant_elo_celo2", ""),
            }
        )

    def to_adamw(value: dict[str, float], digits: int) -> dict[str, str]:
        return {arm: f"{value[arm] / value['adamw']:.{digits}f}" for arm in ARMS if arm != "adamw"}

    same = lambda value: dict.fromkeys(ARMS, str(value))  # noqa: E731  (a property of the model, equal for every arm)
    tensors = f"{sum(leaf.ndim >= 2 for leaf in leaves)} / {sum(leaf.ndim < 2 for leaf in leaves)}"
    rows = [
        line("trainable parameters", same(n_params)),
        line("of which in tensors with >= 2 axes", same(n_matrix)),
        line("tensors with >= 2 axes / with 1 axis", tensors),
        line("parameters as float32 (MiB)", same(f"{params_mib:.2f}")),
    ]
    for label, column in (
        ("optimizer update mean (ms)", "update_ms_mean"),
        ("optimizer update sd (ms)", "update_ms_sd"),
        ("optimizer state (MiB)", "opt_state_mib"),
        ("peak device memory of the update (MiB)", "peak_mem_mib"),
    ):
        value = {arm: float(bench[arm][column]) for arm in ARMS}
        with_ratio = column != "update_ms_sd"  # a ratio of two sds says nothing
        rows.append(line(label, {arm: f"{value[arm]:.3f}" for arm in ARMS}, to_adamw(value, 3) if with_ratio else None))
    rows.append(
        line(
            "optimizer state / parameters",
            {arm: f"{float(bench[arm]['opt_state_mib']) / params_mib:.3f}" for arm in ARMS},
        )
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
        is_mean = label == "run duration mean (min)"
        rows.append(line(label, value, to_adamw({arm: stats[arm][0] for arm in ARMS}, 4) if is_mean else None))
    extra = {arm: (stats[arm][0] - stats["adamw"][0]) * 60_000 / 12_500 for arm in ARMS}  # ms per optimizer step
    rows.append(
        line(
            "extra time per step in a run (ms)",
            {arm: "" if arm == "adamw" else f"{extra[arm]:.1f}" for arm in ARMS},
        )
    )

    def gpu_hours(arms: tuple[str, ...]) -> str:
        return f"{sum(minutes[arm].sum() for arm in arms) / 60:.2f}"

    rows.append(line("both arms (GPU-hours)", gpu_hours(ARMS[:2])))
    rows.append(line("all three arms (GPU-hours)", gpu_hours(ARMS[:3])))
    rows.append(line("all four arms (GPU-hours)", gpu_hours(ARMS)))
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
    for first, second in (PRIMARY, *ADDED_PAIRS):
        diff = paired_fold_difference(best[first], best[second])
        rows.append(
            {
                "quantity": f"{first} - {second}, paired by fold",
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
    """The four ensembles on person-free images and on images with a small or a large person.

    An image is *person-free* when it has no person pixel (tp + fn = 0); otherwise *small* or *large* by its
    person fraction (tp + fn) / (all valid pixels) against the manifest's median, the threshold that
    stratified the folds (D06) — here measured at the evaluation resolution, so the group sizes differ by a
    few images from the manifest's, which were measured on the original annotations.
    """
    tables = {}
    ids = None
    for arm in ARMS:
        arm_ids, tables[arm] = per_image(arm)
        ids = ids or arm_ids
        if arm_ids != ids or len(arm_ids) != 5000:
            raise SystemExit("the ensembles were not scored on the same 5,000 test images")
    celo2 = tables["celo2"]
    truth = celo2[:, 0] + celo2[:, 2]
    if any(not np.array_equal(truth, t[:, 0] + t[:, 2]) for t in tables.values()):
        raise SystemExit("the tables disagree on the ground truth")
    report = {r["comparison"].split(",")[0]: r for r in read_csv(REPORT / "bootstrap.csv")}
    for first, second in (PRIMARY, *ADDED_PAIRS):
        want = report[f"{first}_ensemble - {second}_ensemble"]
        check = paired_bootstrap(tables[first], tables[second])
        if not np.allclose([check["diff"], check["lo"], check["hi"]], [float(want[k]) for k in ("diff", "lo", "hi")]):
            raise SystemExit(f"the report's bootstrap of {first} - {second} is not reproduced from the cached tables")

    median = json.loads(MANIFEST.read_text())["params"]["median_person_fraction"]
    fraction = truth / celo2.sum(axis=1)
    groups = {
        "all": np.ones(len(truth), bool),
        "person-free": truth == 0,
        "with person": truth > 0,
        "small person": (truth > 0) & (fraction <= median),
        "large person": fraction > median,
    }
    dice = {arm: image_dice(tables[arm]) for arm in ARMS}
    rows, counts = [], []

    def add(group: str, quantity: str, value: dict[str, float], intervals: dict | None) -> None:
        """One row: the value of each arm, then first − second of each pair with its bootstrap interval (the
        primary pair in ``diff``/``lo``/``hi``, the added pairs under their own names)."""
        row = {
            "group": group,
            "images": int(groups[group].sum()),
            "quantity": quantity,
            "celo2": f"{value['celo2']:.6f}",
            "adamw": f"{value['adamw']:.6f}",
            "diff": f"{value['celo2'] - value['adamw']:.6f}",
            "lo": "" if intervals is None else f"{intervals[PRIMARY]['lo']:.6f}",
            "hi": "" if intervals is None else f"{intervals[PRIMARY]['hi']:.6f}",
        }
        for arm in ADDED:  # each added arm's value, then its pairs: appended, in the order the arms joined
            row[arm] = f"{value[arm]:.6f}"
            for first, second in (pair for pair in ADDED_PAIRS if pair[0] == arm):
                name = f"{first}_minus_{second}"
                row[name] = f"{value[first] - value[second]:.6f}"
                row[f"{name}_lo"] = "" if intervals is None else f"{intervals[first, second]['lo']:.6f}"
                row[f"{name}_hi"] = "" if intervals is None else f"{intervals[first, second]['hi']:.6f}"
        rows.append(row)

    def for_pairs(function, values: dict[str, np.ndarray]) -> dict:
        return {pair: function(values[pair[0]], values[pair[1]]) for pair in (PRIMARY, *ADDED_PAIRS)}

    for group, mask in groups.items():
        sel = {arm: tables[arm][mask] for arm in ARMS}
        c, a = sel["celo2"], sel["adamw"]
        if group == "person-free":  # Dice is 0 or 1 here: 1 only if not a single pixel is predicted
            clean = {arm: (sel[arm][:, 1] == 0).astype(float) for arm in ARMS}
            clean_c, clean_a = clean["celo2"], clean["adamw"]
            add(
                group,
                "share predicted empty",
                {arm: clean[arm].mean() for arm in ARMS},
                for_pairs(bootstrap_mean, clean),
            )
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
            add(group, "micro Dice", {arm: micro_dice(sel[arm]) for arm in ARMS}, for_pairs(paired_bootstrap, sel))
            for name, k in (("micro precision", 1), ("micro recall", 2)):
                add(
                    group,
                    name,
                    {arm: sel[arm][:, 0].sum() / (sel[arm][:, 0] + sel[arm][:, k]).sum() for arm in ARMS},
                    None,
                )
            if group != "all":
                counts += [
                    {
                        "group": group,
                        "count": "missed by both (tp = 0)",
                        "images": int(np.sum((c[:, 0] == 0) & (a[:, 0] == 0))),
                    },
                    {
                        "group": group,
                        "count": "missed by all three (tp = 0)",
                        "images": int(np.sum(np.all([sel[arm][:, 0] == 0 for arm in ARMS[:3]], axis=0))),
                    },
                    {
                        "group": group,
                        "count": "missed by all four (tp = 0)",
                        "images": int(np.sum(np.all([sel[arm][:, 0] == 0 for arm in ARMS], axis=0))),
                    },
                ]
        in_group = {arm: dice[arm][mask] for arm in ARMS}
        add(
            group,
            "mean per-image Dice",
            {arm: in_group[arm].mean() for arm in ARMS},
            for_pairs(bootstrap_mean, in_group),
        )
        better, worse = in_group["celo2"] > in_group["adamw"], in_group["celo2"] < in_group["adamw"]
        counts += [
            {"group": group, "count": "celo2 has the higher Dice", "images": int(better.sum())},
            {"group": group, "count": "adamw has the higher Dice", "images": int(worse.sum())},
            {"group": group, "count": "same Dice", "images": int(mask.sum() - better.sum() - worse.sum())},
        ]
        for first, second in ADDED_PAIRS:
            higher, lower = in_group[first] > in_group[second], in_group[first] < in_group[second]
            counts += [
                {"group": group, "count": f"{first} higher than {second}", "images": int(higher.sum())},
                {"group": group, "count": f"{second} higher than {first}", "images": int(lower.sum())},
                {
                    "group": group,
                    "count": f"{first} same as {second}",
                    "images": int(mask.sum() - higher.sum() - lower.sum()),
                },
            ]
    for arm in ARMS:
        for name, k in (("tp", 0), ("fp", 1), ("fn", 2)):
            counts.append({"group": "all", "count": f"{arm} {name} pixels", "images": int(tables[arm][:, k].sum())})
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

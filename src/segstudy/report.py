"""The article's tables and figures, built from MLflow alone — nothing is retrained (spec §7.6; D12, D15).

``build_report`` reads, for each arm, its newest finished test evaluation, the fold runs it scored, and
their curves, and writes into ``out_dir``:

* ``primary.csv`` — test micro Dice per fold for both primary arms and Celo2 − AdamW, then the mean, standard
  deviation and 95% t-interval of the difference (the headline result);
* ``per_fold.csv`` — every test metric of every fold model and ensemble;
* ``metrics_summary.csv`` — each test metric's mean and standard deviation over the 5 folds, per arm;
* ``bootstrap.csv`` — the paired bootstrap over test images for each pair of fold ensembles compared;
* ``cv_validation.csv`` — each fold run's best validation micro Dice (fold 0 is where the LR was chosen,
  so its validation score is optimistic, D10);
* ``curves.pdf`` / ``curves.png`` — validation micro Dice and training loss against step, mean ± sd over
  folds, one colour per arm;
* ``sources.json`` — every run id the report read.

**Primary and added arms (D39, D43, D54).** The comparison fixed before training is Celo2 − AdamW
(:data:`PRIMARY`, D12); ``primary.csv`` holds it and nothing else, whatever other arms exist. ELO-Celo2,
Quant-ELO-Celo2 and Quant-Amp-ELO-Celo2 (:data:`ADDED`, in that order) joined after that result was known. An
added arm enters the report only once its test evaluation has finished; then its rows are appended to the
per-arm files, and ``added_arms.csv`` gives the fold-paired differences of :data:`COMPARISONS` that it
completes, computed exactly like the primary one: ELO-Celo2 from each primary arm; Quant-ELO-Celo2 from
ELO-Celo2 (its planned comparison, D44) and from AdamW; Quant-Amp-ELO-Celo2 from ELO-Celo2 (its planned
comparison, D55), from Quant-ELO-Celo2 and from AdamW (two descriptions, not planned comparisons).
ELO-Celo2's comparisons were not planned before the test set was first scored. Quant-ELO-Celo2's was fixed
before the arm had any run, but after three arms had been scored; Quant-Amp-ELO-Celo2's likewise, after four.
The article says so for ELO-Celo2 and Quant-ELO-Celo2; the fifth arm is not in the article (D54).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from segstudy.stages import StageError, assert_comparable
from segstudy.stats import paired_bootstrap, paired_fold_difference
from segstudy.tracking import RunInfo, Tracker

METRICS = [f"test/{k}_{agg}" for agg in ("micro", "mean") for k in ("dice", "iou", "precision", "recall")]
PRIMARY = ("celo2", "adamw")  # the comparison fixed before training (D12)
# Joined after the primary result (D39, D43, D54), in this order.
ADDED = ("elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2")
# first − second, for the added arms. New pairs go at the end, so that the rows of earlier reports keep their
# place. Quant-ELO-Celo2's planned comparison is the one with ELO-Celo2 (D44); so is Quant-Amp-ELO-Celo2's
# (D55), whose differences from Quant-ELO-Celo2 and from AdamW are reported beside it as descriptions.
COMPARISONS = (
    ("elo_celo2", "adamw"),
    ("elo_celo2", "celo2"),
    ("quant_elo_celo2", "elo_celo2"),
    ("quant_elo_celo2", "adamw"),
    ("quant_amp_elo_celo2", "elo_celo2"),
    ("quant_amp_elo_celo2", "quant_elo_celo2"),
    ("quant_amp_elo_celo2", "adamw"),
)
LABELS = {
    "celo2": "Celo2",
    "adamw": "AdamW",
    "elo_celo2": "ELO-Celo2",
    "quant_elo_celo2": "Quant-ELO-Celo2",
    "quant_amp_elo_celo2": "Quant-Amp-ELO-Celo2",
}
# Categorical slots 1 to 4 of the validated palette (light surface), fixed by arm: never cycled. Slots 3 and 4
# have less than 3:1 contrast against the surface, so the figure always carries the legend and the end labels.
# The palette is validated for any pair of its first three slots only. No slot passes as a fourth: yellow
# (slot 4) is the one that keeps every pair apart for colour-blind readers, but beside AdamW's orange it is
# below the floor for normal vision (ΔE 13.7, floor 15). The fourth line is therefore also dashed.
# The fifth line takes slot 5, magenta. Of the palette's remaining slots it is the one that the validator
# (all pairs, light surface, 2026-12-02) places farthest from the first four: for colour-blind readers its
# closest neighbour is ELO-Celo2's green (ΔE 6.1, inside the band that is allowed only with a second
# encoding), and for normal vision AdamW's orange (ΔE 12.9, below the floor of 15, as yellow is). So the fifth
# line has its own dash pattern, different from the fourth's, and the figure keeps its legend and end labels.
# With five lines the figure is at the limit of what one panel can carry.
COLORS = {
    "celo2": "#2a78d6",
    "adamw": "#eb6834",
    "elo_celo2": "#1baf7a",
    "quant_elo_celo2": "#eda100",
    "quant_amp_elo_celo2": "#e87ba4",
}
LINESTYLES = {
    "celo2": "-",
    "adamw": "-",
    "elo_celo2": "-",
    "quant_elo_celo2": (0, (5, 2)),
    "quant_amp_elo_celo2": (0, (5, 2, 1, 2)),  # dash-dot
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"
LABEL_GAP_PT = 12.0  # vertical distance between end labels that would otherwise overlap


def _finished_tests(tracker: Tracker, experiment: str, arm: str) -> list[RunInfo]:
    return [
        r
        for r in tracker.search(experiment, "tags.`job.stage` = 'test' and attributes.status = 'FINISHED'")
        if r.tags.get("job.arm") == arm
    ]


def _latest_test(tracker: Tracker, experiment: str, arm: str) -> RunInfo:
    runs = _finished_tests(tracker, experiment, arm)
    if not runs:
        raise StageError(f"no finished test evaluation for {arm}; the report needs both primary arms")
    return max(runs, key=lambda r: r.start_time)


def report_arms(tracker: Tracker, experiment: str) -> tuple[str, ...]:
    """The primary arms, then each added arm whose test evaluation has finished."""
    return PRIMARY + tuple(arm for arm in ADDED if _finished_tests(tracker, experiment, arm))


def _per_image_counts(tracker: Tracker, run_id: str, dst: Path) -> tuple[list[str], np.ndarray]:
    with tracker.download(run_id, "test_per_image.csv", dst).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["image_id"] for r in rows], np.array([[int(r[k]) for k in ("tp", "fp", "fn", "tn")] for r in rows])


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)


def _curve(tracker: Tracker, run_ids: Sequence[str], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(steps, mean, sd) over runs, on the steps every run logged."""
    histories = [{r.step: r.value for r in tracker.metric_history(rid, key)} for rid in run_ids]
    steps = sorted(set.intersection(*(set(h) for h in histories)))
    values = np.array([[h[s] for s in steps] for h in histories])
    return np.array(steps), values.mean(axis=0), values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(len(steps))


def label_offsets(end_values: dict[str, float], ylim: tuple[float, float], axis_height_pt: float) -> dict[str, float]:
    """Vertical offset (points) of each line's end label, so that no two labels overlap.

    Each label wants to sit at its line's end. Labels that would be less than :data:`LABEL_GAP_PT` apart form a
    cluster, and a cluster is laid out :data:`LABEL_GAP_PT` apart around the mean of its lines' ends. Spreading
    a cluster can push it into a neighbour, so clusters are merged until none collide. The order of the labels
    is always the order of the lines.
    """
    low, high = ylim
    order = sorted(end_values, key=lambda arm: end_values[arm])
    at = [(end_values[arm] - low) / (high - low) * axis_height_pt for arm in order]
    clusters = [[i] for i in range(len(order))]

    def edges(cluster: list[int]) -> tuple[float, float]:
        centre = sum(at[i] for i in cluster) / len(cluster)
        half = LABEL_GAP_PT * (len(cluster) - 1) / 2
        return centre - half, centre + half

    j = 0
    while j < len(clusters) - 1:
        if edges(clusters[j + 1])[0] - edges(clusters[j])[1] < LABEL_GAP_PT - 1e-9:
            clusters[j : j + 2] = [clusters[j] + clusters[j + 1]]
            j = max(j - 1, 0)  # the merged cluster is taller: check it against the one below again
        else:
            j += 1
    offsets = {}
    for cluster in clusters:
        bottom = edges(cluster)[0]
        for rank, i in enumerate(cluster):
            offsets[order[i]] = bottom + LABEL_GAP_PT * rank - at[i]
    return offsets


def _direct_labels(ax: plt.Axes, ends: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """Label each line at its end, in text ink (not the series colour). The labels start on their lines;
    :func:`_spread_labels` moves them apart once the layout has fixed the axis height."""
    return {
        arm: ax.annotate(
            LABELS[arm], end, xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK
        )
        for arm, end in ends.items()
    }


def _spread_labels(fig: Any, ax: plt.Axes, ends: dict[str, tuple[float, float]], labels: dict[str, Any]) -> None:
    height_pt = ax.get_window_extent().height * 72.0 / fig.dpi
    offsets = label_offsets({arm: end[1] for arm, end in ends.items()}, ax.get_ylim(), height_pt)
    for arm, label in labels.items():
        label.xyann = (4, offsets[arm])


def _figure(tracker: Tracker, fold_runs: dict[str, dict[int, str]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True)
    panels = (("val/dice_micro", "Validation micro Dice"), ("train/loss", "Training loss (Dice + BCE)"))
    placed = []
    for ax, (key, title) in zip(axes, panels, strict=True):
        ends = {}
        for arm in fold_runs:
            steps, mean, sd = _curve(tracker, list(fold_runs[arm].values()), key)
            ax.fill_between(steps, mean - sd, mean + sd, color=COLORS[arm], alpha=0.15, linewidth=0)
            ax.plot(steps, mean, color=COLORS[arm], linestyle=LINESTYLES[arm], linewidth=1.5, label=LABELS[arm])
            ends[arm] = (steps[-1], mean[-1])
        placed.append((ax, ends, _direct_labels(ax, ends)))
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("optimizer step", fontsize=9, color=MUTED)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, "mean ± sd over the 5 fold runs of each arm", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=4)
    fig.canvas.draw()  # fixes the axes' sizes, which the label spacing is measured against
    for ax, ends, labels in placed:
        _spread_labels(fig, ax, ends, labels)
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"curves.{suffix}", dpi=200)
    plt.close(fig)


def check_paired_folds(tracker: Tracker, fold_runs: dict[str, dict[int, str]]) -> None:
    """Refuse a paired difference between runs that did not see the same data: per fold, every arm must share
    the manifest, the train and validation id lists, and the seed (D22)."""
    arms = list(fold_runs)
    if any(fold_runs[arm].keys() != fold_runs[arms[0]].keys() for arm in arms):
        raise StageError("the arms were evaluated on different folds")
    for k in fold_runs[arms[0]]:
        runs = [tracker.get(fold_runs[arm][k]) for arm in arms]
        assert_comparable(runs, ["manifest_sha256", "train_ids_sha256", "val_ids_sha256", "seed"], f"fold {k}")


def pairwise_rows(
    fold_dice: dict[str, list[float]], folds: Sequence[int], comparisons: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    """For each (first, second) pair: test micro Dice per fold and first − second, then the mean, standard
    deviation and 95% t-interval of the difference — the primary table's computation, for another pair."""
    rows: list[dict[str, Any]] = []
    for first, second in comparisons:
        name = f"{first} - {second}"
        rows += [
            {
                "comparison": name,
                "fold": k,
                "first_test_dice_micro": a,
                "second_test_dice_micro": b,
                "difference": a - b,
            }
            for k, a, b in zip(folds, fold_dice[first], fold_dice[second], strict=True)
        ]
        diff = paired_fold_difference(fold_dice[first], fold_dice[second])
        rows += [
            {"comparison": name, "fold": label, "difference": diff[key]}
            for label, key in (("mean", "mean"), ("sd", "sd"), ("ci95_lo", "lo"), ("ci95_hi", "hi"))
        ]
    return rows


def build_report(tracker: Tracker, experiment: str, out_dir: Path) -> dict:
    """Write the report files into ``out_dir`` and return the sources (also saved as ``sources.json``)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / ".downloads"
    sources: dict = {}
    per_fold: list[dict[str, Any]] = []
    fold_dice: dict[str, list[float]] = {}
    fold_runs: dict[str, dict[int, str]] = {}
    ensembles: dict[str, tuple[list[str], np.ndarray]] = {}
    arms = report_arms(tracker, experiment)
    for arm in arms:
        test = _latest_test(tracker, experiment, arm)
        children = {c.name: c for c in tracker.children(test.run_id)}
        folds = sorted(int(n[4:]) for n in children if n.startswith("fold"))
        if not folds or "ensemble" not in children:
            raise StageError(f"test run {test.run_id} of {arm} is missing fold or ensemble results")
        fold_runs[arm] = {k: children[f"fold{k}"].tags["source_run_id"] for k in folds}
        fold_dice[arm] = [children[f"fold{k}"].metrics["test/dice_micro"] for k in folds]
        for name in [*(f"fold{k}" for k in folds), "ensemble"]:
            per_fold.append(
                {
                    "arm": arm,
                    "fold": name.removeprefix("fold"),
                    **{m: children[name].metrics.get(m, float("nan")) for m in METRICS},
                }
            )
        ensembles[arm] = _per_image_counts(tracker, children["ensemble"].run_id, work / arm)
        sources[arm] = {
            "test_run": test.run_id,
            "cv_parent": test.tags.get("cv_parent_id"),
            "reevaluation": test.tags.get("reevaluation", "false"),
            "children": {n: c.run_id for n, c in children.items()},
            "fold_runs": {str(k): v for k, v in fold_runs[arm].items()},
        }
    check_paired_folds(tracker, fold_runs)

    diff = paired_fold_difference(fold_dice["celo2"], fold_dice["adamw"])
    primary: list[dict[str, Any]] = [
        {"fold": k, "celo2_test_dice_micro": c, "adamw_test_dice_micro": a, "difference": c - a}
        for k, c, a in zip(fold_runs["celo2"], fold_dice["celo2"], fold_dice["adamw"], strict=True)
    ]
    primary += [
        {"fold": label, "difference": diff[key]}
        for label, key in (("mean", "mean"), ("sd", "sd"), ("ci95_lo", "lo"), ("ci95_hi", "hi"))
    ]
    _write_csv(
        out_dir / "primary.csv", ["fold", "celo2_test_dice_micro", "adamw_test_dice_micro", "difference"], primary
    )
    _write_csv(out_dir / "per_fold.csv", ["arm", "fold", *METRICS], per_fold)
    summary = []
    for arm in arms:
        for m in METRICS:
            vals = np.array([float(r[m]) for r in per_fold if r["arm"] == arm and r["fold"] != "ensemble"])
            summary.append({"arm": arm, "metric": m, "mean": float(vals.mean()), "sd": float(vals.std(ddof=1))})
    _write_csv(out_dir / "metrics_summary.csv", ["arm", "metric", "mean", "sd"], summary)

    added = [pair for pair in COMPARISONS if pair[0] in arms and pair[1] in arms]
    if added:
        _write_csv(
            out_dir / "added_arms.csv",
            ["comparison", "fold", "first_test_dice_micro", "second_test_dice_micro", "difference"],
            pairwise_rows(fold_dice, list(fold_runs[PRIMARY[0]]), added),
        )

    boot_rows = []
    for first, second in (PRIMARY, *added):
        (ids_a, counts_a), (ids_b, counts_b) = ensembles[first], ensembles[second]
        if ids_a != ids_b:
            raise StageError(f"the {first} and {second} ensembles were scored on different test images")
        boot_rows.append(
            {
                "comparison": f"{first}_ensemble - {second}_ensemble, test micro Dice",
                **paired_bootstrap(counts_a, counts_b),
            }
        )
    _write_csv(
        out_dir / "bootstrap.csv", ["comparison", "diff", "lo", "hi", "n_resamples", "seed", "confidence"], boot_rows
    )

    cv_rows = []
    for arm in arms:
        for k, rid in fold_runs[arm].items():
            run = tracker.get(rid)
            cv_rows.append(
                {
                    "arm": arm,
                    "fold": k,
                    "run_id": rid,
                    "lr": run.tags.get("lr", ""),
                    "best_val_dice": run.tags.get("best_val_dice", ""),
                    "fold0_lr_chosen_here": str(k == 0).lower(),
                }
            )
    _write_csv(
        out_dir / "cv_validation.csv", ["arm", "fold", "run_id", "lr", "best_val_dice", "fold0_lr_chosen_here"], cv_rows
    )
    _figure(tracker, fold_runs, out_dir)
    (out_dir / "sources.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n")
    return sources

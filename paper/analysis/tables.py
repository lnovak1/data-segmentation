"""Write the article's tables as LaTeX, straight from the result files (no number is typed by hand).

Run it from the repository root, after ``supplementary.py``::

    uv run python paper/analysis/tables.py

``paper/main.tex`` reads each table with ``\\input{tables/<name>}``; the caption and the label stay in
``main.tex``. One file per table goes to ``paper/tables/``:

=======================  ============================================================  =============
File                     Source                                                        Kind
=======================  ============================================================  =============
data_split.tex           manifests/coco_person_v1.json (``counts``)                    protocol
lr_screen.tex            paper/analysis/data/training_runs.csv (stage ``screen``)      protocol
per_fold.tex             reports/coco_person/cv_validation.csv and per_fold.csv        protocol
paired_differences.tex   reports/coco_person/primary.csv and added_arms.csv            protocol
test_metrics.tex         reports/coco_person/metrics_summary.csv and per_fold.csv      protocol
convergence.tex          paper/analysis/out/convergence.csv                            post hoc (D37)
cost.tex                 paper/analysis/out/cost.csv                                   protocol
strata.tex               paper/analysis/out/strata.csv                                 post hoc (D37)
strata_differences.tex   paper/analysis/out/strata.csv                                 post hoc (D37)
=======================  ============================================================  =============

Every table has the four optimizers: the two primary arms, ELO-Celo2, which was added after their result was
known (decision D39), and Quant-ELO-Celo2, added after that (D43). In ``paired_differences.tex`` the first row
is the comparison the protocol fixed before training, the next two are ELO-Celo2's, and the last two are
Quant-ELO-Celo2's, of which the first was fixed before that arm had any run (D44). The tables by training step
and by person size show, for the fourth optimizer, that planned pair only.

In the tables the fourth optimizer is written "Q-ELO-Celo2", so that eight columns of numbers fit a page.

"Protocol" tables hold numbers the frozen protocol asked for (``cost.tex`` holds its "optimizer update time
and memory; wall-clock time", which ``segstudy report`` does not tabulate); "post hoc" tables were added
while writing the article and are labelled exploratory there (decision D37). Values are rounded here and
nowhere else: scores to four decimal places, with the sign always shown on a difference.

The sentences of the article are typed by hand: after this script, run ``check_numbers.py``, which compares
every number typed in ``main.tex`` with the same result files and fails if a table here is out of date.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ARMS = ("celo2", "adamw", "elo_celo2", "quant_elo_celo2")
NAMES = {"celo2": "Celo2", "adamw": "AdamW", "elo_celo2": "ELO-Celo2", "quant_elo_celo2": "Q-ELO-Celo2"}
PRIMARY = ("celo2", "adamw")
PLANNED_FOURTH = ("quant_elo_celo2", "elo_celo2")  # the comparison fixed before the fourth arm had any run (D44)
# first minus second, with how the article labels each comparison
COMPARISONS = (
    (PRIMARY, "primary"),
    (("elo_celo2", "adamw"), "added"),
    (("elo_celo2", "celo2"), "added"),
    (PLANNED_FOURTH, r"planned$^{\ddagger}$"),
    (("quant_elo_celo2", "adamw"), "added"),
)
# The pairs shown in the tables by step and by person size: every pair but the last (the fourth arm is shown
# there against ELO-Celo2 only, its planned comparison).
SHOWN_PAIRS = tuple(pair for pair, _ in COMPARISONS[:4])


def pair_header(first_cell: str = "") -> list[str]:
    """Two header rows for the columns of :data:`SHOWN_PAIRS`: the names are too wide for one row."""
    return [
        row(first_cell, *(NAMES[a] for a, _ in SHOWN_PAIRS)),
        row("", *(f"$-$ {NAMES[b]}" for _, b in SHOWN_PAIRS)),
    ]


def pair_columns(prefix: str = "") -> dict[tuple[str, str], str]:
    """The name under which ``supplementary.py`` stores each shown pair (the primary pair has plain names)."""
    return {pair: (prefix if pair == PRIMARY else f"{pair[0]}_minus_{pair[1]}") for pair in SHOWN_PAIRS}


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / "reports" / "coco_person"
MANIFEST = REPO / "manifests" / "coco_person_v1.json"
DATA = HERE / "data"
DERIVED = HERE / "out"
OUT = HERE.parent / "tables"


# ----------------------------------------------------------------------------------- helpers


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def score(value: float | str) -> str:
    """A score in [0, 1] with four decimal places."""
    return f"{float(value):.4f}"


def signed(value: float | str, digits: int = 4) -> str:
    """A difference, in math mode so that the minus sign is a real minus, with the sign always shown."""
    return f"${float(value):+.{digits}f}$"


def interval(lo: float | str, hi: float | str) -> str:
    return f"[{signed(lo)}, {signed(hi)}]"


def count(value: int | str) -> str:
    """An integer with a thousands separator, e.g. 19,859."""
    return f"{int(value):,}"


def write(name: str, sources: str, column_spec: str, lines: list[str]) -> None:
    """Save one ``tabular``; every line of ``lines`` is a row or a rule."""
    OUT.mkdir(parents=True, exist_ok=True)
    text = "\n".join(
        [
            "% Generated by paper/analysis/tables.py. Do not edit: change the script and run it again.",
            f"% Source: {sources}",
            f"\\begin{{tabular}}{{{column_spec}}}",
            *lines,
            "\\end{tabular}",
            "",
        ]
    )
    (OUT / f"{name}.tex").write_text(text)
    print(f"wrote paper/tables/{name}.tex")


def row(*cells: str) -> str:
    return " & ".join(cells) + r" \\"


# ------------------------------------------------------------------------------ Table I: data


def data_split() -> None:
    counts = json.loads(MANIFEST.read_text())["counts"]
    bins = ("none", "small", "large")
    folds = counts["per_fold"]
    pool = {b: sum(fold[b] for fold in folds) for b in bins}
    if sum(pool.values()) != counts["pool"]:
        raise SystemExit("the folds do not add up to the pool")

    write(
        "data_split",
        "manifests/coco_person_v1.json (counts)",
        "@{}lrrrr@{}",
        [
            r"\toprule",
            r" & & \multicolumn{3}{c}{Person-area bin} \\",
            r"\cmidrule(l){3-5}",
            row("Set", "Images", "None", "Small", "Large"),
            r"\midrule",
            row(
                "COCO \\texttt{train2017}",
                count(counts["train2017_images"]),
                *(count(counts["train2017_bins"][b]) for b in bins),
            ),
            row("Cross-validation pool", count(counts["pool"]), *(count(pool[b]) for b in bins)),
            row("Test (COCO \\texttt{val2017})", count(counts["test"]), *(count(counts["test_bins"][b]) for b in bins)),
            r"\bottomrule",
        ],
    )


# ------------------------------------------------------------------- Table II: learning rates


def lr_label(lr: float) -> str:
    """1e-05 -> $10^{-5}$, 3e-05 -> $3{\\times}10^{-5}$."""
    exponent = int(np.floor(np.log10(lr)))
    mantissa = round(lr / 10**exponent)
    return f"$10^{{{exponent}}}$" if mantissa == 1 else f"${mantissa}{{\\times}}10^{{{exponent}}}$"


def lr_screen() -> None:
    runs = [r for r in read_csv(DATA / "training_runs.csv") if r["stage"] == "screen"]
    lrs = sorted({float(r["lr"]) for r in runs})
    lines = [
        r"\toprule",
        rf" & \multicolumn{{{len(lrs)}}}{{c}}{{Peak learning rate $\eta$}} \\",
        rf"\cmidrule(l){{2-{len(lrs) + 1}}}",
        row("Optimizer", *(lr_label(lr) for lr in lrs)),
        r"\midrule",
    ]
    for arm in ARMS:
        scores = {float(r["lr"]): float(r["best_val_dice"]) for r in runs if r["arm"] == arm}
        best = max(scores.values())
        cells = []
        for lr in lrs:
            if lr not in scores:
                cells.append("--")  # not run: the screen is extended only on the side where the best rate lies
            elif scores[lr] == best:
                cells.append(rf"\textbf{{{score(scores[lr])}}}")
            else:
                cells.append(score(scores[lr]))
        lines.append(row(NAMES[arm], *cells))
    lines.append(r"\bottomrule")
    write("lr_screen", "paper/analysis/data/training_runs.csv (stage screen)", "@{}l" + "c" * len(lrs) + "@{}", lines)


# -------------------------------------------------------------------- Table III: fold by fold


def per_fold() -> None:
    validation = read_csv(REPORT / "cv_validation.csv")
    folds = [r for r in read_csv(REPORT / "per_fold.csv") if r["fold"] != "ensemble"]
    val = {arm: [float(r["best_val_dice"]) for r in validation if r["arm"] == arm] for arm in ARMS}
    test = {arm: [float(r["test/dice_micro"]) for r in folds if r["arm"] == arm] for arm in ARMS}
    lines = [
        r"\toprule",
        r" & \multicolumn{4}{c}{Validation (best)} & \multicolumn{4}{c}{Test} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        row("Fold", *(NAMES[arm] for arm in ARMS), *(NAMES[arm] for arm in ARMS)),
        r"\midrule",
    ]
    for k in range(5):
        mark = r"$^{\dagger}$" if k == 0 else ""  # fold 0's validation score chose the learning rates
        lines.append(row(f"{k}{mark}", *(score(val[arm][k]) for arm in ARMS), *(score(test[arm][k]) for arm in ARMS)))
    lines += [
        r"\midrule",
        row("Mean", *(score(np.mean(val[arm])) for arm in ARMS), *(score(np.mean(test[arm])) for arm in ARMS)),
        row(
            "SD",
            *(score(np.std(val[arm], ddof=1)) for arm in ARMS),
            *(score(np.std(test[arm], ddof=1)) for arm in ARMS),
        ),
        r"\bottomrule",
    ]
    write("per_fold", "reports/coco_person/cv_validation.csv, per_fold.csv", "@{}lcccccccc@{}", lines)


# ------------------------------------------------------------- Table IV: paired differences


def paired_differences() -> None:
    """Test micro Dice, first minus second, per fold: one row per comparison (the primary one, ELO-Celo2's two,
    Quant-ELO-Celo2's two)."""
    primary = {r["fold"]: r["difference"] for r in read_csv(REPORT / "primary.csv")}
    added = {(r["comparison"], r["fold"]): r["difference"] for r in read_csv(REPORT / "added_arms.csv")}
    lines = [
        r"\toprule",
        r" & & \multicolumn{5}{c}{Fold} & & & \\",
        r"\cmidrule(lr){3-7}",
        row("Comparison", "", "0", "1", "2", "3", "4", "Mean", "SD", r"95\% CI of the mean"),
        r"\midrule",
    ]
    for (a, b), label in COMPARISONS:
        column = (
            primary
            if (a, b) == PRIMARY
            else {fold: value for (comparison, fold), value in added.items() if comparison == f"{a} - {b}"}
        )
        lines.append(
            row(
                f"{NAMES[a]} $-$ {NAMES[b]}",
                label,
                *(signed(column[str(k)]) for k in range(5)),
                signed(column["mean"]),
                score(column["sd"]),
                interval(column["ci95_lo"], column["ci95_hi"]),
            )
        )
        if (a, b) in (PRIMARY, ("elo_celo2", "celo2")):
            lines.append(r"\addlinespace")
    lines.append(r"\bottomrule")
    write("paired_differences", "reports/coco_person/primary.csv, added_arms.csv", "@{}llcccccccc@{}", lines)


# --------------------------------------------------------------------- Table V: test metrics


def test_metrics() -> None:
    summary = {(r["arm"], r["metric"]): r for r in read_csv(REPORT / "metrics_summary.csv")}
    ensemble = {r["arm"]: r for r in read_csv(REPORT / "per_fold.csv") if r["fold"] == "ensemble"}
    lines = [
        r"\toprule",
        r" & \multicolumn{4}{c}{Five single models (mean $\pm$ SD)} & \multicolumn{4}{c}{Fold ensemble} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        row("Metric", *(NAMES[arm] for arm in ARMS), *(NAMES[arm] for arm in ARMS)),
        r"\midrule",
    ]
    for title, suffix in (
        ("Micro (pixels pooled over the test set)", "micro"),
        ("Macro (mean of the per-image values)", "mean"),
    ):
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for label, metric in (("Dice", "dice"), ("IoU", "iou"), ("Precision", "precision"), ("Recall", "recall")):
            key = f"test/{metric}_{suffix}"
            lines.append(
                row(
                    rf"\quad {label}",
                    *(f"${score(summary[arm, key]['mean'])} \\pm {score(summary[arm, key]['sd'])}$" for arm in ARMS),
                    *(score(ensemble[arm][key]) for arm in ARMS),
                )
            )
        if suffix == "micro":
            lines.append(r"\addlinespace")
    lines.append(r"\bottomrule")
    write("test_metrics", "reports/coco_person/metrics_summary.csv, per_fold.csv", "@{}lcccccccc@{}", lines)


# --------------------------------------------------------------------- Table VI: convergence


def convergence() -> None:
    names = pair_columns()
    lines = [
        r"\toprule",
        r" & \multicolumn{4}{c}{Mean (SD) over five folds}"
        r" & \multicolumn{4}{c}{Mean difference (folds with the first optimizer ahead)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        row("", *(NAMES[arm] for arm in ARMS), *(NAMES[a] for a, _ in SHOWN_PAIRS)),
        row("Step", *("" for _ in ARMS), *(f"$-$ {NAMES[b]}" for _, b in SHOWN_PAIRS)),
        r"\midrule",
    ]
    for r in read_csv(DERIVED / "convergence.csv"):
        differences = [
            f"{signed(r['diff_mean'])} ({r['folds_celo2_ahead']})"
            if pair == PRIMARY
            else f"{signed(r[f'{names[pair]}_mean'])} ({r[f'folds_{pair[0]}_ahead_of_{pair[1]}']})"
            for pair in SHOWN_PAIRS
        ]
        lines.append(
            row(
                count(r["step"]),
                *(f"{score(r[f'{arm}_mean'])} ({score(r[f'{arm}_sd'])})" for arm in ARMS),
                *differences,
            )
        )
    lines.append(r"\bottomrule")
    write("convergence", "paper/analysis/out/convergence.csv", "@{}rcccccccc@{}", lines)


# -------------------------------------------------------------------------- Table VII: cost


def cost() -> None:
    table = {r["quantity"]: r for r in read_csv(DERIVED / "cost.csv")}

    def cells(quantity: str, digits: int, sd: str | None = None) -> list[str]:
        out = []
        for arm in ARMS:
            value = f"{float(table[quantity][arm]):,.{digits}f}"
            if sd is not None:  # braces around the sign: no space on either side, so four columns fit
                value = f"${value}{{\\pm}}{float(table[sd][arm]):.{digits}f}$"
            out.append(value)
        return out

    lines = [
        r"\toprule",
        row("Quantity", *(NAMES[arm] for arm in ARMS)),
        r"\midrule",
        row("Update (ms)", *cells("optimizer update mean (ms)", 1, sd="optimizer update sd (ms)")),
        row("State (MiB)", *cells("optimizer state (MiB)", 1)),
        row(r"\quad state / param.", *cells("optimizer state / parameters", 2)),
        row("Peak mem. (MiB)", *cells("peak device memory of the update (MiB)", 1)),
        r"\addlinespace",
        row("Run (min)", *cells("run duration mean (min)", 1, sd="run duration sd (min)")),
        row("Runs", *cells("training runs", 0)),
        row("GPU-hours", *cells("all runs (GPU-hours)", 1)),
        r"\bottomrule",
    ]
    write("cost", "paper/analysis/out/cost.csv", "@{}lcccc@{}", lines)


# -------------------------------------------------------------- Tables VIII and IX: strata

GROUPS = (
    ("all", "All"),
    ("person-free", "Without a person"),
    ("with person", "With a person"),
    ("small person", r"\quad small person"),
    ("large person", r"\quad large person"),
)


def strata() -> None:
    """The four ensembles by person-area bin: the values of each optimizer."""
    rows = {(r["group"], r["quantity"]): r for r in read_csv(DERIVED / "strata.csv")}
    lines = [
        r"\toprule",
        r" & & \multicolumn{4}{c}{Micro Dice} & \multicolumn{4}{c}{Mean per-image Dice} \\",
        r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
        row("Test images", "$n$", *(NAMES[arm] for arm in ARMS), *(NAMES[arm] for arm in ARMS)),
        r"\midrule",
    ]
    for group, label in GROUPS:
        # Micro Dice needs person pixels: without any, it is 0 as soon as one pixel is predicted.
        micro = (
            ["--"] * len(ARMS) if group == "person-free" else [score(rows[group, "micro Dice"][arm]) for arm in ARMS]
        )
        per_image = rows[group, "mean per-image Dice"]
        lines.append(row(label, count(per_image["images"]), *micro, *(score(per_image[arm]) for arm in ARMS)))
    lines.append(r"\bottomrule")
    write("strata", "paper/analysis/out/strata.csv", "@{}lrcccccccc@{}", lines)


def strata_differences() -> None:
    """The same breakdown as differences, first minus second, with their paired bootstrap intervals."""
    rows = {(r["group"], r["quantity"]): r for r in read_csv(DERIVED / "strata.csv")}
    names = pair_columns("diff")

    def cells(r: dict) -> list[str]:
        out = []
        for pair in SHOWN_PAIRS:
            name = names[pair]
            lo, hi = ("lo", "hi") if pair == PRIMARY else (f"{name}_lo", f"{name}_hi")
            out.append(f"{signed(r[name])} {interval(r[lo], r[hi])}")
        return out

    lines = [r"\toprule", *pair_header("Test images"), r"\midrule"]
    for title, quantity in (("Micro Dice", "micro Dice"), ("Mean per-image Dice", "mean per-image Dice")):
        lines.append(rf"\multicolumn{{{len(SHOWN_PAIRS) + 1}}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for group, label in GROUPS:
            if (group, quantity) in rows:  # no micro Dice on the images without a person
                lines.append(
                    row(label if label.startswith(r"\quad") else rf"\quad {label}", *cells(rows[group, quantity]))
                )
        if quantity == "micro Dice":
            lines.append(r"\addlinespace")
    lines.append(r"\bottomrule")
    write("strata_differences", "paper/analysis/out/strata.csv", "@{}l" + "l" * len(SHOWN_PAIRS) + "@{}", lines)


def main() -> None:
    data_split()
    lr_screen()
    per_fold()
    paired_differences()
    test_metrics()
    convergence()
    cost()
    strata()
    strata_differences()


if __name__ == "__main__":
    main()

"""Draw the article's Fig. 1 from the tables that ``fetch_mlflow.py`` saved (files only, no MLflow, no GPU).

Run it from the repository root::

    uv run python paper/analysis/figures.py

It writes ``paper/figures/fig1_training.pdf``, a figure as wide as the two columns of an IEEE page
(7.16 in), with three panels that each have one y-axis, for the four optimizers:

(a) the learning-rate screen: the best validation micro Dice on fold 0 at each learning rate;
(b) validation micro Dice after each of the ten validations, mean ± sd over the five fold runs of an arm;
(c) the training loss averaged over the 1,250 steps before each validation, mean ± sd over the same runs,
    drawn at the middle of its window on a logarithmic axis.

Panel (b) shows the same curves as the report's own figure (``reports/coco_person/curves.pdf``). That figure's
second panel draws the loss of every single step, which is too noisy to read at print size, so the article
uses the window means of panel (c) instead. Panels (a) and (c) show protocol quantities (the screen, the
training curves) in a form chosen for the article (decision D37).

How the figure stays readable in print and for colour-blind readers: the four arms differ in colour *and* in
marker shape (circle = Celo2, square = AdamW, triangle = ELO-Celo2, diamond = Quant-ELO-Celo2), the fourth
line is also dashed (its yellow is close to AdamW's orange), text is drawn in ink and never in a series
colour, and the fonts are embedded in the PDF as IEEE requires. The colours and the line styles are the
report's (``segstudy.report.COLORS``, ``LINESTYLES``).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from segstudy.report import COLORS, LINESTYLES

ARMS = ("celo2", "adamw", "elo_celo2", "quant_elo_celo2")
LABELS = {"celo2": "Celo2", "adamw": "AdamW", "elo_celo2": "ELO-Celo2", "quant_elo_celo2": "Quant-ELO-Celo2"}
MARKERS = {"celo2": "o", "adamw": "s", "elo_celo2": "^", "quant_elo_celo2": "D"}
# Where the number of each arm's best screen score is written, in points from its marker. The three learned
# optimizers have their best score at the same learning rate, within 0.009 of each other, so only the highest
# and the lowest of them are labelled there (above, and below to the left, where no line passes); the third
# number is in Table II.
BEST_LABEL = {"celo2": (-15, -13), "adamw": (0, 5), "elo_celo2": (0, 5), "quant_elo_celo2": None}
INK, MUTED, GRID = "#1a1a1a", "#555555", "#dddddd"

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE.parent / "figures"

TEXT_WIDTH_IN = 7.16  # the width of the two columns of an IEEEtran page


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def mean_sd_by_x(rows: list[dict], arm: str, x: str, y: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For one arm: the sorted x values, and the mean and sample sd of y over the five folds at each x."""
    xs = sorted({float(r[x]) for r in rows if r["arm"] == arm})
    values = np.array([[float(r[y]) for r in rows if r["arm"] == arm and float(r[x]) == value] for value in xs])
    if values.shape[1] != 5:
        raise SystemExit(f"{arm}: expected 5 folds per {x}, found {values.shape[1]}")
    return np.array(xs), values.mean(axis=1), values.std(axis=1, ddof=1)


def style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=8, color=INK, loc="left", pad=4)
    ax.set_xlabel(xlabel, fontsize=8, color=INK, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=8, color=INK, labelpad=2)
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=7, length=2, width=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.5)


def line(ax: plt.Axes, arm: str, x: np.ndarray, y: np.ndarray, sd: np.ndarray | None = None) -> None:
    if sd is not None:
        ax.fill_between(x, y - sd, y + sd, color=COLORS[arm], alpha=0.18, linewidth=0)
    ax.plot(
        x,
        y,
        color=COLORS[arm],
        linestyle=LINESTYLES[arm],
        linewidth=1.2,
        marker=MARKERS[arm],
        markersize=3.2,
        markeredgecolor="white",
        markeredgewidth=0.4,
        label=LABELS[arm],
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,  # embed TrueType fonts: IEEE does not accept Type 3 fonts
        }
    )
    runs = read_csv(DATA / "training_runs.csv")
    validation = read_csv(DATA / "validation_history.csv")
    windows = read_csv(DATA / "train_windows.csv")
    for row in windows:  # a window's mean is drawn at the middle of the window
        row["middle"] = str((int(row["first_step"]) + int(row["last_step"])) / 2)

    fig, (ax_lr, ax_val, ax_loss) = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.3))

    # (a) the learning-rate screen on fold 0
    for arm in ARMS:
        screen = sorted(
            ((float(r["lr"]), float(r["best_val_dice"])) for r in runs if r["arm"] == arm and r["stage"] == "screen"),
        )
        lrs, scores = (np.array(column) for column in zip(*screen, strict=True))
        line(ax_lr, arm, lrs, scores)
        best = int(scores.argmax())  # label only the winner of each arm
        if BEST_LABEL[arm] is None:
            continue
        ax_lr.annotate(
            f"{scores[best]:.3f}",
            (lrs[best], scores[best]),
            xytext=BEST_LABEL[arm],
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color=INK,
        )
    ax_lr.set_xscale("log")
    ax_lr.set_ylim(0.62, 0.90)  # the lowest score of the screens is 0.636
    style(ax_lr, "(a) Learning-rate screen, fold 0", "peak learning rate", "best validation micro Dice")

    # (b) validation micro Dice after each validation
    for arm in ARMS:
        steps, mean, sd = mean_sd_by_x(validation, arm, "step", "val_dice_micro")
        line(ax_val, arm, steps, mean, sd)
    style(ax_val, "(b) Validation micro Dice", "optimizer step", "validation micro Dice")

    # (c) training loss, mean of each 1,250-step window
    for arm in ARMS:
        steps, mean, sd = mean_sd_by_x(windows, arm, "middle", "loss")
        line(ax_loss, arm, steps, mean, sd)
    ax_loss.set_yscale("log")
    ax_loss.set_ylim(0.18, 1.3)
    ax_loss.set_yticks([0.2, 0.3, 0.5, 1.0])
    ax_loss.set_yticks([], minor=True)
    ax_loss.get_yaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    style(ax_loss, "(c) Training loss, 1,250-step means", "optimizer step", "Dice + BCE loss (log scale)")

    for ax in (ax_val, ax_loss):
        ax.set_xlim(0, 13_000)
        ax.set_xticks([0, 2_500, 5_000, 7_500, 10_000, 12_500])
        ax.get_xaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0")
        )

    handles, labels = ax_val.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8, handlelength=2.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.2)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig1_training.pdf")
    plt.close(fig)
    print(f"wrote {(OUT / 'fig1_training.pdf').relative_to(HERE.parents[1])}")


if __name__ == "__main__":
    main()

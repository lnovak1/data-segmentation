"""Figure comparing two finished runs, from their records alone.

Top row, per epoch: validation micro Dice (the checkpoint-selection metric, best epoch marked), training loss
and validation loss. Bottom row: the best checkpoint's validation and test scores, and the paired bootstrap of
the Dice difference A - B from ``compare_runs.paired_bootstrap`` (95% interval over images; seed noise is not
in it). Writes ``<out>.png`` (200 dpi) and ``<out>.pdf``.

Usage, from playground/:
    .venv/Scripts/python.exe -I analysis/plot_comparison.py runs/celo2/lr0.0001_seed0 \\
        runs/adamw/lr0.0001_seed0 results/figures/first_comparison
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_runs import N_RESAMPLES, paired_bootstrap  # noqa: E402

# Reference palette (dataviz skill, light mode): slots 1 and 2 pass every pair check on this surface.
SURFACE, INK, INK_2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ("#2a78d6", "#eb6834")
NAMES = {"celo2": "Celo2", "adamw": "AdamW"}


def load(run_dir: Path) -> dict:
    with (run_dir / "epochs.csv").open(newline="") as f:
        epochs = list(csv.DictReader(f))
    done = json.loads((run_dir / "DONE.json").read_text())
    return {"name": NAMES.get(done["arm"], done["arm"]), "done": done,
            "epoch": [int(r["epoch"]) for r in epochs],
            **{k: [float(r[k]) for r in epochs] for k in ("val_dice_micro", "train_loss", "val_loss")}}


def style(ax, title: str, ylabel: str | None = None, xlabel: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8, length=0, pad=4)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=8)


def main(a_dir: Path, b_dir: Path, out: Path) -> None:
    runs = [load(a_dir), load(b_dir)]
    boot = paired_bootstrap(a_dir, b_dir)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "lines.solid_capstyle": "round",
                         "lines.solid_joinstyle": "round", "axes.unicode_minus": True})
    fig = plt.figure(figsize=(10, 6.6), facecolor=SURFACE)
    # Axes placed by hand: the bottom panels need room on their left for their row labels.
    curves = [fig.add_axes((left, 0.52, 0.25, 0.31)) for left in (0.07, 0.395, 0.72)]
    scores, diffs = fig.add_axes((0.235, 0.09, 0.27, 0.30)), fig.add_axes((0.715, 0.09, 0.255, 0.30))

    # Top row: per-epoch curves.
    panels = (("val_dice_micro", "Validation Dice (pooled pixels)", False),
              ("train_loss", "Training loss (BCE + Dice)", True), ("val_loss", "Validation loss", True))
    for ax, (key, title, log) in zip(curves, panels):
        style(ax, title, xlabel="Epoch")
        for run, color in zip(runs, SERIES):
            ax.plot(run["epoch"], run[key], color=color, linewidth=2, label=run["name"])
        if log:
            ax.set_yscale("log")
            ticks = [0.2, 0.3, 0.5, 1.0]
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
        ax.set_xlim(0, max(runs[0]["epoch"]) + 1)
    for run, color in zip(runs, SERIES):
        e = run["done"]["best_epoch"]
        curves[0].scatter([e], [run["val_dice_micro"][e - 1]], s=40, color=color, edgecolors=SURFACE,
                          linewidths=2, zorder=3)
    curves[0].annotate(f"best checkpoint\n(epoch {runs[0]['done']['best_epoch']})",
                       (runs[0]["done"]["best_epoch"], runs[0]["val_dice_micro"][runs[0]["done"]["best_epoch"] - 1]),
                       xytext=(-6, -38), textcoords="offset points", ha="right", fontsize=7.5, color=INK_2,
                       arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})

    # Bottom left: the best checkpoint's scores, one row per split and metric.
    rows = []
    for split, label in (("val", "Val"), ("test", "Test")):
        for key, metric in (("micro", "Dice, pooled pixels"), ("mean", "Dice, mean per image")):
            rows.append((f"{label}  {metric}", [r["done"][split]["pixel"][key]["dice"] for r in runs]))
        rows.append((f"{label}  lesion F1, IoU ≥ 0.3", [r["done"][split]["lesion"]["iou0.3"]["f1"] for r in runs]))
    style(scores, "Best checkpoint: scores", xlabel="Score (higher is better)")
    y = list(range(len(rows)))[::-1]
    for yy, (_, values) in zip(y, rows):
        scores.plot(values, [yy, yy], color=GRID, linewidth=2, zorder=1)
        for v, color in zip(values, SERIES):
            scores.scatter([v], [yy], s=48, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
    scores.set_yticks(y, [label for label, _ in rows])
    scores.grid(False, axis="y")
    scores.set_xlim(0.69, 0.80)
    scores.set_ylim(-0.6, len(rows) - 0.4)
    scores.axhline(2.5, color=GRID, linewidth=0.8)

    # Bottom right: the paired bootstrap of the difference.
    a_name, b_name = runs[0]["name"], runs[1]["name"]
    style(diffs, f"{a_name} − {b_name}, 95% interval over images", xlabel="Difference in Dice")
    y = list(range(len(boot)))[::-1]
    diffs.axvline(0, color=BASELINE, linewidth=1, zorder=1)
    for yy, r in zip(y, boot):
        diffs.plot([r["lo"], r["hi"]], [yy, yy], color=INK_2, linewidth=2, zorder=2)
        diffs.scatter([r["diff"]], [yy], s=40, color=INK, edgecolors=SURFACE, linewidths=2, zorder=3)
        diffs.annotate(f"{r['diff']:+.4f}", (r["hi"], yy), xytext=(6, 0), textcoords="offset points",
                       va="center", fontsize=7.5, color=INK_2)
    labels = {"micro dice": "Dice, pooled pixels", "mean dice": "Dice, mean per image"}
    diffs.set_yticks(y, [f"{r['split'].capitalize()}  {labels[r['metric']]}" for r in boot])
    diffs.grid(False, axis="y")
    lim = max(max(abs(r["lo"]), abs(r["hi"])) for r in boot) * 1.45
    diffs.set_xlim(-lim, lim)
    diffs.set_ylim(-0.9, len(boot) - 0.4)
    diffs.axhline(1.5, color=GRID, linewidth=0.8)
    diffs.text(0.98, 0.02, f"{a_name} better →", transform=diffs.transAxes, ha="right", fontsize=7.5, color=MUTED)
    diffs.text(0.02, 0.02, f"← {b_name} better", transform=diffs.transAxes, ha="left", fontsize=7.5, color=MUTED)

    d = runs[0]["done"]
    lr = f"{d['lr']:.0e}".replace("e-0", "e-")  # 1e-4, not 0.0001
    fig.suptitle(f"{a_name} vs {b_name}: LR {lr}, weight decay {d['weight_decay']:g}, seed {d['seed']}, "
                 f"{d['epochs']} epochs", x=0.07, y=0.975, ha="left", fontsize=12, color=INK)
    fig.text(0.07, 0.925, f"ResNet18-UNet on CariesXrays; val {d['val']['n_images']} images, "
             f"test {d['test']['n_images']}; bootstrap {N_RESAMPLES:,} resamples. One seed: seed noise not shown.",
             ha="left", fontsize=8.5, color=INK_2)
    handles = [plt.Line2D([], [], color=c, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                          markeredgewidth=1.5, label=r["name"]) for r, c in zip(runs, SERIES)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.99), ncol=2, frameon=False,
               fontsize=9, labelcolor=INK, handlelength=1.8)

    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)
    print(f"wrote {out.with_suffix('.png')} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

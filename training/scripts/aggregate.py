"""Build every table and figure of the article from the saved files (run from the repository root).

    python training/scripts/aggregate.py --results results --runs runs --gates gates --out results/report

Writes CSV tables, PNG figures (300 dpi, print-ready) and ``report.md``, which lists every
table with the file it was computed from (the evidence register of spec 2026-10-17 §10).
Nothing is retrained or re-evaluated.

Figure conventions: each arm keeps one colour and one marker in every figure (colour follows
the arm, never its rank); colours are the validated categorical palette in fixed order, and
markers give a second, colour-independent encoding for print and colour-vision deficiency.
One y-axis per panel; legends on every multi-series panel; recessive grids.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dentseg.analysis import (PAIRS, bootstrap_diff_ci, cost_table, final_rows, final_table,  # noqa: E402
                              flatness_table,
                              hardware_table, paired_tests, per_image_counts, read_csv, sensitivity_table)
from dentseg.gates.quantum.fourier import FourierGate, load_coefficients  # noqa: E402

ARM_ORDER = ["adamw", "celo2", "celo2_q2", "celo2_q3", "celo2_mlp", "celo2_qibm"]
ARM_LABEL = {"adamw": "AdamW", "celo2": "Celo2", "celo2_q2": "Celo2 + Q (2 qubits)",
             "celo2_q3": "Celo2 + Q (3 qubits)", "celo2_mlp": "Celo2 + MLP (control)",
             "celo2_qibm": "Celo2 + Q (IBM hardware)"}
# Validated categorical palette (light surface), slots 1–6 in fixed order.
ARM_COLOR = dict(zip(ARM_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
ARM_MARKER = dict(zip(ARM_ORDER, ["o", "s", "^", "v", "D", "P"]))
INK, INK_2, GRID = "#1f1f1e", "#5d5c55", "#e4e3dc"
ORDINAL = ["#86b6ef", "#2a78d6", "#104281"]  # 0 % / 50 % / 100 % of training
LAYER_GROUPS = ("encoder", "decoder", "segmentation_head")


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(which="both", colors=INK_2)


def outside_legend(ax) -> None:
    """Legend to the right of the plot, so it never covers data."""
    ax.legend(frameon=False, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0]) if rows else ["empty"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def arms_in(rows, key="arm") -> list[str]:
    present = {r[key] for r in rows}
    return [a for a in ARM_ORDER if a in present] + sorted(present - set(ARM_ORDER))


def fig_sensitivity(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for arm in arms_in(rows):
        pts = sorted((r["lr"], r["best_val_dice"]) for r in rows if r["arm"] == arm)
        ax.plot(*zip(*pts), color=ARM_COLOR.get(arm, INK), marker=ARM_MARKER.get(arm, "o"), linewidth=2,
                markersize=7, label=ARM_LABEL.get(arm, arm))
    ax.set_xscale("log")
    style(ax, "learning rate (log scale)", "best validation Dice (screen)")
    outside_legend(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_learning_curves(test_rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    by = defaultdict(list)
    for r in test_rows:
        path = Path(r["run_dir"]) / "epochs.csv"
        if path.exists():
            by[r["optimizer"]].append([float(e["val_dice"]) for e in read_csv(path)])
    for arm in [a for a in ARM_ORDER if a in by] + sorted(set(by) - set(ARM_ORDER)):
        n = min(len(c) for c in by[arm])
        curves = np.array([c[:n] for c in by[arm]])
        mean, std = curves.mean(0), curves.std(0)
        x = np.arange(1, n + 1)
        color = ARM_COLOR.get(arm, INK)
        ax.plot(x, mean, color=color, linewidth=2, marker=ARM_MARKER.get(arm, "o"), markevery=max(1, n // 8),
                markersize=7, label=ARM_LABEL.get(arm, arm))
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    style(ax, "epoch", "validation Dice (mean ± std over seeds)")
    outside_legend(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_cost(rows: list[dict], out: Path) -> None:
    arms = arms_in(rows)
    vals = [next(r["opt_step_ms_median"] for r in rows if r["arm"] == a) for a in arms]
    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(arms) + 1.2))
    y = np.arange(len(arms))
    ax.barh(y, vals, color=[ARM_COLOR.get(a, INK) for a in arms], height=0.6, edgecolor="white", linewidth=2)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f"  {v:.1f} ms", va="center", color=INK)
    ax.set_xlim(0, max(vals + [1e-9]) * 1.25)  # room for the value labels
    ax.set_yticks(y, [ARM_LABEL.get(a, a) for a in arms])
    ax.invert_yaxis()
    style(ax, "median optimizer step time (ms)", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_gate_histograms(test_rows: list[dict], out: Path) -> None:
    by_arm = defaultdict(lambda: defaultdict(lambda: np.zeros(40)))
    for r in test_rows:
        path = Path(r["run_dir"]) / "gate_hist.npz"
        if not path.exists():
            continue
        with np.load(path) as data:
            for key in data.files:
                tag, name = key.split("__", 1)
                group = next((g for g in LAYER_GROUPS if name.startswith(g)), "other")
                by_arm[r["optimizer"]][(tag, group)] += data[key]
    arms = [a for a in ARM_ORDER if a in by_arm] or ["none"]
    fig, axes = plt.subplots(len(arms), len(LAYER_GROUPS), figsize=(9, 2.4 * len(arms)), squeeze=False,
                             sharex=True)
    centers = (np.arange(40) + 0.5) * 2 / 40
    for i, arm in enumerate(arms):
        for j, group in enumerate(LAYER_GROUPS):
            ax = axes[i][j]
            drawn = False
            for tag, color, label in zip(("f000", "f050", "f100"), ORDINAL, ("start", "50 %", "end")):
                h = by_arm[arm].get((tag, group)) if arm in by_arm else None
                if h is not None and h.sum() > 0:
                    ax.plot(centers, h / h.sum(), color=color, linewidth=2, label=label)
                    drawn = True
            if not drawn:
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center", color=INK_2)
                ax.set_yticks([])
            style(ax, "gate weight s" if i == len(arms) - 1 else "", "fraction" if j == 0 else "")
            ax.set_title(f"{ARM_LABEL.get(arm, arm)} — {group}", fontsize=8, color=INK)
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_hardware_vs_sim(hw_dirs: list[Path], gates: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, max(1, len(hw_dirs)), figsize=(4 * max(1, len(hw_dirs)), 4), squeeze=False)
    for ax, d in zip(axes[0], hw_dirs):
        grid = torch.from_numpy(np.load(d / "grid.npy"))
        z_hw = np.load(d / "z_hw.npy")
        sim_path = gates / d.name / "fourier_sim.json"
        if sim_path.exists():
            z_ref, ref_label = FourierGate(load_coefficients(sim_path)[0])(grid).numpy(), "simulator ⟨Z₀⟩"
        else:
            z_ref, ref_label = FourierGate(load_coefficients(d / "fourier_hw.json")[0])(grid).numpy(), \
                "hardware Fourier fit ⟨Z₀⟩"
        color = ARM_COLOR.get(d.name, INK)
        ax.plot([-1, 1], [-1, 1], color=INK_2, linewidth=1, linestyle="--", label="y = x")
        ax.scatter(z_ref, z_hw, s=14, color=color, edgecolor="white", linewidth=0.5, label=ARM_LABEL.get(d.name, d.name))
        style(ax, ref_label, "hardware ⟨Z₀⟩ (TREX)")
        ax.set_aspect("equal")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_pretrain(gates: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for arm in ARM_ORDER:
        path = gates / arm / "pretrain_log.csv"
        if not path.exists():
            continue
        rows = read_csv(path)
        loss = np.array([float(r["loss"]) for r in rows])
        k = max(1, min(50, len(loss) // 10))
        smooth = np.convolve(loss, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(smooth)) + k - 1, smooth, color=ARM_COLOR[arm], linewidth=2,
                label=ARM_LABEL[arm])
    style(ax, "pre-training step (episodes concatenated)", "training loss (moving average)")
    outside_legend(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def md_table(rows: list[dict], max_rows: int = 30) -> str:
    if not rows:
        return "_(no rows)_\n"
    cols = list(rows[0])
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) and not math.isnan(v) else ("—" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows[:max_rows]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--gates", type=Path, default=Path("gates"))
    parser.add_argument("--out", type=Path, default=Path("results/report"))
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    index = read_csv(args.results / "index.csv") if (args.results / "index.csv").exists() else []
    tests = final_rows(read_csv(args.results / "test_index.csv")) if (args.results / "test_index.csv").exists() else []
    run_dirs = [Path(r["run_dir"]) for r in tests]
    hw_dirs = sorted(d for d in (args.results / "quantum_hw").glob("*") if (d / "fourier_hw.json").exists()
                     and not d.name.endswith("-dryrun")) if (args.results / "quantum_hw").exists() else []

    tables = {
        "final_test.csv": (final_table(tests), "results/test_index.csv"),
        "paired_tests.csv": ([row for m in ("box_dice_micro", "expert_dice_micro", "ap_iou30_box")
                              for row in paired_tests(tests, m)], "results/test_index.csv"),
        "sensitivity.csv": (sensitivity_table(index), "results/index.csv (stage = screen)"),
        "cost.csv": (cost_table(run_dirs) if run_dirs else [], "runs/final/**/steps.csv, system.csv"),
        "flatness.csv": (flatness_table(run_dirs) if run_dirs else [], "runs/final/**/flatness.json"),
        "hardware.csv": (hardware_table(hw_dirs), "results/quantum_hw/<arm>/"),
    }
    by_arm_runs = defaultdict(list)
    for r in tests:
        by_arm_runs[r["optimizer"]].append(Path(r["run_dir"]))
    boot = []
    for label_set in ("box", "expert"):
        for a, b in PAIRS:
            if a in by_arm_runs and b in by_arm_runs:
                ca, cb = per_image_counts(by_arm_runs[a], label_set), per_image_counts(by_arm_runs[b], label_set)
                common = sorted(set(ca) & set(cb))
                if common:
                    lo, hi = bootstrap_diff_ci([ca[i] for i in common], [cb[i] for i in common])
                    boot.append({"label_set": label_set, "a": a, "b": b, "n_images": len(common),
                                 "ci95_low": lo, "ci95_high": hi})
    tables["bootstrap_ci.csv"] = (boot, "runs/final/**/test_per_image.csv")
    for name, (rows, _) in tables.items():
        write_csv(out / name, rows)

    fig_sensitivity(tables["sensitivity.csv"][0], out / "sensitivity.png")
    fig_learning_curves(tests, out / "learning_curves.png")
    fig_cost(tables["cost.csv"][0] or [{"arm": "none", "opt_step_ms_median": 0.0}], out / "cost.png")
    fig_gate_histograms(tests, out / "gate_histograms.png")
    fig_hardware_vs_sim(hw_dirs, args.gates, out / "hardware_vs_sim.png")
    fig_pretrain(args.gates, out / "pretrain_curves.png")

    budget = json.loads((args.results / "budget_log.json").read_text()) if (args.results / "budget_log.json").exists() \
        else []
    lines = ["# Study report", "", "Every table below is recomputed from the files named under it; "
             "figures are in this folder (300 dpi).", ""]
    for name, (rows, source) in tables.items():
        lines += [f"## {name}", "", f"Source: `{source}`", "", md_table(rows)]
    lines += ["## Budget decisions", "", "Source: `results/budget_log.json`", "",
              "\n".join(f"- {e.get('at', '')} {e['event']}: cuts {e['plan'].get('cuts', [])}" for e in budget) or "_none_",
              ""]
    (out / "report.md").write_text("\n".join(lines))
    print(f"report written to {out / 'report.md'}")


if __name__ == "__main__":
    main()

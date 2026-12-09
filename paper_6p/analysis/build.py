"""Write everything the six-page article reads from files: its table, its two figures and its references.

Run it from the repository root, after the full article's own scripts (``paper/analysis/``)::

    uv run python paper_6p/analysis/build.py

The six-page article (``paper_6p/main.tex``) is a short version of the full one (``paper/main.tex``) and
reports the same study, so nothing is computed again here. This script reads the same result files, with the
functions of the full article's scripts, and lays the numbers out for six pages:

========================  ===============================================================  ==============
File written              What it is                                                       In the full article
========================  ===============================================================  ==============
tables/summary.tex        one row per optimizer (five): selected learning rate, test       parts of Tables II,
                          micro and macro Dice of the five models, micro Dice of the fold  IV, V and VII
                          ensemble, the paired differences with their intervals, run time
figures/fig_circuit.pdf   one round of the quantum layer, drawn from the list of gates     Fig. 1 (with a
                          the simulator runs (``tools/draw_quant_circuit.py``)             legend; here the
                                                                                           caption explains)
figures/fig_training.pdf  training loss and validation micro Dice by step, at the         Fig. 2, panels (a)
                          width of one column                                              and (b)
refs.bib                  the entries of ``paper/refs.bib`` that ``main.tex`` cites,       refs.bib
                          copied without change (they were checked against their sources)
========================  ===============================================================  ==============

In the table the optimizers are ordered as the text introduces them (AdamW first, as the baseline), and each
paired difference stands in the row of its first optimizer: against AdamW in one column, and against the
optimizer it was derived from in the next (ELO-Celo2 from Celo2, the two quantum-layer variants from ELO-Celo2).
The comparisons carry no mark of when each was fixed (the author, 2026-12-08, D62): the article compares the
tests as one study. The order in which they were decided is in ``docs/decisions.md``.

The fifth optimizer, Quant-Amp-ELO-Celo2 (D54 to D58), is in the short article only. The full article's scripts
know four optimizers, so this script adds the fifth's name, label and marker to theirs.

After this script, compile the article and run ``check_numbers.py`` (see ``paper_6p/README.md``).
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent  # paper_6p/
REPO = SHORT.parent
FULL = REPO / "paper"  # the full article: its scripts and its checked references

COLUMN_WIDTH_IN = 3.5  # one column of an IEEEtran page
TEXT_WIDTH_IN = 7.16  # its two columns

FIFTH = "quant_amp_elo_celo2"  # the second quantum-layer variant (D54), not in the full article
ORDER = ("adamw", "celo2", "elo_celo2", "quant_elo_celo2", FIFTH)  # the order of the rows
# The optimizer each learned one was derived from.
PREDECESSOR = {"elo_celo2": "celo2", "quant_elo_celo2": "elo_celo2", FIFTH: "elo_celo2"}


def load(path: Path, name: str) -> ModuleType:
    """Import a script of the repository by its path (the scripts are not a package)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


full_tables = load(FULL / "analysis" / "tables.py", "full_tables")
full_figures = load(FULL / "analysis" / "figures.py", "full_figures")
circuit_tool = load(REPO / "tools" / "draw_quant_circuit.py", "circuit_tool")

# The full article's scripts know four optimizers; the short one adds the fifth (its colour and line style
# come from segstudy.report, as for the others).
NAMES = full_tables.NAMES | {FIFTH: "QA-ELO-Celo2"}
LABELS = full_figures.LABELS | {FIFTH: "Quant-Amp-ELO-Celo2"}
full_figures.LABELS, full_figures.MARKERS = LABELS, full_figures.MARKERS | {FIFTH: "v"}
FIGURE_ARMS = (*full_figures.ARMS, FIFTH)


# ------------------------------------------------------------------------------------------------ table


def differences() -> dict[tuple[str, str], dict[str, str]]:
    """Test micro Dice, first optimizer minus second: the summary rows of the report, by pair."""
    read, report = full_tables.read_csv, full_tables.REPORT
    out = {full_tables.PRIMARY: {r["fold"]: r["difference"] for r in read(report / "primary.csv")}}
    for r in read(report / "added_arms.csv"):
        first, second = r["comparison"].split(" - ")
        out.setdefault((first, second), {})[r["fold"]] = r["difference"]
    return out


def difference_cell(pair: tuple[str, str], table: dict) -> str:
    d = table[pair]
    return f"{full_tables.signed(d['mean'])} {full_tables.interval(d['ci95_lo'], d['ci95_hi'])}"


def summary_text() -> str:
    """The table as LaTeX (``check_numbers.py`` compares it with the file in ``tables/``)."""
    read, score, row = full_tables.read_csv, full_tables.score, full_tables.row
    summary = {(r["arm"], r["metric"]): r for r in read(full_tables.REPORT / "metrics_summary.csv")}
    ensemble = {r["arm"]: r for r in read(full_tables.REPORT / "per_fold.csv") if r["fold"] == "ensemble"}
    cost = {r["quantity"]: r for r in read(full_tables.DERIVED / "cost.csv")}
    runs = read(full_tables.DATA / "training_runs.csv")
    table = differences()

    # The circuits of the two quantum-layer variants are simulated: their run time and their memory measure the
    # simulation, not the cost of a circuit, so the table gives neither (the author, 2026-12-08, D62).
    simulated = ("quant_elo_celo2", FIFTH)

    def minutes_of(arm: str) -> str:
        return "--" if arm in simulated else f"{float(cost['run duration mean (min)'][arm]):.1f}"

    def memory_of(arm: str) -> tuple[str, str]:
        """The optimizer state and the peak device memory of the benchmark of one update (``cost.csv``)."""
        state, peak = cost["optimizer state (MiB)"], cost["peak device memory of the update (MiB)"]
        if arm in simulated:
            return "--", "--"
        return f"{float(state[arm]):.0f}", f"{float(peak[arm]):,.0f}"

    def mean_sd(arm: str, metric: str) -> str:
        return f"${score(summary[arm, metric]['mean'])} \\pm {score(summary[arm, metric]['sd'])}$"

    lines = [
        r"\toprule",
        r" & & Five models & Ensemble"
        r" & \multicolumn{2}{c}{Paired difference in micro Dice: mean [95\% CI]} & Run"
        r" & \multicolumn{2}{c}{Memory (MiB)} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){8-9}",
        row(
            "Optimizer",
            r"$\eta$",
            "micro Dice",
            "micro Dice",
            "from AdamW",
            "from its predecessor",
            "(min)",
            "state",
            "peak",
        ),
        r"\midrule",
    ]
    for arm in ORDER:
        rates = {float(r["lr"]) for r in runs if r["arm"] == arm and r["stage"] == "cv"}
        if len(rates) != 1:
            raise SystemExit(f"{arm}: the cross-validation runs do not share one learning rate ({sorted(rates)})")
        if arm == "adamw":
            from_adamw = from_predecessor = "--"
        else:
            from_adamw = difference_cell((arm, "adamw"), table)
            from_predecessor = "--"
            if arm in PREDECESSOR:
                from_predecessor = difference_cell((arm, PREDECESSOR[arm]), table)
        lines.append(
            row(
                NAMES[arm],
                full_tables.lr_label(rates.pop()),
                mean_sd(arm, "test/dice_micro"),
                score(ensemble[arm]["test/dice_micro"]),
                from_adamw,
                from_predecessor,
                minutes_of(arm),
                *memory_of(arm),
            )
        )
    lines.append(r"\bottomrule")
    return "\n".join(
        [
            "% Generated by paper_6p/analysis/build.py. Do not edit: change the script and run it again.",
            "% Source: reports/coco_person/metrics_summary.csv, per_fold.csv, primary.csv, added_arms.csv;",
            "%         paper/analysis/data/training_runs.csv; paper/analysis/out/cost.csv",
            r"\begin{tabular}{@{}lcccccccc@{}}",
            *lines,
            r"\end{tabular}",
            "",
        ]
    )


def summary_table() -> None:
    (SHORT / "tables").mkdir(exist_ok=True)
    (SHORT / "tables" / "summary.tex").write_text(summary_text())
    print("wrote paper_6p/tables/summary.tex")


# ---------------------------------------------------------------------------------------------- figures

TIMES = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,  # embed TrueType fonts: IEEE does not accept Type 3 fonts
}


# IEEE asks for figure text of about 9 to 10 pt; 8 pt, the size of IEEEtran's captions, is the smallest used.
FIGURE_PT = 8.0


def training_figure() -> None:
    """The training loss and the validation score along training, at the width of one column.

    These are the two plots the Celo2 and ELO papers use to compare optimizers: a loss and the task's accuracy
    metric against the training step, one line per optimizer (here the mean of the five folds, without bands,
    which overlap at this size; the spread over folds is in Table I). The learning-rate screen is in the text.
    """
    f = full_figures
    validation = f.read_csv(f.DATA / "validation_history.csv")
    windows = f.read_csv(f.DATA / "train_windows.csv")
    for row in windows:  # a window's loss is drawn at the middle of its steps
        row["middle"] = str((float(row["first_step"]) + float(row["last_step"])) / 2)
    with plt.rc_context(TIMES):
        fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(COLUMN_WIDTH_IN, 1.9))
        for arm in FIGURE_ARMS:
            steps, mean, _ = f.mean_sd_by_x(windows, arm, "middle", "loss")
            f.line(ax_loss, arm, steps, mean)
            steps, mean, _ = f.mean_sd_by_x(validation, arm, "step", "val_dice_micro")
            f.line(ax_val, arm, steps, mean)
        ax_loss.set_yscale("log")
        ax_loss.set_ylim(0.18, 1.15)
        ax_loss.set_yticks([0.2, 0.3, 0.5, 1.0])
        ax_loss.set_yticks([], minor=True)
        ax_loss.get_yaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        f.style(ax_loss, "(a) Training loss", "optimizer step", "")
        ax_val.set_ylim(0.785, 0.88)  # the lowest mean is AdamW's first validation, 0.789
        ax_val.set_yticks([0.80, 0.82, 0.84, 0.86, 0.88])
        f.style(ax_val, "(b) Validation micro Dice", "optimizer step", "")
        for ax in (ax_loss, ax_val):  # every text at FIGURE_PT in print: the figure is included at its own width
            ax.set_xlim(0, 13_000)
            ax.set_xticks([0, 5_000, 10_000])
            ax.get_xaxis().set_major_formatter(
                matplotlib.ticker.FuncFormatter(lambda value, _: f"{value / 1000:g}k" if value else "0")
            )
            ax.title.set_fontsize(FIGURE_PT)
            ax.xaxis.label.set_fontsize(FIGURE_PT)
            ax.yaxis.label.set_fontsize(FIGURE_PT)
            ax.tick_params(labelsize=FIGURE_PT)
        handles, labels = ax_val.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=FIGURE_PT, handlelength=1.5,
            columnspacing=0.7, handletextpad=0.3, borderaxespad=0.1,
        )  # fmt: skip
        fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=0.6, pad=0.3)
        (SHORT / "figures").mkdir(exist_ok=True)
        fig.savefig(SHORT / "figures" / "fig_training.pdf")
        plt.close(fig)
    print("wrote paper_6p/figures/fig_training.pdf")


# The circuit figure is drawn at its print size: the axes are in points (1/72 in), the figure is as wide as the
# two columns and is included at that width, so every text is CIRCUIT_PT in print.
CIRCUIT_PT = FIGURE_PT
CIRCUIT_H_PT = 112.0  # the figure's height in points
WIRE_Y = (90.0, 72.0, 54.0, 36.0)  # y of qubits 0…3
BOX_H = 13.0
BOX_W = {"encode": 17.0, "train": 17.0, "hadamard": 13.0}
STEP = {"rotation": 22.0, "cnot": 9.0}  # distance between columns
CNOT_R = 4.2


def _cnot_mark(ax, x: float, y_control: float, y_target: float) -> None:
    t = circuit_tool
    ax.plot([x, x], [y_control, y_target], color=t.INK, lw=0.8, zorder=2)
    ax.add_patch(t.Circle((x, y_control), 1.6, fc=t.INK, ec=t.INK, zorder=4))
    ax.add_patch(t.Circle((x, y_target), CNOT_R, fc="white", ec=t.INK, lw=0.8, zorder=4))
    ax.plot([x - CNOT_R, x + CNOT_R], [y_target, y_target], color=t.INK, lw=0.8, zorder=5)
    ax.plot([x, x], [y_target - CNOT_R, y_target + CNOT_R], color=t.INK, lw=0.8, zorder=5)


def _gate_columns(gates: list[tuple[str, tuple[int, ...], str]], x0: float) -> list[float]:
    """The x of each gate: one-qubit gates of one kind on different qubits share a column, every CNOT has its
    own narrow column."""
    xs, x, previous, used = [], x0, None, set()
    for kind, qubits, _ in gates:
        if previous is not None:
            if kind == "cnot":
                x += STEP["cnot"] if previous == "cnot" else STEP["rotation"] * 0.75
                used = set()
            elif kind != previous or used & set(qubits):
                x += STEP["rotation"] * (1.0 if previous != "cnot" else 0.75) + (6.0 if previous == "cnot" else 0)
                used = set()
        used |= set(qubits)
        xs.append(x)
        previous = kind
    return xs


def _draw_wires_and_gates(ax, gates, x0: float, wire_start: float, readout: list[tuple[int, str]]) -> float:
    """Wires, gates and the read-out written on the qubit each value starts on; returns the end of the wires."""
    t = circuit_tool
    xs = _gate_columns(gates, x0)
    wire_end = xs[-1] + 9.0
    font = {"fontsize": CIRCUIT_PT, "color": t.INK}
    for q, y in enumerate(WIRE_Y):
        ax.plot([wire_start, wire_end], [y, y], color=t.INK, lw=0.8, zorder=1)
        ax.text(wire_start - 2.0, y, rf"$q_{q}$", ha="right", va="center", **font)
    fills = {"encode": (t.ENC, t.ENC_EDGE), "train": (t.VAR, t.VAR_EDGE), "hadamard": (t.CLS, t.CLS_EDGE)}
    for (kind, qubits, label), x in zip(gates, xs, strict=True):
        if kind == "cnot":
            _cnot_mark(ax, x, WIRE_Y[qubits[0]], WIRE_Y[qubits[1]])
            continue
        fill, edge = fills[kind]
        w, y = BOX_W[kind], WIRE_Y[qubits[0]]
        ax.add_patch(t.Rectangle((x - w / 2, y - BOX_H / 2), w, BOX_H, fc=fill, ec=edge, lw=0.8, zorder=3))
        ax.text(x, y, label, ha="center", va="center", zorder=4, **font)
    for q, text, column in readout:
        ax.text(wire_end + 3.0 + 22.0 * column, WIRE_Y[q], text, ha="left", va="center", **font)
    return wire_end


def _readout(singles: list[int], pairs: list[tuple[int, int]]) -> list[tuple[int, str, int]]:
    """The eight read-out values, each on the line of the qubit it starts on: ⟨Z_q⟩ first, the pair second."""
    return [(q, rf"$\langle Z_{q}\rangle$", 0) for q in singles] + [
        (a, rf"$\langle Z_{a}Z_{b}\rangle$", 1) for a, b in pairs
    ]


def circuit_figure() -> None:
    """Fig. 1: (a) one round of Quant-ELO-Celo2's layer, (b) Quant-Amp-ELO-Celo2's layer, side by side.

    Neither panel is placed by hand. (a) walks ``quantlo.layer.gate_sequence()`` through the tool's
    ``round_layout``, the list the simulator of Quant-ELO-Celo2 walks; (b) walks the operations and
    measurements of the tape PennyLane builds from ``quantamp.layer.circuit``, the QNode the fifth arm ran.
    """
    import jax.numpy as jnp
    import pennylane as qml

    import quantamp.layer as amp

    t = circuit_tool
    font = {"fontsize": CIRCUIT_PT, "color": t.INK}
    width_pt = TEXT_WIDTH_IN * 72
    with plt.rc_context(TIMES | {"ps.fonttype": 42}):
        figure = plt.figure(figsize=(TEXT_WIDTH_IN, CIRCUIT_H_PT / 72))
        ax = figure.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_xlim(0, width_pt)
        ax.set_ylim(0, CIRCUIT_H_PT)
        ax.axis("off")

        # (a) one round of Quant-ELO-Celo2: R_Y by an encoded input a_j, R_Y by a trainable θ_j, CNOTs.
        symbol = {"encode": "a", "train": r"\theta"}
        round_a = [
            (g.kind, g.qubits, rf"${symbol[g.kind]}_{{{g.slot}}}$" if g.kind in symbol else "")
            for g in t.round_layout()
        ]
        wire_start = 22.0
        end_a = _draw_wires_and_gates(ax, round_a, 38.0, wire_start, _readout(list(range(4)), list(t.RING)))
        xs = _gate_columns(round_a, 38.0)
        starts = [i for i, (kind, qubits, _) in enumerate(round_a) if kind == "encode" and qubits == (0,)]
        for i, j in zip(starts, [*starts[1:], len(round_a)], strict=True):
            first = int(round_a[i][2].split("_{")[1].rstrip("}$"))
            centre = (xs[i] - BOX_W["encode"] / 2 + xs[j - 1]) / 2
            ax.text(
                centre,
                104.0,
                rf"encodes $h_{{{first}}} \ldots h_{{{first + 3}}}$",
                ha="center",
                va="center",
                color=t.MUTED,
                fontsize=CIRCUIT_PT,
            )
        frame_x0, frame_x1 = wire_start + 4.0, end_a - 3.0
        ax.add_patch(
            t.Rectangle(
                (frame_x0, 25.0),
                frame_x1 - frame_x0,
                86.0 - 25.0 + 13.0,
                fill=False,
                ec=t.MUTED,
                lw=0.7,
                ls=(0, (3, 2)),
                zorder=0,
            )
        )
        ax.text(frame_x1 + 2.0, 104.0, r"$\times 3$", ha="left", va="center", weight="bold", **font)
        ax.text(
            (wire_start + end_a + 45.0) / 2,
            9.0,
            "(a) Quant-ELO-Celo2: one of its three rounds",
            ha="center",
            va="center",
            **font,
        )

        # (b) Quant-Amp-ELO-Celo2, from the tape of the QNode (example input; the angles are not printed).
        tape = qml.workflow.construct_tape(amp.circuit)(
            amp.load_amplitudes(jnp.arange(1.0, 9.0))[None, :], jnp.zeros(amp.N_QUBITS)
        )
        ops = list(tape.operations)
        assert isinstance(ops[0], qml.StatePrep) and list(ops[0].wires) == list(range(amp.N_QUBITS))
        kinds = {"Hadamard": ("hadamard", "H"), "RY": ("train", None), "CNOT": ("cnot", "")}
        gates_b = []
        for op in ops[1:]:
            kind, label = kinds[op.name]
            wires = tuple(int(w) for w in op.wires)
            gates_b.append((kind, wires, label or rf"$\theta_{wires[0]}$"))
        singles = [int(m.obs.wires[0]) for m in tape.measurements if len(m.obs.wires) == 1]
        pairs = [tuple(int(w) for w in m.obs.wires) for m in tape.measurements if len(m.obs.wires) == 2]
        assert singles == list(range(4)) and pairs == list(amp.RING)

        start_b = end_a + 88.0
        load_x0, load_w = start_b + 4.0, 36.0
        end_b = _draw_wires_and_gates(ax, gates_b, load_x0 + load_w + 14.0, start_b, _readout(singles, pairs))
        top, bottom = WIRE_Y[0] + BOX_H / 2 + 2.0, WIRE_Y[-1] - BOX_H / 2 - 2.0
        ax.add_patch(t.Rectangle((load_x0, bottom), load_w, top - bottom, fc=t.ENC, ec=t.ENC_EDGE, lw=0.8, zorder=3))
        ax.text(
            load_x0 + load_w / 2,
            (top + bottom) / 2,
            r"$\frac{v}{\Vert v\Vert}$",
            ha="center",
            va="center",
            zorder=4,
            fontsize=CIRCUIT_PT + 2,
            color=t.INK,
        )
        ax.text(
            load_x0,
            104.0,
            r"$v = (h_0, \ldots, h_7, 1, 0, \ldots, 0)$",
            ha="left",
            va="center",
            color=t.MUTED,
            fontsize=CIRCUIT_PT,
        )
        ax.text((start_b + end_b + 45.0) / 2, 9.0, "(b) Quant-Amp-ELO-Celo2", ha="center", va="center", **font)
        right, left = end_b + 48.0, 6.0  # the ends of the drawing: the last read-out, the first qubit label
        assert right - left < width_pt, f"the drawing is {right - left:.0f} pt wide, past {width_pt:.0f} pt"
        pad = (width_pt - (right - left)) / 2  # centre the drawing on the page
        ax.set_xlim(left - pad, left - pad + width_pt)
        figure.savefig(SHORT / "figures" / "fig_circuit.pdf", dpi=200, facecolor="white")
        figure.savefig(SCRATCH_PNG, dpi=200, facecolor="white") if SCRATCH_PNG else None
        plt.close(figure)
    print("wrote paper_6p/figures/fig_circuit.pdf")


SCRATCH_PNG = None  # set to a path to also write a PNG for looking at the figure


# ------------------------------------------------------------------------------------------- references


def cited_keys(tex: str) -> set[str]:
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    return {key.strip() for group in re.findall(r"\\cite\{([^}]*)\}", tex) for key in group.split(",")}


def references_text() -> tuple[str, int, int]:
    """The entries of the full article's ``refs.bib`` that the short text cites, unchanged and in its order.

    Returns the text of the short ``refs.bib``, the number of entries kept and the number in the full file.
    """
    entries = re.findall(r"^@\w+\{.*?^\}", (FULL / "refs.bib").read_text(), re.M | re.S)
    by_key = {entry[entry.index("{") + 1 : entry.index(",")].strip(): entry for entry in entries}
    cited = cited_keys((SHORT / "main.tex").read_text())
    missing = sorted(cited - set(by_key))
    if missing:
        raise SystemExit(f"cited in paper_6p/main.tex but not in paper/refs.bib: {missing}")
    kept = [entry for key, entry in by_key.items() if key in cited]
    header = (
        "% Generated by paper_6p/analysis/build.py from paper/refs.bib: the entries that paper_6p/main.tex cites,\n"
        "% copied without change. Do not edit: change paper/refs.bib and run the script again.\n\n"
    )
    return header + "\n\n".join(kept) + "\n", len(kept), len(entries)


def references() -> None:
    text, kept, total = references_text()
    (SHORT / "refs.bib").write_text(text)
    print(f"wrote paper_6p/refs.bib ({kept} of {total} entries)")


def main() -> None:
    summary_table()
    training_figure()
    circuit_figure()
    if (SHORT / "main.tex").is_file():
        references()


if __name__ == "__main__":
    main()

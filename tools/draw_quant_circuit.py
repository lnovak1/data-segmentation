"""Draw the circuit of Quant-ELO-Celo2's quantum layer, from the definition the code runs.

The gates of the picture are not placed by hand: :func:`round_layout` walks ``quantlo.layer.gate_sequence()``
(the list the simulator itself walks) and gives every gate of one round a column, so the picture cannot show
another circuit than the one that is trained. The three rounds are identical in structure, so one is drawn
and marked "× 3".

The figure has two parts: a strip showing where the layer sits in the update network, and the circuit of one
round with its read-out and a legend.

Usage (repository root)::

    uv run python tools/draw_quant_circuit.py            # writes docs/figures/quant_elo_celo2_circuit.{pdf,png}
    uv run python tools/draw_quant_circuit.py --out DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from quantlo.layer import N_PARAMS, N_QUBITS, N_ROUNDS, RING, gate_sequence

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"
NAME = "quant_elo_celo2_circuit"

# Text is always ink; colour only fills the boxes, and the two kinds of rotation also differ by their label.
INK, MUTED, PAPER = "#1f1f1e", "#6b6a63", "#fcfcfb"
ENC, ENC_EDGE = "#dbe8f8", "#2a78d6"  # rotations whose angle comes from the data
VAR, VAR_EDGE = "#fbe2d7", "#eb6834"  # rotations whose angle is trainable
CLS, CLS_EDGE = "#eeeeea", "#8a8982"  # classical layers
QNT, QNT_EDGE = "#fff7d6", "#c98500"  # the quantum layer in the strip

WIRES = (44.0, 36.0, 28.0, 20.0)  # y of qubits 0…3
X_START = 16.0  # centre of the first column of gates
RY_STEP, CNOT_STEP, BLOCK_GAP = 12.0, 3.6, 4.6  # distance between columns
GATE_W, GATE_H = 10.4, 5.0


class DrawnGate(NamedTuple):
    """A gate of round 0 with the place it is drawn at: ``x`` is the centre of its column."""

    kind: str
    slot: int
    qubits: tuple[int, ...]
    label: str
    x: float


def round_layout() -> list[DrawnGate]:
    """The gates of one round in circuit order, each with its column.

    Rotations of one kind on different qubits share a column; every CNOT has its own narrow column. A new
    block (the next encoded rotations after a CNOT ring) starts after a wider gap.
    """
    drawn: list[DrawnGate] = []
    x, previous = X_START, None
    for gate in (g for g in gate_sequence() if g.round == 0):
        if previous is not None:
            if gate.kind == "cnot":
                x += CNOT_STEP if previous.kind == "cnot" else GATE_W / 2 + 3.8
            elif gate.kind != previous.kind:
                x += CNOT_STEP + BLOCK_GAP + GATE_W / 2 if previous.kind == "cnot" else RY_STEP
        symbol = {"encode": "a", "train": r"\theta"}.get(gate.kind)
        label = rf"$R_Y({symbol}_{gate.slot})$" if symbol else "CNOT"
        drawn.append(DrawnGate(gate.kind, gate.slot, gate.qubits, label, x))
        previous = gate
    return drawn


def _box(ax: Axes, x: float, y: float, w: float, h: float, text: str, fill: str, edge: str, **font: object) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, **{"fontsize": 8.5} | font)


def _arrow(ax: Axes, x0: float, x1: float, y: float) -> None:
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.2})


def _cnot(ax: Axes, x: float, y_control: float, y_target: float, r: float = 1.5) -> None:
    ax.plot([x, x], [y_control, y_target], color=INK, lw=1.1, zorder=2)
    ax.add_patch(Circle((x, y_control), 0.7, fc=INK, ec=INK, zorder=4))
    ax.add_patch(Circle((x, y_target), r, fc="white", ec=INK, lw=1.1, zorder=4))
    ax.plot([x - r, x + r], [y_target, y_target], color=INK, lw=1.1, zorder=5)
    ax.plot([x, x], [y_target - r, y_target + r], color=INK, lw=1.1, zorder=5)


def _strip(ax: Axes) -> None:
    """Where the layer sits: features → layer 1 → quantum layer → output layer → the update."""
    ax.text(1, 71.5, "Where the circuit sits in the update network (one parameter entry)", fontsize=11, weight="bold")
    y = 62.0
    _box(ax, 1, y, 17, 6, "30 input features\n(gradient statistics)", CLS, CLS_EDGE)
    _arrow(ax, 18.5, 23, y + 3)
    _box(ax, 23.5, y, 19, 6, "layer 1 (classical)\n30 → 8, ReLU · 248 values", CLS, CLS_EDGE)
    _arrow(ax, 43, 47.5, y + 3)
    ax.text(45.2, y + 7.4, "$h_0 … h_7$", ha="center", fontsize=8.5, color=INK)
    text = f"quantum layer\n{N_QUBITS} qubits · {N_PARAMS} trainable values"
    _box(ax, 48, y - 0.6, 30, 7.2, text, QNT, QNT_EDGE, fontsize=9.5, weight="bold")
    _arrow(ax, 78.5, 83, y + 3)
    ax.text(80.7, y + 7.4, "8 values", ha="center", fontsize=8.5, color=INK)
    _box(ax, 83.5, y, 19, 6, "output layer (classical)\n8 → 3 · 27 values", CLS, CLS_EDGE)
    _arrow(ax, 103, 107.5, y + 3)
    _box(ax, 108, y, 23, 6, "direction → orthogonalise\n→ unit RMS → × learning rate", CLS, CLS_EDGE)
    note = "replaces the classical layer 2 (8 → 8, ReLU · 72 values)"
    ax.text(63, 59.2, note, ha="center", fontsize=8, color=MUTED, style="italic")


def _circuit(ax: Axes) -> None:
    """One round, drawn from :func:`round_layout`, with the read-out."""
    layout = round_layout()
    title = f"The quantum layer: one round (the circuit is {N_ROUNDS} rounds, each with its own trainable values)"
    ax.text(1, 53.5, title, fontsize=11, color=INK, weight="bold")
    x_first, x_last = layout[0].x, layout[-1].x
    wire_start, wire_end = x_first - GATE_W / 2 - 1.8, x_last + 6.0
    for q, y in enumerate(WIRES):
        ax.plot([wire_start, wire_end], [y, y], color=INK, lw=1.1, zorder=1)
        ax.text(wire_start - 1.2, y, rf"$q_{q}$  $|0\rangle$", ha="right", va="center", fontsize=10, color=INK)
        ax.text(wire_end + 1, y, rf"$\langle Z_{q}\rangle$", ha="left", va="center", fontsize=10, color=INK)

    for gate in layout:
        if gate.kind == "cnot":
            control, target = gate.qubits
            _cnot(ax, gate.x, WIRES[control], WIRES[target])
            continue
        fill, edge = (ENC, ENC_EDGE) if gate.kind == "encode" else (VAR, VAR_EDGE)
        y = WIRES[gate.qubits[0]]
        ax.add_patch(
            Rectangle((gate.x - GATE_W / 2, y - GATE_H / 2), GATE_W, GATE_H, fc=fill, ec=edge, lw=1.2, zorder=3)
        )
        ax.text(gate.x, y, gate.label, ha="center", va="center", fontsize=8.5, color=INK, zorder=4)

    # Block captions: a block starts at each column of encoded rotations on qubit 0.
    starts = [g for g in layout if g.kind == "encode" and g.qubits == (0,)]
    for name, start in zip("AB", starts, strict=True):
        last = start.slot + N_QUBITS - 1
        caption = f"block {name}: encodes $h_{start.slot} … h_{last}$"
        ax.text(start.x + 15, 49, caption, ha="center", fontsize=8.5, color=MUTED)

    frame_x0, frame_x1 = wire_start + 0.8, x_last + 3.4
    frame = Rectangle(
        (frame_x0, 15.2), frame_x1 - frame_x0, 35.6, fill=False, ec=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0
    )
    ax.add_patch(frame)
    ax.text(frame_x1 - 0.8, 16.0, "× 3", fontsize=13, color=INK, weight="bold", va="bottom", ha="right")

    pairs = ", ".join(rf"$\langle Z_{a}Z_{b}\rangle$" for a, b in RING[:2]) + ",\n"
    pairs += ", ".join(rf"$\langle Z_{a}Z_{b}\rangle$" for a, b in RING[2:])
    ax.text(wire_end + 9.5, 32, "and the pairs\n" + pairs, ha="left", va="center", fontsize=9, color=INK)
    readout = "read-out after\nthe 3rd round:\n8 values in [−1, 1]"
    ax.text(wire_end + 1, 50.5, readout, ha="left", va="center", fontsize=8.5, color=MUTED)


def _legend(ax: Axes) -> None:
    y = 8.5
    ax.add_patch(Rectangle((2, y), 5, 3, fc=ENC, ec=ENC_EDGE, lw=1.2))
    encoded = (
        r"rotation by an encoded input:  $a_j = \pi\,\tanh(s_j\,h_j + c_j)$,"
        r"  with trainable scale $s_j$ and offset $c_j$"
    )
    ax.text(8, y + 1.5, encoded, va="center", fontsize=9, color=INK)
    ax.add_patch(Rectangle((2, y - 4.5), 5, 3, fc=VAR, ec=VAR_EDGE, lw=1.2))
    ax.text(8, y - 3, r"rotation by a trainable angle $\theta_j$", va="center", fontsize=9, color=INK)
    _cnot(ax, 62, y - 1.7, y - 4.0, r=1.1)
    ring = ", ".join(f"{control}→{target}" for control, target in RING)
    ax.text(65, y - 3, f"CNOT (control •, target ⊕), in a ring: {ring}", va="center", fontsize=9, color=INK)
    per_round = N_PARAMS // N_ROUNDS
    note = (
        f"Per round: 8 scales + 8 offsets + 8 angles = {per_round} trainable values; {N_ROUNDS} rounds = {N_PARAMS}."
        "   Only $R_Y$ and CNOT: the state stays real, 16 numbers per parameter entry."
    )
    ax.text(2, 0.8, note, fontsize=8.5, color=MUTED)


def build_figure() -> Figure:
    """The whole figure (the caller saves and closes it)."""
    figure = plt.figure(figsize=(13.2, 7.4))
    ax = figure.add_axes((0.02, 0.02, 0.96, 0.96))
    ax.set_xlim(0, 132)
    ax.set_ylim(0, 74)
    ax.axis("off")
    _strip(ax)
    _circuit(ax)
    _legend(ax)
    return figure


def draw(out_dir: Path) -> list[Path]:
    """Write the figure as PDF (for the article; fonts embedded) and PNG (for documents and slides)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{NAME}.pdf", out_dir / f"{NAME}.png"]
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        figure = build_figure()
        try:
            for path in paths:
                figure.savefig(path, dpi=200, facecolor=PAPER)
        finally:
            plt.close(figure)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="draw the Quant-ELO-Celo2 circuit from its definition")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    for path in draw(parser.parse_args(argv).out):
        print(path)


if __name__ == "__main__":
    main()

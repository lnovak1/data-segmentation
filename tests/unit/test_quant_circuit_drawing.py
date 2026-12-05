"""The picture of the Quant-ELO-Celo2 circuit shows the circuit the code runs: its gates come from
``gate_sequence()``, and are checked here against the design written out by hand in PennyLane."""

import collections

import matplotlib.pyplot as plt
import pytest

from quantlo.layer import gate_sequence
from tools.draw_quant_circuit import build_figure, draw, round_layout

RING = ((0, 1), (1, 2), (2, 3), (3, 0))


def design_of_one_round():
    """One round as the design states it, as (gate name, wires): block A then block B; in each, an encoded RY
    and a trainable RY on every qubit, then the CNOT ring."""
    qml = pytest.importorskip("pennylane")
    with qml.tape.QuantumTape() as tape:
        for _block in ("A", "B"):
            for q in range(4):
                qml.RY(0.1, wires=q)  # encoded angle
            for q in range(4):
                qml.RY(0.2, wires=q)  # trainable angle
            for control, target in RING:
                qml.CNOT(wires=[control, target])
    return [(op.name, tuple(op.wires)) for op in tape.operations]


def test_the_drawn_gates_are_the_circuit_the_code_runs():
    drawn = [("CNOT" if g.kind == "cnot" else "RY", g.qubits) for g in round_layout()]
    assert drawn == design_of_one_round()
    assert [(g.kind, g.slot, g.qubits) for g in round_layout()] == [
        (g.kind, g.slot, g.qubits) for g in gate_sequence() if g.round == 0
    ]


def test_gates_on_a_wire_are_drawn_left_to_right_in_circuit_order():
    last_x = collections.defaultdict(lambda: float("-inf"))
    for gate in round_layout():
        for qubit in gate.qubits:
            assert gate.x > last_x[qubit], gate
            last_x[qubit] = gate.x


def test_every_gate_of_a_round_is_drawn_once():
    layout = round_layout()
    labels = [g.label for g in layout if g.kind != "cnot"]
    assert sorted(labels) == sorted([rf"$R_Y(a_{j})$" for j in range(8)] + [rf"$R_Y(\theta_{j})$" for j in range(8)])
    assert sum(g.kind == "cnot" for g in layout) == 8
    figure = build_figure()
    try:
        texts = collections.Counter(t.get_text() for t in figure.axes[0].texts)
        assert all(texts[label] == 1 for label in labels)  # each rotation is on the picture exactly once
        assert texts["× 3"] == 1
    finally:
        plt.close(figure)


def test_draw_writes_a_pdf_and_a_png(tmp_path):
    paths = draw(tmp_path)
    assert {p.suffix for p in paths} == {".pdf", ".png"}
    assert all(p.name.startswith("quant_elo_celo2_circuit") and p.stat().st_size > 10_000 for p in paths)


def test_the_article_layout_shows_the_same_gates_at_print_size(tmp_path):
    """The article's figure is the circuit and its legend alone, 7.16 in wide, with no text below 7 pt."""
    figure = build_figure("article")
    try:
        assert figure.get_size_inches()[0] == pytest.approx(7.16)
        texts = figure.axes[0].texts
        labels = collections.Counter(t.get_text() for t in texts)
        assert all(labels[g.label] == 1 for g in round_layout() if g.kind != "cnot")  # every rotation, once
        assert labels["× 3"] == 1 and min(t.get_fontsize() for t in texts) >= 7.0
        assert not any("Where the circuit sits" in t.get_text() for t in texts)  # the strip is left to the text
    finally:
        plt.close(figure)
    (path,) = draw(tmp_path, "article")
    assert path.name == "fig_circuit.pdf" and path.stat().st_size > 10_000


READOUT = [rf"$\langle Z_{q}\rangle$" for q in range(4)] + [rf"$\langle Z_{a}Z_{b}\rangle$" for a, b in RING]


@pytest.mark.parametrize("layout", ["document", "article", "slide"])
def test_each_of_the_eight_read_out_values_is_labelled_once_beside_the_wires(layout):
    """⟨Z_q⟩ and the pair ⟨Z_q Z_q+1⟩ that starts on qubit q are written on the line of wire q."""
    figure = build_figure(layout)
    try:
        texts = {t.get_text(): t for t in figure.axes[0].texts}
        assert all(label in texts for label in READOUT)
        assert sum(t.get_text() in READOUT for t in figure.axes[0].texts) == 8
        for q, (a, _) in enumerate(RING):
            single, pair = texts[READOUT[q]], texts[READOUT[4 + q]]
            assert single.get_position()[1] == pair.get_position()[1]  # same wire
            assert a == q
    finally:
        plt.close(figure)


def test_the_slide_layout_is_the_circuit_alone_in_portuguese(tmp_path):
    """The slide's figure: every gate once, no legend (the slide explains it), captions in Portuguese."""
    figure = build_figure("slide")
    try:
        texts = [t.get_text() for t in figure.axes[0].texts]
        labels = collections.Counter(texts)
        assert all(labels[g.label] == 1 for g in round_layout() if g.kind != "cnot")
        assert labels["× 3"] == 1 and min(t.get_fontsize() for t in figure.axes[0].texts) >= 11.0
        assert any("bloco A" in t for t in texts) and not any("block" in t or "rotation" in t for t in texts)
    finally:
        plt.close(figure)
    (path,) = draw(tmp_path, "slide")
    assert path.name == "quant_elo_celo2_circuit_slide.png" and path.stat().st_size > 10_000

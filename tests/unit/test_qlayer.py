"""The 4-qubit layer of Quant-ELO-Celo2: its circuit against two independent references, and its guarantees."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quantlo.layer import (
    N_PARAMS,
    N_QUBITS,
    PARAM_SHAPES,
    Gate,
    apply_circuit,
    encode,
    gate_sequence,
    quantum_layer,
    readout,
)

RNG = np.random.default_rng(20261116)
H = RNG.normal(size=(6, 8)).astype(np.float32)  # six parameter entries, eight hidden values each
S = RNG.normal(size=(3, 8)).astype(np.float32)
C = RNG.normal(size=(3, 8)).astype(np.float32)
T = RNG.uniform(-math.pi, math.pi, size=(3, 8)).astype(np.float32)
ZEROS = np.zeros((3, 8), np.float32)

I2 = np.eye(2)
Z = np.diag([1.0, -1.0])


def ry(phi: float) -> np.ndarray:
    return np.array([[math.cos(phi / 2), -math.sin(phi / 2)], [math.sin(phi / 2), math.cos(phi / 2)]])


def on_qubit(matrix: np.ndarray, qubit: int) -> np.ndarray:
    """A one-qubit matrix as a 16 x 16 matrix; qubit 0 is the leftmost factor (the most significant bit)."""
    out = np.eye(1)
    for q in range(N_QUBITS):
        out = np.kron(out, matrix if q == qubit else I2)
    return out


def cnot(control: int, target: int) -> np.ndarray:
    out = np.zeros((16, 16))
    for index in range(16):
        bits = [(index >> (N_QUBITS - 1 - q)) & 1 for q in range(N_QUBITS)]
        if bits[control]:
            bits[target] ^= 1
        out[sum(b << (N_QUBITS - 1 - q) for q, b in enumerate(bits)), index] = 1.0
    return out


def dense_reference(h: np.ndarray, s: np.ndarray, c: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The layer for one entry, computed with explicit 16 x 16 matrices in float64, straight from the design:
    three rounds of two blocks; a block is RY(encoded) and RY(trainable) on each qubit, then the CNOT ring."""
    state = np.zeros(16)
    state[0] = 1.0
    ring = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for r in range(3):
        angles = math.pi * np.tanh(s[r] * h + c[r])
        for block in (0, 1):
            for q in range(4):
                state = on_qubit(ry(angles[4 * block + q]), q) @ state
            for q in range(4):
                state = on_qubit(ry(t[r, 4 * block + q]), q) @ state
            for control, target in ring:
                state = cnot(control, target) @ state
    singles = [state @ on_qubit(Z, q) @ state for q in range(4)]
    pairs = [state @ on_qubit(Z, a) @ on_qubit(Z, b) @ state for a, b in ring]
    return np.array(singles + pairs)


def pennylane_reference(h: np.ndarray, s: np.ndarray, c: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The same layer run by PennyLane's simulator, with the gates taken from ``gate_sequence()``."""
    qml = pytest.importorskip("pennylane")
    angles = math.pi * np.tanh(s * h + c)  # [3, 8]

    @qml.qnode(qml.device("default.qubit", wires=N_QUBITS))
    def circuit():
        for gate in gate_sequence():
            if gate.kind == "encode":
                qml.RY(float(angles[gate.round, gate.slot]), wires=gate.qubits[0])
            elif gate.kind == "train":
                qml.RY(float(t[gate.round, gate.slot]), wires=gate.qubits[0])
            else:
                qml.CNOT(wires=list(gate.qubits))
        singles = [qml.expval(qml.PauliZ(q)) for q in range(4)]
        pairs = [qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
        return singles + pairs

    return np.array([float(v) for v in circuit()])


def test_parameter_count_is_72_like_the_layer_it_replaces():
    assert sum(math.prod(shape) for shape in PARAM_SHAPES.values()) == N_PARAMS == 72 == 8 * 8 + 8
    assert PARAM_SHAPES == {"q_scale": (3, 8), "q_offset": (3, 8), "q_theta": (3, 8)}


def test_gate_sequence_is_three_rounds_of_two_blocks():
    gates = gate_sequence()
    assert len(gates) == 72 and [g.round for g in gates] == [0] * 24 + [1] * 24 + [2] * 24
    assert gates[:4] == [Gate("encode", 0, j, (j,)) for j in range(4)]
    assert gates[4:8] == [Gate("train", 0, j, (j,)) for j in range(4)]
    assert gates[8:12] == [Gate("cnot", 0, 0, q) for q in ((0, 1), (1, 2), (2, 3), (3, 0))]
    assert gates[12:16] == [Gate("encode", 0, j, (j - 4,)) for j in range(4, 8)]
    assert gates[16:20] == [Gate("train", 0, j, (j - 4,)) for j in range(4, 8)]
    assert gates[24:28] == [Gate("encode", 1, j, (j,)) for j in range(4)]


def test_zero_parameters_leave_the_ground_state():
    """No rotation at all: the state stays |0000>, where every Z and every ZZ is +1."""
    np.testing.assert_allclose(quantum_layer(H, ZEROS, ZEROS, ZEROS), np.ones((6, 8)), atol=1e-6)


def test_matches_dense_matrices():
    want = np.array([dense_reference(h.astype(np.float64), S, C, T) for h in H])
    np.testing.assert_allclose(quantum_layer(H, S, C, T), want, atol=1e-5)


def test_matches_pennylane():
    got = np.asarray(quantum_layer(H, S, C, T))
    for i in (0, 3, 5):
        np.testing.assert_allclose(got[i], pennylane_reference(H[i], S, C, T), atol=1e-5)


def test_state_stays_normalised():
    state = apply_circuit(encode(H, S, C), T)
    assert state.shape == (6, 16)
    np.testing.assert_allclose((np.asarray(state) ** 2).sum(-1), 1.0, atol=1e-5)


def test_readout_is_z_on_each_qubit_then_zz_on_the_ring():
    """|0101>: qubits 1 and 3 are flipped, so Z is +1, -1, +1, -1 and every neighbouring pair is -1."""
    state = np.zeros(16, np.float32)
    state[0b0101] = 1.0
    np.testing.assert_allclose(readout(state), [1, -1, 1, -1, -1, -1, -1, -1], atol=1e-6)


def test_huge_inputs_give_bounded_finite_outputs():
    signs = np.where(np.arange(32).reshape(4, 8) % 2 == 0, 1.0, -1.0).astype(np.float32)
    out = quantum_layer(1e6 * signs, S, C, T)
    assert bool(jnp.all(jnp.isfinite(out))) and float(jnp.abs(out).max()) <= 1 + 1e-6
    assert float(jnp.abs(encode(jnp.full((8,), -1e6), S, C)).max()) <= math.pi + 1e-6


def test_any_leading_shape_under_jit():
    layer = jax.jit(quantum_layer)
    for shape in ((8,), (5, 8), (3, 3, 4, 2, 8)):
        assert layer(jnp.ones(shape), S, C, T).shape == shape

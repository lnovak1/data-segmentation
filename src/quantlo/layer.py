"""The quantum layer of Quant-ELO-Celo2: a simulated 4-qubit circuit that maps 8 numbers to 8 numbers.

ELO-Celo2 computes each parameter's update with a small network: 30 features → 8 → 8 → 3. Its second hidden
layer turns a vector h ∈ R⁸ into relu(h·W + b) ∈ R⁸ with 72 trainable values. This module is the layer that
takes that place in Quant-ELO-Celo2, with the same 72.

**The circuit.** Four qubits start in |0000⟩. Only two gates are used:

    RY(φ) = [[cos φ/2, −sin φ/2],         a rotation of one qubit, with a real matrix
             [sin φ/2,  cos φ/2]]
    CNOT(c, t)                             flips qubit t when qubit c is 1

A *block* acts on all four qubits: an RY by an **encoded** angle on each, an RY by a **trainable** angle on
each, then CNOTs in a ring, (0,1), (1,2), (2,3), (3,0), which entangle neighbours. A *round* is two blocks:
block A encodes h₀…h₃ (one value per qubit), block B encodes h₄…h₇. The circuit is three rounds, and every
round has its own trainable values (re-uploading the data three times lets the circuit represent more
functions of h than a single pass can).

**Encoding.** Round r turns the value h_j into the angle

    a_{r,j} = π · tanh(s_{r,j} · h_j + c_{r,j})

with a trainable scale s and offset c. The tanh keeps the angle inside one turn, [−π, π], so a very large h
saturates instead of wrapping around.

**Read-out.** After the third round, eight expectation values, each in [−1, 1]:

    ⟨Z₀⟩, ⟨Z₁⟩, ⟨Z₂⟩, ⟨Z₃⟩, ⟨Z₀Z₁⟩, ⟨Z₁Z₂⟩, ⟨Z₂Z₃⟩, ⟨Z₃Z₀⟩

⟨Z_q⟩ is +1 when qubit q is surely 0 and −1 when it is surely 1; ⟨Z_aZ_b⟩ is +1 when the two agree.

**Trainable values.** Per round 8 scales, 8 offsets and 8 angles; three rounds give 72 (:data:`PARAM_SHAPES`).

**Simulation.** RY and CNOT have real matrices, so the state is 16 real numbers per entry and no complex
arithmetic is needed. The state is kept as an array ``[..., 2, 2, 2, 2]`` with one axis per qubit (qubit 0
first, so it is the most significant bit of the basis index, the order PennyLane uses), and a gate is a few
array operations on the axis of its qubit. Everything is plain JAX, so the layer is compiled together with the
rest of the update and runs once per parameter entry, for every entry of a tensor at once.

:func:`gate_sequence` is the single definition of the circuit: the simulator walks it, the tests replay it in
PennyLane, and the figure of the circuit is drawn from it.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

N_QUBITS = 4
N_ROUNDS = 3
N_FEATURES = 8  # the values the layer receives
N_OUTPUTS = 8  # the values it returns
N_PARAMS = 72
PARAM_SHAPES = {
    "q_scale": (N_ROUNDS, N_FEATURES),
    "q_offset": (N_ROUNDS, N_FEATURES),
    "q_theta": (N_ROUNDS, N_FEATURES),
}
RING = ((0, 1), (1, 2), (2, 3), (3, 0))  # (control, target) of the CNOTs that end a block; also the ZZ pairs


class Gate(NamedTuple):
    """One gate of the circuit.

    ``kind`` is ``"encode"`` (an RY by the encoded angle of feature ``slot``), ``"train"`` (an RY by the trainable
    angle ``q_theta[round, slot]``) or ``"cnot"`` (``qubits`` is (control, target); ``slot`` is 0).
    """

    kind: str
    round: int
    slot: int
    qubits: tuple[int, ...]


def gate_sequence() -> list[Gate]:
    """The 72 gates of the circuit, in the order they are applied: 3 rounds × 2 blocks × (4 + 4 + 4)."""
    gates = []
    for r in range(N_ROUNDS):
        for block in (0, 1):
            features = range(N_QUBITS * block, N_QUBITS * (block + 1))
            gates += [Gate("encode", r, j, (j - N_QUBITS * block,)) for j in features]
            gates += [Gate("train", r, j, (j - N_QUBITS * block,)) for j in features]
            gates += [Gate("cnot", r, 0, pair) for pair in RING]
    return gates


def _signs() -> np.ndarray:
    """``[8, 16]``: the value (+1 or −1) of each read-out observable on each basis state."""
    bits = np.array([[(index >> (N_QUBITS - 1 - q)) & 1 for q in range(N_QUBITS)] for index in range(2**N_QUBITS)])
    z = 1.0 - 2.0 * bits  # [16, 4]: +1 where the qubit is 0
    return np.stack([z[:, q] for q in range(N_QUBITS)] + [z[:, a] * z[:, b] for a, b in RING])


_SIGNS = _signs()


def _axis(qubit: int) -> int:
    """The axis of ``qubit`` in a state shaped ``[..., 2, 2, 2, 2]``."""
    return qubit - N_QUBITS


def _ry(state: jax.Array, angle: jax.Array, qubit: int) -> jax.Array:
    """Apply RY(angle) to ``qubit``. ``angle`` is a scalar or has the state's leading shape (one per entry)."""
    half = jnp.asarray(angle)[..., None, None, None] / 2  # broadcast over the three other qubits
    cos, sin = jnp.cos(half), jnp.sin(half)
    moved = jnp.moveaxis(state, _axis(qubit), -1)  # [..., 2, 2, 2, (this qubit)]
    zero, one = moved[..., 0], moved[..., 1]
    rotated = jnp.stack([cos * zero - sin * one, sin * zero + cos * one], axis=-1)
    return jnp.moveaxis(rotated, -1, _axis(qubit))


def _cnot(state: jax.Array, control: int, target: int) -> jax.Array:
    """Flip ``target`` in the half of the state where ``control`` is 1."""
    moved = jnp.moveaxis(state, (_axis(control), _axis(target)), (-2, -1))  # [..., c, t]
    flipped = jnp.stack([moved[..., 0, :], moved[..., 1, ::-1]], axis=-2)
    return jnp.moveaxis(flipped, (-2, -1), (_axis(control), _axis(target)))


def encode(h: jax.Array, scale: jax.Array, offset: jax.Array) -> jax.Array:
    """The rotation angles of every round: ``[..., 8], [3, 8], [3, 8] -> [..., 3, 8]``, each in [−π, π]."""
    return math.pi * jnp.tanh(jnp.asarray(scale) * jnp.asarray(h)[..., None, :] + jnp.asarray(offset))


def apply_circuit(angles: jax.Array, theta: jax.Array) -> jax.Array:
    """Run the circuit from |0000⟩: ``[..., 3, 8], [3, 8] -> [..., 16]`` (real amplitudes, basis index 0…15)."""
    angles, theta = jnp.asarray(angles), jnp.asarray(theta)
    lead = angles.shape[:-2]
    ground = jnp.zeros((2,) * N_QUBITS, angles.dtype).at[(0,) * N_QUBITS].set(1.0)
    state = jnp.broadcast_to(ground, (*lead, *ground.shape))
    for gate in gate_sequence():
        if gate.kind == "encode":
            state = _ry(state, angles[..., gate.round, gate.slot], gate.qubits[0])
        elif gate.kind == "train":
            state = _ry(state, theta[gate.round, gate.slot], gate.qubits[0])
        else:
            state = _cnot(state, *gate.qubits)
    return state.reshape((*lead, 2**N_QUBITS))


def readout(state: jax.Array) -> jax.Array:
    """``[..., 16] -> [..., 8]``: ⟨Z⟩ of the four qubits, then ⟨ZZ⟩ of the four neighbouring pairs of the ring."""
    probabilities = jnp.square(jnp.asarray(state))
    return probabilities @ jnp.asarray(_SIGNS.T, probabilities.dtype)


def quantum_layer(h: jax.Array, scale: jax.Array, offset: jax.Array, theta: jax.Array) -> jax.Array:
    """The whole layer: ``[..., 8] -> [..., 8]``, every output in [−1, 1]."""
    return readout(apply_circuit(encode(h, scale, offset), theta))

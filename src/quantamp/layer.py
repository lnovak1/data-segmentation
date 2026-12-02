"""The amplitude-loading 4-qubit layer, executed by PennyLane.

In ELO-Celo2's update network the second hidden layer turns a vector h ∈ R⁸ into relu(h·W + b) ∈ R⁸ with 72
trainable values. In Quant-ELO-Celo2 a circuit with three re-uploading rounds took its place, the inputs
entering one after the other as rotation angles. This module is the author's alternative: **all eight inputs
enter at once**, as the amplitudes of the four qubits, followed by a Hadamard and **one** layer of trainable
rotations.

**The circuit.**

    0: ─╭|Ψ⟩──H──RY(θ0)─╭●───────╭X─┤ <Z0> <Z0Z1>
    1: ─├|Ψ⟩──H──RY(θ1)─╰X─╭●────│──┤ <Z1> <Z1Z2>
    2: ─├|Ψ⟩──H──RY(θ2)────╰X─╭●─│──┤ <Z2> <Z2Z3>
    3: ─╰|Ψ⟩──H──RY(θ3)───────╰X─╰●─┤ <Z3> <Z3Z0>

1. **Loading** (|Ψ⟩, :func:`load_amplitudes`). Four qubits have 16 amplitudes. The eight inputs fill the first
   eight, a constant 1 the ninth, zeros the rest; the vector is divided by its norm, because a quantum state
   has unit length. Without the constant, h and 10·h would give the same state (the size of h would be lost),
   and h = 0, which the ReLU before this layer produces, would have no state at all (0/0). With it, h = 0 is
   the basis state |1000⟩ and the size of h changes the state.
2. **Hadamard** on every qubit. It comes after the loading because the loading sets the whole state: a gate
   before it would have no effect.
3. **Trainable rotations**: R_Y(θq) on each qubit, 4 values in all, then the ring of CNOTs (0→1, 1→2, 2→3,
   3→0) of Quant-ELO-Celo2, which makes the qubits depend on one another.
4. **Read-out**: the expectation values ⟨Zq⟩ of the four qubits and ⟨Zq Zq′⟩ of the four neighbouring pairs of
   the ring, 8 numbers in [−1, 1], computed exactly (no sampling, no "shots"). They feed the output layer as
   the eight values of the layer replaced did. No activation follows.

**Executed by PennyLane.** :func:`circuit` is a PennyLane QNode on ``default.qubit``, with the JAX interface
and back-propagation, so ``jax.jit``, ``jax.grad`` and ``jax.vmap`` go through it. The update network
applies it to every entry of every parameter tensor at once: the entries are one batch dimension of the state.

**Trainable values: 4** (``q_theta``), against 72 for the layer replaced; the update network has
248 + 4 + 27 = 279 values instead of 347.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from quantamp._jax_compat import ensure_is_concrete

ensure_is_concrete()  # before PennyLane is imported: it needs jax.core.is_concrete (see _jax_compat)

import pennylane as qml  # noqa: E402

N_QUBITS = 4
N_FEATURES = 8  # the values the layer receives
N_OUTPUTS = 8  # the values it returns
N_PARAMS = 4
PARAM_SHAPES = {"q_theta": (N_QUBITS,)}
RING = ((0, 1), (1, 2), (2, 3), (3, 0))  # (control, target) of the CNOTs; also the pairs of the ⟨ZZ⟩ read-out

# seed=0 gives the device its own generator, used only for sampled measurements, which this layer never makes.
# Without it PennyLane seeds the device from NumPy's *global* generator, drawing one number from it at import.
# That shifts the random stream of the host program (ELO's trainer, a training pipeline), so that its seed k
# is no longer the same batches and initial weights as seed k of another optimizer.
_DEVICE = qml.device("default.qubit", wires=N_QUBITS, seed=0)


def load_amplitudes(h: jax.Array) -> jax.Array:
    """``[..., 8] -> [..., 16]``: the inputs, the constant 1 and seven zeros, as a unit vector.

    The vector is first divided by its largest entry (at least 1, because of the constant), so the norm that
    follows never overflows, even for inputs near the float32 limit, and is never zero. The state is the same.
    """
    h = jnp.asarray(h)
    v = jnp.concatenate([h, jnp.ones_like(h[..., :1]), jnp.zeros_like(h[..., :7])], axis=-1)
    v = v / jnp.max(jnp.abs(v), axis=-1, keepdims=True)
    return v / jnp.linalg.norm(v, axis=-1, keepdims=True)


@qml.qnode(_DEVICE, interface="jax", diff_method="backprop")
def circuit(state: jax.Array, theta: jax.Array) -> list:
    """The QNode: ``state [B, 16]`` (unit vectors), ``theta [4]`` -> 8 expectation values, each ``[B]``."""
    qml.StatePrep(state, wires=range(N_QUBITS), validate_norm=False)
    for q in range(N_QUBITS):
        qml.Hadamard(wires=q)
    for q in range(N_QUBITS):
        qml.RY(theta[q], wires=q)
    for control, target in RING:
        qml.CNOT(wires=[control, target])
    singles = [qml.expval(qml.PauliZ(q)) for q in range(N_QUBITS)]
    pairs = [qml.expval(qml.PauliZ(a) @ qml.PauliZ(b)) for a, b in RING]
    return singles + pairs


def amplitude_layer(h: jax.Array, theta: jax.Array) -> jax.Array:
    """The layer: ``[..., 8], [4] -> [..., 8]``. Any leading shape; the entries run as one batch."""
    h = jnp.asarray(h)
    flat = load_amplitudes(h).reshape(-1, 2**N_QUBITS)
    out = jnp.stack(circuit(flat, theta), axis=-1)
    return out.reshape((*h.shape[:-1], N_OUTPUTS))


def draw() -> str:
    """The circuit as PennyLane draws it (an example input, angles at zero; gate values are not printed)."""
    example = load_amplitudes(jnp.arange(1.0, 9.0))[None, :]
    return qml.draw(circuit, level="top", decimals=None)(example, jnp.zeros(N_QUBITS))


__all__ = [
    "N_FEATURES",
    "N_OUTPUTS",
    "N_PARAMS",
    "N_QUBITS",
    "PARAM_SHAPES",
    "RING",
    "amplitude_layer",
    "circuit",
    "draw",
    "load_amplitudes",
]

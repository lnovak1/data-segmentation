"""A batched statevector simulator for a few qubits, written to be read.

Why write one
-------------
The quantum gate is evaluated for **every coordinate of every weight tensor at every
training step** — about 14 million tiny circuits per step. Quantum-ML libraries (PennyLane,
qiskit-machine-learning) add per-call overhead that does not suit millions of 2–3-qubit
circuits, and TorchQuantum is unmaintained (it requires qiskit < 1.0). With n ≤ 3 qubits a
state has only 2ⁿ ≤ 8 complex amplitudes, so an exact simulator is a few tensor operations
on a ``(B, 2ⁿ)`` array, runs on the GPU, and is differentiable by autograd. Correctness is
proved against ``qiskit.quantum_info.Statevector`` in the tests.

Conventions (the same as Qiskit)
--------------------------------
* **Little-endian qubit order:** qubit k is bit k of the basis-state index. With 3 qubits the
  amplitude of |q2 q1 q0⟩ = |1 0 1⟩ is at index 0b101 = 5.
* Gates (θ in radians):

  ::

      RY(θ) = [[cos θ/2, −sin θ/2],        RZ(θ) = [[e^{−iθ/2},     0     ],
               [sin θ/2,  cos θ/2]]                  [    0,     e^{+iθ/2}]]

      CNOT(c → t): flips qubit t on the basis states where qubit c is 1.

* Readout: ⟨Z_k⟩ = Σᵢ |ψᵢ|² · (+1 if bit k of i is 0 else −1).

Every function takes and returns a batch ``psi`` of shape ``(B, 2**n)``; angle arguments are
``(B,)`` tensors (one angle per circuit in the batch) or scalars.
"""
from __future__ import annotations

import torch


def zero_state(batch: int, n_qubits: int, dtype: torch.dtype = torch.complex64, device=None) -> torch.Tensor:
    """``batch`` copies of |0…0⟩."""
    psi = torch.zeros(batch, 2 ** n_qubits, dtype=dtype, device=device)
    psi[:, 0] = 1
    return psi


def _apply_1q(psi: torch.Tensor, u: torch.Tensor, qubit: int, n_qubits: int) -> torch.Tensor:
    """Apply a per-circuit 2×2 matrix ``u`` (shape ``(B, 2, 2)``) to ``qubit``."""
    b = psi.shape[0]
    axis = n_qubits - qubit  # tensor axis of this qubit once psi is viewed as (B, 2, …, 2)
    x = psi.reshape(b, *([2] * n_qubits)).movedim(axis, -1)
    shape = x.shape
    x = torch.einsum("bij,bkj->bki", u, x.reshape(b, -1, 2))
    return x.reshape(shape).movedim(-1, axis).reshape(b, 2 ** n_qubits)


def _angles(theta, psi: torch.Tensor) -> torch.Tensor:
    real = torch.float64 if psi.dtype == torch.complex128 else torch.float32
    theta = torch.as_tensor(theta, device=psi.device).to(real)
    return theta.expand(psi.shape[0]) if theta.ndim == 0 else theta


def apply_ry(psi: torch.Tensor, qubit: int, theta, n_qubits: int) -> torch.Tensor:
    """Rotate ``qubit`` about the Y axis by ``theta``."""
    t = _angles(theta, psi) / 2
    c, s = torch.cos(t), torch.sin(t)
    u = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(psi.dtype)
    return _apply_1q(psi, u, qubit, n_qubits)


def apply_rz(psi: torch.Tensor, qubit: int, theta, n_qubits: int) -> torch.Tensor:
    """Rotate ``qubit`` about the Z axis by ``theta`` (a relative phase e^{iθ} between |0⟩ and |1⟩)."""
    t = _angles(theta, psi) / 2
    phase = torch.polar(torch.ones_like(t), -t).to(psi.dtype)  # e^{−iθ/2}
    zero = torch.zeros_like(phase)
    u = torch.stack([torch.stack([phase, zero], -1), torch.stack([zero, phase.conj()], -1)], -2)
    return _apply_1q(psi, u, qubit, n_qubits)


def apply_cnot(psi: torch.Tensor, control: int, target: int, n_qubits: int) -> torch.Tensor:
    """Controlled-NOT: a fixed permutation of the basis states (index gather)."""
    idx = torch.arange(2 ** n_qubits, device=psi.device)
    source = torch.where(((idx >> control) & 1).bool(), idx ^ (1 << target), idx)
    return psi[:, source]


def expect_z(psi: torch.Tensor, qubit: int, n_qubits: int) -> torch.Tensor:
    """⟨Z⟩ of ``qubit`` for every circuit in the batch (real, shape ``(B,)``)."""
    idx = torch.arange(2 ** n_qubits, device=psi.device)
    sign = 1.0 - 2.0 * ((idx >> qubit) & 1).to(psi.real.dtype)
    return (psi.real.square() + psi.imag.square()) @ sign

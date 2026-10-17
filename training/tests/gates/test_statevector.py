"""Tests for the batched statevector simulator (dentseg.gates.quantum.statevector)."""
import numpy as np
import pytest
import torch

from dentseg.gates.quantum.statevector import apply_cnot, apply_rz, apply_ry, expect_z, zero_state


def random_program(rng, n, length=12):
    """A random list of ("ry"|"rz", qubit, θ) and ("cx", control, target) operations."""
    ops = []
    for _ in range(length):
        if n > 1 and rng.random() < 0.3:
            c, t = rng.choice(n, size=2, replace=False)
            ops.append(("cx", int(c), int(t)))
        else:
            ops.append((str(rng.choice(["ry", "rz"])), int(rng.integers(n)), float(rng.uniform(-np.pi, np.pi))))
    return ops


def run_ours(ops, n, dtype=torch.complex64, batch=1):
    psi = zero_state(batch, n, dtype=dtype)
    for op in ops:
        if op[0] == "cx":
            psi = apply_cnot(psi, op[1], op[2], n)
        else:
            theta = torch.full((batch,), op[2], dtype=torch.float64 if dtype == torch.complex128 else torch.float32)
            psi = (apply_ry if op[0] == "ry" else apply_rz)(psi, op[1], theta, n)
    return psi


def to_qiskit(ops, n):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    for op in ops:
        if op[0] == "cx":
            qc.cx(op[1], op[2])
        elif op[0] == "ry":
            qc.ry(op[2], op[1])
        else:
            qc.rz(op[2], op[1])
    return qc


@pytest.mark.ibm
@pytest.mark.parametrize("n", [2, 3])
def test_matches_qiskit_statevector(n):
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import SparsePauliOp, Statevector

    rng = np.random.default_rng(n)
    for _ in range(5):
        ops = random_program(rng, n, length=12)
        psi = run_ours(ops, n, dtype=torch.complex128)
        ref = Statevector(to_qiskit(ops, n))
        np.testing.assert_allclose(psi[0].numpy(), ref.data, atol=1e-6)
        for q in range(n):
            z = ref.expectation_value(SparsePauliOp("I" * (n - 1 - q) + "Z" + "I" * q)).real
            assert expect_z(psi, q, n).item() == pytest.approx(z, abs=1e-6)


def test_norm_preserved_batch():
    torch.manual_seed(0)
    n, B = 3, 1000
    psi = zero_state(B, n)
    for q in range(n):
        psi = apply_ry(psi, q, torch.rand(B) * 6.3, n)
        psi = apply_rz(psi, q, torch.rand(B) * 6.3, n)
    psi = apply_cnot(psi, 2, 1, n)
    psi = apply_cnot(psi, 1, 0, n)
    torch.testing.assert_close(psi.abs().pow(2).sum(1), torch.ones(B), atol=1e-6, rtol=0)


def test_batch_independent():
    torch.manual_seed(1)
    n, B = 2, 7
    a, b = torch.rand(B) * 6.3, torch.rand(B) * 6.3

    def circuit(x, y):
        psi = zero_state(x.shape[0], n)
        psi = apply_ry(psi, 0, x, n)
        psi = apply_ry(psi, 1, y, n)
        psi = apply_cnot(psi, 1, 0, n)
        return apply_rz(psi, 0, x * y, n)

    full = circuit(a, b)
    for i in range(B):
        torch.testing.assert_close(full[i], circuit(a[i:i + 1], b[i:i + 1])[0])

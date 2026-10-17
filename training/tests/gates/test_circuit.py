"""Tests for the variational quantum gate (dentseg.gates.quantum.circuit)."""
import numpy as np
import pytest
import torch

from dentseg.gates.quantum.circuit import QuantumGate


def phi_numel(gate):
    return gate.phi.numel()


def qiskit_z0(n, phi, angles):
    """Reference: the ansatz of the spec built with Qiskit, ⟨Z_0⟩ via Statevector."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp, Statevector

    qc = QuantumCircuit(n)
    for k in range(n):
        qc.ry(float(angles[k]), k)
    for layer in range(phi.shape[0]):
        for k in range(n):
            qc.ry(float(phi[layer, k, 0]), k)
            qc.rz(float(phi[layer, k, 1]), k)
        for k in range(n - 2, -1, -1):
            qc.cx(k + 1, k)
    return Statevector(qc).expectation_value(SparsePauliOp("I" * (n - 1) + "Z")).real


@pytest.mark.ibm
@pytest.mark.parametrize("n", [2, 3])
def test_circuit_matches_qiskit_ansatz(n):
    pytest.importorskip("qiskit")
    gate = QuantumGate(n, seed=5)
    with torch.no_grad():
        gate.phi.copy_(torch.randn(gate.phi.shape, generator=torch.Generator().manual_seed(n)))
    angles = (torch.rand(16, n, generator=torch.Generator().manual_seed(7)) * 2 - 1) * np.pi
    z = gate(angles.double()).detach()
    for i in range(16):
        assert z[i].item() == pytest.approx(qiskit_z0(n, gate.phi.detach().numpy(), angles[i].numpy()), abs=1e-6)


@pytest.mark.parametrize("n", [2, 3])
def test_every_input_matters(n):
    gate = QuantumGate(n, seed=1)
    with torch.no_grad():
        gate.phi.copy_(torch.randn(gate.phi.shape, generator=torch.Generator().manual_seed(1)))
    a = (torch.rand(1, n, generator=torch.Generator().manual_seed(3)) * 2 - 1).mul(np.pi).requires_grad_()
    gate(a).sum().backward()
    assert (a.grad.abs() > 1e-3).all(), a.grad


def test_output_range_and_shape():
    gate = QuantumGate(3, seed=0)
    n_rows = 3 * 2 ** 20 + 5
    with torch.no_grad():
        z = gate((torch.rand(n_rows, 3) * 2 - 1) * np.pi)
    assert z.shape == (n_rows,) and z.min() >= -1 - 1e-6 and z.max() <= 1 + 1e-6


def test_param_counts():
    from dentseg.gates.classical import MLPGate

    assert phi_numel(QuantumGate(2)) == 8 and phi_numel(QuantumGate(3)) == 12
    assert sum(p.numel() for p in MLPGate().parameters()) == 9


def test_seeded_init_reproducible():
    assert torch.equal(QuantumGate(2, seed=4).phi, QuantumGate(2, seed=4).phi)
    assert not torch.equal(QuantumGate(2, seed=4).phi, QuantumGate(2, seed=5).phi)
    assert QuantumGate(2, seed=0).phi.std().item() < 0.3


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_mps_input_returns_on_mps():
    z = QuantumGate(2)(torch.zeros(10, 2, device="mps"))
    assert z.device.type == "mps" and z.shape == (10,)

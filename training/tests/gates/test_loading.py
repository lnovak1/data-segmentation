"""Tests for building frozen gates from configuration (dentseg.gates.loading)."""
import hashlib

import pytest
import torch

from dentseg.gates.classical import MLPGate
from dentseg.gates.loading import GateLoadError, build_gate
from dentseg.gates.quantum.circuit import QuantumGate
from dentseg.gates.quantum.fourier import FourierGate, save_coefficients


def save(gate, path):
    torch.save(gate.state_dict(), path)
    return path


def test_build_quantum_gate_frozen_with_sha(tmp_path):
    p = save(QuantumGate(2, seed=3), tmp_path / "phi.pt")
    g = build_gate({"kind": "quantum", "n_qubits": 2, "n_layers": 2, "weights": str(p)})
    assert isinstance(g, QuantumGate) and not g.phi.requires_grad
    assert torch.equal(g.phi, QuantumGate(2, seed=3).phi)
    assert g.sha256 == hashlib.sha256(p.read_bytes()).hexdigest() and g.kind == "quantum"


def test_build_mlp_and_fourier_and_identity(tmp_path):
    assert isinstance(build_gate({"kind": "mlp", "weights": str(save(MLPGate(), tmp_path / "m.pt"))}), MLPGate)
    save_coefficients(tmp_path / "c.json", torch.zeros(9, dtype=torch.float64), {})
    g = build_gate({"kind": "fourier", "coefficients": str(tmp_path / "c.json")})
    assert isinstance(g, FourierGate) and g.n_inputs == 2 and g.sha256
    assert build_gate({"kind": "identity"}).n_inputs == 2


def test_fresh_gate_when_weights_null():
    g = build_gate({"kind": "quantum", "n_qubits": 3, "n_layers": 2, "weights": None})
    assert g.phi.requires_grad and g.sha256 is None


def test_build_gate_errors(tmp_path):
    with pytest.raises(GateLoadError, match="missing.pt"):
        build_gate({"kind": "quantum", "n_qubits": 2, "n_layers": 2, "weights": str(tmp_path / "missing.pt")})
    p = save(QuantumGate(2), tmp_path / "two.pt")
    with pytest.raises(GateLoadError, match="two.pt"):
        build_gate({"kind": "quantum", "n_qubits": 3, "n_layers": 2, "weights": str(p)})
    with pytest.raises(GateLoadError, match="two.pt"):
        build_gate({"kind": "quantum", "n_qubits": 2, "n_layers": 2, "weights": str(p), "sha256": "0" * 64})
    with pytest.raises(GateLoadError, match="nope"):
        build_gate({"kind": "nope"})

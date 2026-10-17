"""Tests for the classical control gate (dentseg.gates.classical)."""
import torch

from dentseg.gates.base import IdentityGate
from dentseg.gates.classical import MLPGate


def test_mlp_gate_shape_range_and_seed():
    g = MLPGate(seed=0)
    z = g(torch.randn(100, 2) * 3)
    assert z.shape == (100,) and (z.abs() <= 1).all()
    assert torch.equal(MLPGate(seed=0)(torch.ones(3, 2)), MLPGate(seed=0)(torch.ones(3, 2)))


def test_identity_gate_is_zero():
    assert torch.equal(IdentityGate()(torch.randn(4, 2)), torch.zeros(4))

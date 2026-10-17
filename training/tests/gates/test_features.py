"""Tests for turning Celo2's per-element quantities into gate input angles."""
import math

import torch

from dentseg.gates.features import gate_angles, rms_normalise, to_angles


def test_angles_range_and_zero_safe():
    zeros = to_angles(rms_normalise(torch.zeros(5, 4)))
    assert torch.equal(zeros, torch.zeros(5, 4))
    a = to_angles(rms_normalise(torch.randn(1000) * 50))
    assert torch.isfinite(a).all() and (a.abs() < math.pi).all()


def test_gate_angles_column_order():
    step, grad, mom = torch.full((2, 3), 1.0), torch.full((2, 3), -1.0), torch.full((2, 3), 0.0)
    a3 = gate_angles(step, grad, mom, 3)
    assert a3.shape == (6, 3)
    assert torch.allclose(a3[:, 0], torch.full((6,), math.pi / 2)) and torch.allclose(a3[:, 1], torch.full((6,), -math.pi / 2))
    assert torch.equal(a3[:, 2], torch.zeros(6))
    assert torch.equal(gate_angles(step, grad, mom, 2), a3[:, :2])

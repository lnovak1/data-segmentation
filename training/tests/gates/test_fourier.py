"""Tests for the circuit's exact Fourier form (dentseg.gates.quantum.fourier)."""
import math

import pytest
import torch

from dentseg.gates.quantum.circuit import QuantumGate
from dentseg.gates.quantum.fourier import (FourierGate, angle_grid, fit_coefficients, fit_report, fourier_features,
                                           load_coefficients, save_coefficients)


def random_gate(n, seed=3):
    g = QuantumGate(n, seed=seed)
    with torch.no_grad():
        g.phi.copy_(torch.randn(g.phi.shape, generator=torch.Generator().manual_seed(seed)))
    return g


@pytest.mark.parametrize("n", [2, 3])
def test_circuit_is_exact_trig_polynomial(n):
    g = random_gate(n)
    grid = angle_grid(n)
    c = fit_coefficients(grid, g(grid.double()).detach())
    assert c.numel() == 3 ** n
    held = (torch.rand(4096, n, generator=torch.Generator().manual_seed(9)) * 2 - 1) * math.pi
    torch.testing.assert_close(FourierGate(c)(held).double(), g(held.double()).detach(), atol=1e-6, rtol=0)


def test_feature_order_qubit0_fastest():
    a = torch.tensor([[0.3, -1.1]], dtype=torch.float64)
    f = fourier_features(a)[0]
    assert f[1].item() == pytest.approx(math.cos(0.3)) and f[3].item() == pytest.approx(math.cos(-1.1))
    assert f[5].item() == pytest.approx(math.sin(0.3) * math.cos(-1.1))


def test_fit_report_on_noisy_data():
    g = random_gate(2)
    grid = angle_grid(2).double()
    clean = g(grid).detach()
    noisy = clean + torch.randn(clean.shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 0.02
    c = fit_coefficients(grid, noisy)
    rep = fit_report(grid, noisy, c, z_reference=clean, coeffs_reference=fit_coefficients(grid, clean))
    assert rep["r2"] > 0.95 and rep["rmse_vs_reference"] == pytest.approx(0.02, abs=0.005)
    assert rep["coef_l2_distance"] < 0.05 and rep["rmse_fit"] < 0.03


def test_coefficients_round_trip(tmp_path):
    c = torch.arange(9, dtype=torch.float64) / 10
    save_coefficients(tmp_path / "c.json", c, {"source": "test"})
    c2, meta = load_coefficients(tmp_path / "c.json")
    assert torch.equal(c, c2) and meta == {"source": "test"} and FourierGate(c2).n_inputs == 2


def test_grid_shapes():
    assert angle_grid(2).shape == (256, 2) and angle_grid(3).shape == (512, 3)
    g = angle_grid(2)
    assert g[1, 0] > g[0, 0] and g[1, 1] == g[0, 1]  # qubit 0 varies fastest

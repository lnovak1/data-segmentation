"""Tests for the PyTorch port of Celo2 that need no JAX (dentseg.optimizers.celo2)."""
import pytest
import torch

from dentseg.optimizers import build_optimizer
from dentseg.optimizers.celo2 import Celo2, UpdateContext, factored_dims, from_jax_layout, to_jax_layout
from dentseg.optimizers.celo2_checkpoint import THETA_SHA256


@pytest.mark.parametrize("shape", [(32, 24), (16, 8, 3, 3), (1, 16, 3, 3), (8, 4, 1, 1), (4, 2, 5)])
def test_layout_round_trip(shape):
    t = torch.randn(shape)
    assert torch.equal(from_jax_layout(to_jax_layout(t)), t)


def test_conv_layout():
    assert to_jax_layout(torch.zeros(16, 8, 3, 3)).shape == (3, 3, 8, 16)


def test_factored_dims_stable_ties():
    assert factored_dims((3, 3, 16, 16)) == (2, 3) and factored_dims((5,)) is None


def test_adamw_branch_matches_torch_adamw(fake_theta):
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(16))
    p2 = torch.nn.Parameter(p1.detach().clone())
    a = Celo2([p1], lr=1e-3, weight_decay=0.1, theta=fake_theta)
    b = torch.optim.AdamW([p2], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    for _ in range(20):
        g = torch.randn(16)
        p1.grad, p2.grad = g.clone(), g.clone()
        a.step()
        b.step()
    torch.testing.assert_close(p1.detach(), p2.detach(), rtol=1e-6, atol=1e-7)


def test_state_shapes(fake_theta):
    p = torch.nn.Parameter(torch.randn(16, 8, 3, 3))
    opt = Celo2([p], lr=1e-3, theta=fake_theta)
    p.grad = torch.randn_like(p)
    opt.step()
    st = opt.state[p]
    assert st["mom"].shape == (3, 3, 8, 16, 3) and st["rms"].shape == (3, 3, 8, 16, 1)
    assert st["v_row"].shape == (3, 3, 8, 3) and st["v_col"].shape == (3, 3, 16, 3)


@pytest.mark.parametrize("shape", [(1, 16, 3, 3), (8, 4, 1, 1), (10, 20)])
def test_steps_finite_and_move_params(fake_theta, shape):
    torch.manual_seed(1)
    p = torch.nn.Parameter(torch.randn(shape) * 0.1)
    start = p.detach().clone()
    opt = Celo2([p], lr=1e-3, weight_decay=0.1, theta=fake_theta)
    for _ in range(5):
        p.grad = torch.randn_like(p) * 0.05
        opt.step()
    assert torch.isfinite(p).all() and not torch.equal(p.detach(), start)


def test_normalised_update_rms(fake_theta):
    torch.manual_seed(2)
    p = torch.nn.Parameter(torch.randn(16, 8, 3, 3))
    old = p.detach().clone()
    opt = Celo2([p], lr=1e-3, weight_decay=0.0, theta=fake_theta)
    p.grad = torch.randn_like(p)
    opt.step()
    rms = ((old - p.detach()) / 1e-3).pow(2).mean().sqrt()
    assert rms.item() == pytest.approx(1.0, abs=0.05)


def test_post_update_default_is_identity(fake_theta):
    class Cloning(Celo2):
        def post_update(self, step: torch.Tensor, ctx: UpdateContext) -> torch.Tensor:
            assert ctx.grad.shape == step.shape == ctx.mom.shape
            return step.clone()

    torch.manual_seed(3)
    p1 = torch.nn.Parameter(torch.randn(8, 4, 3, 3))
    p2 = torch.nn.Parameter(p1.detach().clone())
    a, b = Celo2([p1], lr=1e-3, weight_decay=0.1, theta=fake_theta), Cloning([p2], lr=1e-3, weight_decay=0.1,
                                                                             theta=fake_theta)
    for _ in range(5):
        g = torch.randn_like(p1)
        p1.grad, p2.grad = g.clone(), g.clone()
        a.step()
        b.step()
    assert torch.equal(p1.detach(), p2.detach())


def test_provenance_names_official_weights(fake_theta):
    assert Celo2([torch.nn.Parameter(torch.zeros(2, 2))], lr=1e-3, theta=fake_theta).provenance() == {
        "celo2_theta_sha256": "custom"}
    assert THETA_SHA256  # the official run reports this value (theta=None)


def test_dispatch_builds_celo2(fake_theta, monkeypatch):
    import dentseg.optimizers.celo2 as celo2_module
    monkeypatch.setattr(celo2_module, "load_theta", lambda path=None: fake_theta)
    opt = build_optimizer(torch.nn.Conv2d(3, 4, 3), {"name": "celo2", "lr": 1e-4, "weight_decay": 0.1,
                                                     "orthogonalize": True, "adam_betas": [0.9, 0.95],
                                                     "adam_eps": 1e-8})
    assert isinstance(opt, Celo2) and opt.provenance() == {"celo2_theta_sha256": THETA_SHA256}

"""Tests for Celo2 followed by a frozen gate (dentseg.optimizers.gated_celo2)."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from dentseg.gates.base import Gate, IdentityGate
from dentseg.gates.classical import MLPGate
from dentseg.gates.quantum.circuit import QuantumGate
from dentseg.gates.quantum.fourier import save_coefficients
from dentseg.optimizers import build_optimizer
from dentseg.optimizers.celo2 import Celo2, to_jax_layout
from dentseg.optimizers.gated_celo2 import GatedCelo2, restore_rms

REPO = Path(__file__).resolve().parents[3]


class ConstGate(Gate):
    def __init__(self, z):
        super().__init__()
        self.z = z

    def forward(self, angles):
        return torch.full((angles.shape[0],), self.z, dtype=angles.dtype, device=angles.device)


def run(opt_cls, shapes, steps, seed=0, **kw):
    torch.manual_seed(seed)
    params = [torch.nn.Parameter(torch.randn(s) * 0.1) for s in shapes]
    opt = opt_cls(params, lr=1e-3, **kw)
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        for p in params:
            p.grad = torch.randn(p.shape, generator=g) * 0.05
        opt.step()
    return params, opt


SHAPES = [(8, 4, 3, 3), (16,)]


def test_no_gate_is_bit_identical_to_celo2(fake_theta):
    a, _ = run(Celo2, SHAPES, 20, weight_decay=0.1, theta=fake_theta)
    b, _ = run(GatedCelo2, SHAPES, 20, weight_decay=0.1, theta=fake_theta, gate=None)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_identity_gate_close_to_celo2(fake_theta):
    a, _ = run(Celo2, SHAPES, 20, weight_decay=0.1, theta=fake_theta)
    b, _ = run(GatedCelo2, SHAPES, 20, weight_decay=0.1, theta=fake_theta, gate=IdentityGate())
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-8)


def test_gated_update_unit_rms_and_no_sign_flip(fake_theta):
    shape = (16, 8, 3, 3)
    torch.manual_seed(5)
    p0 = torch.randn(shape) * 0.1
    grad = torch.randn(shape) * 0.05
    deltas = []
    for opt_cls, kw in ((Celo2, {}), (GatedCelo2, {"gate": QuantumGate(2, seed=0)})):
        p = torch.nn.Parameter(p0.clone())
        opt = opt_cls([p], lr=1e-3, weight_decay=0.0, theta=fake_theta, **kw)
        p.grad = grad.clone()
        opt.step()
        deltas.append((p0 - p.detach()) / 1e-3)
    plain, gated = deltas
    rms = to_jax_layout(gated).pow(2).mean(dim=(-2, -1)).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-5, rtol=0)
    nonzero = gated.abs() > 1e-6
    assert torch.equal(torch.sign(gated[nonzero]), torch.sign(plain[nonzero]))


@pytest.mark.parametrize("z", [-1.0, -1.0 + 1e-7])
def test_near_zero_slice_is_finite(fake_theta, z):
    p = torch.nn.Parameter(torch.randn(1, 16, 3, 3))
    before = p.detach().clone()
    opt = GatedCelo2([p], lr=1e-3, weight_decay=0.0, theta=fake_theta, gate=ConstGate(z))
    p.grad = torch.randn_like(p)
    opt.step()
    delta = to_jax_layout((before - p.detach()) / 1e-3)
    assert torch.isfinite(delta).all()
    rms = delta.pow(2).mean(dim=(-2, -1)).sqrt()
    assert (rms <= 1 + 1e-3).all()
    if z == -1.0:
        assert torch.equal(delta, torch.zeros_like(delta))


def test_zero_and_none_grads(fake_theta):
    a = torch.nn.Parameter(torch.randn(4, 4, 3, 3))
    b = torch.nn.Parameter(torch.randn(4, 4, 3, 3))
    b_before = b.detach().clone()
    opt = GatedCelo2([a, b], lr=1e-3, weight_decay=0.1, theta=fake_theta, gate=QuantumGate(3))
    a.grad = torch.zeros_like(a)
    opt.step()
    assert torch.isfinite(a).all() and torch.equal(b.detach(), b_before)


def test_1d_params_untouched_by_gate(fake_theta):
    a, _ = run(Celo2, [(16,)], 10, weight_decay=0.1, theta=fake_theta)
    b, _ = run(GatedCelo2, [(16,)], 10, weight_decay=0.1, theta=fake_theta, gate=ConstGate(0.9))
    assert torch.equal(a[0], b[0])


def test_restore_rms():
    x = torch.randn(3, 5, 7) * 4
    torch.testing.assert_close(restore_rms(x).pow(2).mean(dim=(-2, -1)), torch.ones(3), atol=1e-5, rtol=0)


def test_stats_provenance_snapshot(fake_theta, tmp_path):
    p = torch.nn.Parameter(torch.randn(8, 4, 3, 3))
    gate = QuantumGate(2)
    gate.kind, gate.sha256 = "quantum", "abc"
    opt = GatedCelo2([p], lr=1e-3, theta=fake_theta, gate=gate, param_names={p: "enc.conv1.weight"})
    for frac in (0.0, 0.5):
        p.grad = torch.randn_like(p)
        opt.step()
        opt.save_snapshot(tmp_path, frac)
    stats = opt.stats()
    assert set(stats) == {"s_mean", "s_std", "frac_s_below_0_5", "frac_s_above_1_5"} and 0 <= stats["s_mean"] <= 2
    assert opt.provenance() == {"gate_kind": "quantum", "gate_n_inputs": 2, "gate_sha256": "abc",
                                "celo2_theta_sha256": "custom"}
    hist = np.load(tmp_path / "gate_hist.npz")
    assert set(hist.files) == {"f000__enc.conv1.weight", "f050__enc.conv1.weight"}
    assert hist["f050__enc.conv1.weight"].shape == (40,) and hist["f050__enc.conv1.weight"].sum() == p.numel()


def write_gate_files(tmp_path):
    files = {}
    for name, gate in (("q2", QuantumGate(2)), ("q3", QuantumGate(3)), ("mlp", MLPGate())):
        files[name] = tmp_path / f"{name}.pt"
        torch.save(gate.state_dict(), files[name])
    files["coef"] = tmp_path / "fourier_hw.json"
    save_coefficients(files["coef"], torch.zeros(9, dtype=torch.float64), {})
    return files


def gate_override(arm, files):
    return {"celo2_q2": f"optim.gate.weights={files['q2']}", "celo2_q3": f"optim.gate.weights={files['q3']}",
            "celo2_mlp": f"optim.gate.weights={files['mlp']}",
            "celo2_qibm": f"optim.gate.coefficients={files['coef']}"}[arm]


ARMS = ["celo2_q2", "celo2_q3", "celo2_mlp", "celo2_qibm"]


@pytest.mark.parametrize("arm", ARMS)
def test_dispatch_and_configs_parse(arm, fake_theta, tmp_path, monkeypatch):
    import dentseg.optimizers.celo2 as celo2_module
    from dentseg.config import load_config

    monkeypatch.setattr(celo2_module, "load_theta", lambda path=None: fake_theta)
    files = write_gate_files(tmp_path)
    cfg = load_config(REPO / "training/configs/base.yaml", REPO / f"training/configs/optim/{arm}.yaml",
                      [gate_override(arm, files)])
    assert cfg["optim"]["arm"] == arm and cfg["optim"]["weight_decay"] == 0.1
    opt = build_optimizer(torch.nn.Conv2d(3, 4, 3), cfg["optim"])
    assert isinstance(opt, GatedCelo2) and all(not q.requires_grad for q in opt.gate.parameters())


@pytest.mark.parametrize("arm", ARMS)
def test_train_smoke_gated_arms(arm, synthetic_dataset, fake_theta, tmp_path, monkeypatch):
    import csv

    import dentseg.optimizers.celo2 as celo2_module
    from dentseg.config import load_config
    from dentseg.train import train

    monkeypatch.setattr(celo2_module, "load_theta", lambda path=None: fake_theta)
    files = write_gate_files(tmp_path)
    cfg = load_config(REPO / "training/configs/base.yaml", REPO / f"training/configs/optim/{arm}.yaml", [
        gate_override(arm, files), f"data.root={synthetic_dataset}", "data.cache=cache_128", "data.crop=32",
        "train.epochs=1", "train.batch_size=2", "train.num_workers=0", "train.device=cpu",
        "model.encoder_weights=null", f"output.runs_dir={tmp_path / 'runs'}",
        f"output.results_dir={tmp_path / 'results'}"])
    run_dir = tmp_path / "run"
    train(cfg, run_dir, "smoke")
    assert (run_dir / "DONE.json").exists() and (run_dir / "optimizer_stats.csv").exists()
    assert (run_dir / "gate_hist.npz").exists()
    with open(tmp_path / "results/index.csv") as f:
        assert list(csv.DictReader(f))[-1]["optimizer"] == arm

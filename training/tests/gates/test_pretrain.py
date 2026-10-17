"""Tests for hypergradient pre-training of the gates (dentseg.gates.pretrain)."""
import csv

import pytest
import torch

from dentseg.gates.classical import MLPGate
from dentseg.gates.pretrain import pretrain_gate, surrogate_hyperloss
from dentseg.gates.quantum.circuit import QuantumGate
from dentseg.optimizers.gated_celo2 import restore_rms


def check_hypergradient(gate):
    """Analytic ∂L(θ')/∂φ via the surrogate vs central finite differences, in float64."""
    gate = gate.double()
    g = torch.Generator().manual_seed(0)
    shape, lr = (3, 3, 4, 5), 0.05
    theta = torch.randn(shape, generator=g, dtype=torch.float64)
    target = torch.randn(shape, generator=g, dtype=torch.float64)
    step = torch.randn(shape, generator=g, dtype=torch.float64)
    angles = (torch.rand(step.numel(), gate.n_inputs, generator=g, dtype=torch.float64) * 2 - 1) * 3.1

    def loss_after(gate_):
        z = gate_(angles)
        new = theta - lr * restore_rms(step * (1 + z).view_as(step))
        return 0.5 * (new - target).square().sum(), new

    with torch.no_grad():
        _, new = loss_after(gate)
    next_grad = (new - target).detach()
    gate.zero_grad()
    surrogate_hyperloss(gate, angles, step, next_grad, lr).backward()
    analytic = torch.cat([p.grad.reshape(-1) for p in gate.parameters()])

    h, numeric = 1e-6, []
    params = list(gate.parameters())
    for p in params:
        flat = p.data.view(-1)
        for i in range(flat.numel()):
            old = flat[i].item()
            flat[i] = old + h
            plus = loss_after(gate)[0].item()
            flat[i] = old - h
            minus = loss_after(gate)[0].item()
            flat[i] = old
            numeric.append((plus - minus) / (2 * h))
    torch.testing.assert_close(analytic, torch.tensor(numeric, dtype=torch.float64), rtol=1e-3, atol=1e-9)


def test_hypergradient_matches_finite_differences():
    gate = QuantumGate(2, seed=0)
    with torch.no_grad():
        gate.phi.copy_(torch.randn(gate.phi.shape, generator=torch.Generator().manual_seed(4)))
    check_hypergradient(gate)


def test_mlp_gate_hypergradient_matches_fd():
    check_hypergradient(MLPGate(seed=2))


GATE_CFG = {"kind": "quantum", "n_qubits": 2, "n_layers": 2, "weights": None}
TINY = dict(crop=32, long_side=128, encoder_weights=None, device="cpu", batch_size=2)


def test_refuses_non_train_split(synthetic_dataset, tmp_path):
    with pytest.raises(ValueError, match="train split"):
        pretrain_gate(GATE_CFG, synthetic_dataset, tmp_path, split="val")


def test_pretrain_smoke_writes_outputs(synthetic_dataset, tmp_path, fake_theta, monkeypatch):
    import dentseg.optimizers.celo2 as celo2_module
    monkeypatch.setattr(celo2_module, "load_theta", lambda path=None: fake_theta)
    out = tmp_path / "gates" / "celo2_q2"
    pretrain_gate(GATE_CFG, synthetic_dataset, out, episodes=2, steps=3, **TINY)
    for name in ("phi.pt", "phi.sha256", "config.yaml", "pretrain_log.csv", "fourier_sim.json"):
        assert (out / name).exists(), name
    phi = torch.load(out / "phi.pt", weights_only=True)["phi"]
    assert not torch.equal(phi, QuantumGate(2, seed=0).phi.detach())
    with open(out / "pretrain_log.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and set(rows[0]) == {"episode", "step", "loss", "hyper_J", "hypergrad_norm", "s_mean",
                                               "s_std"}


def test_resume_skips_finished_episodes(synthetic_dataset, tmp_path, fake_theta, monkeypatch):
    import dentseg.gates.pretrain as pretrain
    import dentseg.optimizers.celo2 as celo2_module
    monkeypatch.setattr(celo2_module, "load_theta", lambda path=None: fake_theta)
    out = tmp_path / "g"
    pretrain_gate(GATE_CFG, synthetic_dataset, out, episodes=1, steps=2, **TINY)
    ran = []
    real = pretrain._run_episode
    monkeypatch.setattr(pretrain, "_run_episode", lambda episode, *a, **k: (ran.append(episode), real(episode, *a, **k))[1])
    pretrain_gate(GATE_CFG, synthetic_dataset, out, episodes=2, steps=2, **TINY)
    assert ran == [1]
    with open(out / "pretrain_log.csv") as f:
        assert [r["episode"] for r in csv.DictReader(f)] == ["0", "0", "1", "1"]

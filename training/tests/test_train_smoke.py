"""Smoke tests of the optimizer-agnostic training loop on the synthetic dataset."""
import csv
import json
from pathlib import Path

import pytest
import torch

import dentseg.train
from dentseg.config import load_config
from dentseg.train import train

REPO = Path(__file__).resolve().parents[2]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def smoke_cfg(data_root, tmp_path, optim_file, extra=()):
    return load_config(REPO / "training/configs/base.yaml", REPO / "training/configs/optim" / optim_file, [
        f"data.root={data_root}", "data.cache=cache_128", "data.crop=32", "train.epochs=1", "train.batch_size=2",
        "train.num_workers=0", "train.device=cpu", "model.encoder_weights=null",
        f"output.runs_dir={tmp_path / 'runs'}", f"output.results_dir={tmp_path / 'results'}", *extra])


@pytest.fixture
def offline_celo2(monkeypatch, fake_theta):
    import dentseg.optimizers.celo2 as celo2_module
    monkeypatch.setattr(celo2_module, "load_theta", lambda path=None: fake_theta)


@pytest.mark.parametrize("optim", ["adamw", "celo2"])
def test_train_smoke(synthetic_dataset, optim, tmp_path, offline_celo2):
    cfg = smoke_cfg(synthetic_dataset, tmp_path, f"{optim}.yaml")
    run_dir = tmp_path / "run"
    summary = train(cfg, run_dir, "smoke")
    assert (run_dir / "DONE.json").exists() and len(read_csv(run_dir / "epochs.csv")) == 1
    assert {"grad_norm", "update_norm", "opt_step_ms", "fwd_bwd_ms"} <= set(read_csv(run_dir / "steps.csv")[0])
    assert read_csv(tmp_path / "results/index.csv")[-1]["optimizer"] == optim
    assert summary["epochs"] == 1 and 0.0 <= summary["best_val_dice"] <= 1.0
    env = json.loads((run_dir / "env.json").read_text())
    assert {"torch", "smp", "numpy", "device", "git_commit", "seed"} <= set(env)
    if optim == "celo2":
        from dentseg.optimizers.celo2_checkpoint import THETA_SHA256
        assert env["optimizer_provenance"] == {"celo2_theta_sha256": THETA_SHA256}


class ProtocolSGD(torch.optim.SGD):
    """A dummy optimizer implementing the optional protocol."""

    snapshots: list = []

    def provenance(self):
        return {"dummy": "yes"}

    def stats(self):
        return {"s_mean": 1.0}

    def save_snapshot(self, run_dir, fraction):
        ProtocolSGD.snapshots.append(fraction)
        (Path(run_dir) / f"snap_{round(fraction * 100):03d}.txt").write_text("x")


def test_optional_optimizer_protocol(synthetic_dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(dentseg.train, "build_optimizer",
                        lambda model, cfg: ProtocolSGD(model.parameters(), lr=1e-3))
    cfg = smoke_cfg(synthetic_dataset, tmp_path, "adamw.yaml", ["train.epochs=2"])
    run_dir = tmp_path / "run"
    ProtocolSGD.snapshots = []
    train(cfg, run_dir, "smoke")
    assert json.loads((run_dir / "env.json").read_text())["optimizer_provenance"] == {"dummy": "yes"}
    assert read_csv(run_dir / "optimizer_stats.csv")[0] == {"step": "1", "s_mean": "1.0"}
    assert ProtocolSGD.snapshots == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_train_module_is_optimizer_agnostic():
    src = Path(dentseg.train.__file__).read_text().lower()
    for word in ("adamw", "celo2", "quantum", "gate", "qiskit"):
        assert word not in src, word

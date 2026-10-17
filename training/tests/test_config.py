"""Tests for configuration loading and the Dice + BCE loss."""
import torch
import yaml

from dentseg.config import load_config
from dentseg.losses import DiceBCELoss


def test_config_merge_and_overrides(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({"train": {"epochs": 60, "seed": 0}, "data": {"crop": 512}}))
    optim = tmp_path / "o.yaml"
    optim.write_text(yaml.safe_dump({"name": "adamw", "lr": 1e-4}))
    cfg = load_config(base, optim, ["optim.lr=0.001", "train.epochs=3", "data.root=/x/y"])
    assert cfg["optim"] == {"name": "adamw", "lr": 0.001}
    assert cfg["train"] == {"epochs": 3, "seed": 0} and isinstance(cfg["train"]["epochs"], int)
    assert cfg["data"] == {"crop": 512, "root": "/x/y"}


def test_loss_finite_on_empty_masks():
    loss = DiceBCELoss()
    logits = torch.randn(2, 1, 8, 8)
    assert torch.isfinite(loss(logits, torch.zeros(2, 1, 8, 8)))
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 2:5, 2:5] = 1
    perfect = (target * 2 - 1) * 20
    assert loss(perfect, target).item() < 0.05


def test_loss_ignores_masked_pixels():
    loss = DiceBCELoss()
    target = torch.zeros(1, 1, 4, 4)
    target[..., :2] = 1
    logits = (target * 2 - 1) * 20
    noisy = logits.clone()
    noisy[..., 3] = 20  # wrong where we will ignore
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[..., 3] = False
    assert loss(noisy, target, valid).item() < 0.05

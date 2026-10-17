"""Tests for the AdamW module and the single optimizer dispatch point."""
import pytest
import torch

from dentseg.optimizers import build_optimizer


def test_build_adamw_hyperparameters():
    opt = build_optimizer(torch.nn.Linear(3, 2), {"name": "adamw", "lr": 1e-4, "weight_decay": 0.01,
                                                  "betas": [0.9, 0.999], "eps": 1e-8})
    assert isinstance(opt, torch.optim.AdamW) and opt.defaults["betas"] == (0.9, 0.999)
    assert opt.defaults["weight_decay"] == 0.01


def test_unknown_optimizer():
    with pytest.raises(ValueError):
        build_optimizer(torch.nn.Linear(3, 2), {"name": "sgd", "lr": 1.0, "weight_decay": 0.0})

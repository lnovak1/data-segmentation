"""Tests for the shared warmup + cosine learning-rate schedule."""
import pytest
import torch

from dentseg.schedule import build_scheduler, warmup_cosine_factor


def test_warmup_then_cosine():
    T, W = 1000, 50
    assert warmup_cosine_factor(0, T) == pytest.approx(1 / W)
    assert warmup_cosine_factor(W - 1, T) == pytest.approx(1.0) and warmup_cosine_factor(W, T) == pytest.approx(1.0)
    assert warmup_cosine_factor(T - 1, T) < 1e-4
    assert all(warmup_cosine_factor(s, T) >= warmup_cosine_factor(s + 1, T) for s in range(W, T - 1))


def test_build_scheduler_scales_lr():
    opt = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    sched = build_scheduler(opt, total_steps=100)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1 * warmup_cosine_factor(0, 100))
    for _ in range(10):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1 * warmup_cosine_factor(10, 100))

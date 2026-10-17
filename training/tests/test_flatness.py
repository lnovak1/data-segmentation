"""Tests for the Hutchinson Hessian-trace flatness diagnostic (dentseg.flatness)."""
import json

import pytest
import torch

from dentseg.flatness import flatness_for_run, hutchinson_trace


def quadratic_problem():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 10, generator=g)
    y = torch.randn(64, 1, generator=g)
    model = torch.nn.Linear(10, 1, bias=False)
    return model, [{"image": x, "mask": y}], lambda out, t: ((out - t) ** 2).mean(), 2 * x.T @ x / 64


def test_trace_of_known_quadratic():
    model, batches, loss_fn, hessian = quadratic_problem()
    mean, sem = hutchinson_trace(model, loss_fn, batches, n_probes=4000, seed=0)
    assert mean == pytest.approx(torch.trace(hessian).item(), rel=0.05) and sem > 0


def test_deterministic_with_seed():
    model, batches, loss_fn, _ = quadratic_problem()
    assert hutchinson_trace(model, loss_fn, batches, 10, seed=3) == hutchinson_trace(model, loss_fn, batches, 10, seed=3)


def test_flatness_for_run_writes_json(trained_run, synthetic_dataset):
    out = flatness_for_run(trained_run, synthetic_dataset, torch.device("cpu"), n_probes=2, n_batches=1)
    saved = json.loads((trained_run / "flatness.json").read_text())
    assert saved == out and set(saved) == {"trace_mean", "trace_sem", "n_probes", "batches"}


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_mps_model_falls_back_to_cpu():
    """MPS's max_pool2d has no double backward; the estimator must still work (on a CPU copy)."""
    import segmentation_models_pytorch as smp

    from dentseg.losses import DiceBCELoss

    torch.manual_seed(0)
    model = smp.Unet("resnet18", encoder_weights=None, classes=1).to("mps")
    batch = [{"image": torch.randn(2, 3, 64, 64), "mask": (torch.rand(2, 1, 64, 64) > 0.9).float()}]
    mean, _ = hutchinson_trace(model, DiceBCELoss(), batch, n_probes=1)
    assert torch.isfinite(torch.tensor(mean)) and next(model.parameters()).device.type == "mps"

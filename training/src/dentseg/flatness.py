"""A flatness diagnostic: the trace of the loss Hessian at the final weights.

Flat minima are associated with better generalisation, and several optimisers (including
noise-injection and sharpness-aware methods) are argued to reach flatter regions. To report
*where* each arm ends up, not only *how well* it scores, we estimate tr(H) of the training
loss at the selected weights with **Hutchinson's estimator** (Hutchinson, Communications in
Statistics — Simulation and Computation, 1990):

    tr(H) = E_v[ vᵀ H v ],     v with independent Rademacher (±1) entries,

where H v is a Hessian–vector product computed by double back-propagation (no Hessian is
ever formed). We average over ``n_probes`` probes and over a few fixed training batches
(the trace is linear, so averaging per-batch traces equals the trace of the averaged
loss) and report the mean and its standard error.

Apple's MPS backend implements max-pooling without a second derivative, so a model on MPS
is probed on a CPU copy (CUDA and CPU support double back-propagation natively).

The model is put in ``eval()`` mode, so BatchNorm uses its running statistics: the Hessian
is that of the function the model actually computes at test time, and the probe does not
change the stored statistics. This number is a diagnostic only (spec 2026-10-17 §8); no
claim in the article rests on it alone.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
import yaml

from dentseg.data.dataset import CariesTrainDataset
from dentseg.data.splits import load_splits
from dentseg.losses import DiceBCELoss
from dentseg.model import build_model


def hutchinson_trace(model: torch.nn.Module, loss_fn, batches: list[dict], n_probes: int = 20,
                     seed: int = 0) -> tuple[float, float]:
    """Mean and standard error of ``vᵀHv`` over ``n_probes`` Rademacher probes (and the batches)."""
    if next(model.parameters()).device.type == "mps":
        model = copy.deepcopy(model).cpu()
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    samples = []
    for _ in range(n_probes):
        v = [(torch.randint(0, 2, p.shape, generator=gen) * 2 - 1).to(device=device, dtype=p.dtype) for p in params]
        total = 0.0
        for batch in batches:
            loss = loss_fn(model(batch["image"].to(device)), batch["mask"].to(device))
            grads = torch.autograd.grad(loss, params, create_graph=True)
            gv = sum((g * vi).sum() for g, vi in zip(grads, v))
            hv = torch.autograd.grad(gv, params)
            total += float(sum((h * vi).sum() for h, vi in zip(hv, v)))
        samples.append(total / len(batches))
    t = torch.tensor(samples, dtype=torch.float64)
    sem = float(t.std(unbiased=True) / math.sqrt(len(samples))) if len(samples) > 1 else float("nan")
    return float(t.mean()), sem


def flatness_for_run(run_dir: Path, data_dir: Path, device: torch.device, n_probes: int = 20,
                     n_batches: int = 4, batch_size: int = 8) -> dict:
    """Estimate tr(H) of the training loss at ``run_dir/best.pt``; write ``flatness.json``."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True)["state_dict"])
    data_dir = Path(data_dir)
    ids = load_splits(data_dir)["train"]
    ds = CariesTrainDataset(data_dir / cfg["data"]["cache"], ids, crop=cfg["data"]["crop"], lesion_crop_prob=0.5)
    gen = torch.Generator().manual_seed(0)
    batches = []
    with torch.random.fork_rng():
        torch.manual_seed(0)  # the crop sampler uses the global RNG; fix it so every run sees the same crops
        for _ in range(n_batches):
            idx = torch.randint(len(ds), (batch_size,), generator=gen).tolist()
            items = [ds[i] for i in idx]
            batches.append({"image": torch.stack([it["image"] for it in items]),
                            "mask": torch.stack([it["mask"] for it in items])})
    loss = DiceBCELoss(cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"])
    mean, sem = hutchinson_trace(model, loss, batches, n_probes=n_probes, seed=0)
    out = {"trace_mean": mean, "trace_sem": sem, "n_probes": n_probes, "batches": n_batches}
    (run_dir / "flatness.json").write_text(json.dumps(out, indent=1))
    return out

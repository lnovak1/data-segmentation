"""The training loop — identical for every arm of the study.

This module never names a specific optimizer. It receives one from
:func:`dentseg.optimizers.build_optimizer` (the only place that knows names) and treats it
as a plain ``torch.optim.Optimizer``. A test enforces this, so whatever differs between
arms is, by construction, the update rule and nothing else.

One run:

1. Seed Python, NumPy and PyTorch and disable cuDNN autotuning (``benchmark = False``). This
   fixes data order, crops and initialisation per seed; it does **not** make CUDA runs
   bit-identical (non-deterministic GPU kernels are allowed for speed), so repeated runs of a
   seed agree closely but not exactly.
2. Load the patient-disjoint splits through :func:`dentseg.data.splits.load_splits`, which
   re-checks that no patient group crosses splits.
3. Train on random crops (:class:`~dentseg.data.dataset.CariesTrainDataset`) with Dice + BCE,
   the shared warmup–cosine schedule, fp32.
4. Every step, log the loss, the global gradient norm ‖g‖, the global update norm
   ‖θ_{t+1} − θ_t‖ and, separately, the forward/backward and optimizer-step times.
5. Every epoch, validate on whole validation images and log micro Dice/IoU/precision/recall
   (counts summed over all val pixels at cache resolution, threshold 0.5). The best epoch by
   val Dice is checkpointed (``best.pt``).

Optional optimizer protocol (looked up with ``getattr``): ``provenance()`` is stored in
``env.json``; ``stats()`` is logged every 50 steps; ``save_snapshot(run_dir, fraction)`` is
called after the first step and at 25, 50, 75 and 100 % of training.

A run whose loss becomes NaN or infinite stops at once (``DONE.json`` says ``"diverged":
true``) instead of spending its remaining budget; its best checkpoint, if any, is kept.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dentseg.config import load_config
from dentseg.data.dataset import CariesEvalDataset, CariesTrainDataset, make_generator, seed_worker
from dentseg.data.splits import load_splits
from dentseg.data.transforms import build_train_transforms
from dentseg.losses import DiceBCELoss
from dentseg.metrics import PixelCounts, dice, iou, pixel_counts, precision, recall
from dentseg.model import build_model
from dentseg.optimizers import build_optimizer
from dentseg.runlog import RunLogger
from dentseg.schedule import build_scheduler

STATS_EVERY = 50
SNAPSHOT_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def resolve_device(name: str) -> torch.device:
    """``"auto"`` → CUDA if available, else Apple MPS, else CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return 0.0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, loss_fn: DiceBCELoss, device: torch.device,
             threshold: float) -> tuple[float, PixelCounts]:
    """Mean val loss over images and the summed pixel counts at cache resolution."""
    model.eval()
    total = PixelCounts(0, 0, 0, 0)
    losses = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        target = batch["mask"].to(device)
        valid = target != 255
        losses.append(loss_fn(logits, (target == 1).float(), valid).item())
        pred = (torch.sigmoid(logits) >= threshold).cpu().numpy()
        for k in range(pred.shape[0]):
            total = total + pixel_counts(pred[k, 0], batch["mask"][k, 0].numpy())
    model.train()
    return float(np.mean(losses)) if losses else float("nan"), total


def train(cfg: dict, run_dir: Path, stage: str) -> dict:
    """Train one configuration into ``run_dir``; return the summary written to ``DONE.json``."""
    t_start = time.perf_counter()
    tcfg, dcfg = cfg["train"], cfg["data"]
    seed_everything(tcfg["seed"])
    device = resolve_device(tcfg.get("device", "auto"))
    logger = RunLogger(run_dir, cfg, stage)
    logger.add_env("device_resolved", str(device) + (f" ({torch.cuda.get_device_name(device)})"
                                                     if device.type == "cuda" else ""))

    root = Path(dcfg["root"])
    cache = root / dcfg["cache"]
    splits = load_splits(root)
    train_ds = CariesTrainDataset(cache, splits["train"], crop=dcfg["crop"],
                                  lesion_crop_prob=dcfg["lesion_crop_prob"], transforms=build_train_transforms())
    val_ds = CariesEvalDataset(cache, splits["val"])
    bs = tcfg["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=len(train_ds) > bs,
                              num_workers=tcfg["num_workers"], worker_init_fn=seed_worker,
                              generator=make_generator(tcfg["seed"]), persistent_workers=tcfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=tcfg["num_workers"])

    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg["optim"])
    provenance = getattr(optimizer, "provenance", None)
    if provenance is not None:
        logger.add_env("optimizer_provenance", provenance())
    stats_fn = getattr(optimizer, "stats", None)
    snapshot_fn = getattr(optimizer, "save_snapshot", None)

    epochs = tcfg["epochs"]
    total_steps = epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps, tcfg.get("warmup_frac", 0.05))
    snapshot_at = [(f, max(1, round(f * total_steps))) for f in SNAPSHOT_FRACTIONS]
    loss_fn = DiceBCELoss(cfg["loss"]["bce_weight"], cfg["loss"]["dice_weight"])
    params = [p for p in model.parameters() if p.requires_grad]

    best = {"dice": -1.0, "epoch": -1}
    final_dice = float("nan")
    step = 0
    diverged = False
    model.train()
    for epoch in range(epochs):
        if diverged:
            break
        t_epoch = time.perf_counter()
        train_losses, n_images = [], 0
        for batch in train_loader:
            images, masks = batch["image"].to(device), batch["mask"].to(device)
            _sync(device)
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), masks)
            if not torch.isfinite(loss):
                step += 1
                diverged = True
                break
            loss.backward()
            _sync(device)
            t1 = time.perf_counter()
            grad_norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(p.grad) for p in params if p.grad is not None])).item()
            before = [p.detach().clone() for p in params]
            lr = optimizer.param_groups[0]["lr"]
            _sync(device)
            t2 = time.perf_counter()
            optimizer.step()
            _sync(device)
            t3 = time.perf_counter()
            scheduler.step()
            step += 1
            update_norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(p.detach() - b) for p, b in zip(params, before)])).item()
            logger.log_step(step, epoch, lr, loss.item(), grad_norm, update_norm, (t1 - t0) * 1e3, (t3 - t2) * 1e3)
            if stats_fn is not None and (step - 1) % STATS_EVERY == 0:
                logger.log_optimizer_stats(step, stats_fn())
            if snapshot_fn is not None:
                while snapshot_at and step >= snapshot_at[0][1]:
                    snapshot_fn(run_dir, snapshot_at.pop(0)[0])
            train_losses.append(loss.item())
            n_images += images.shape[0]

        if diverged:
            break
        val_loss, counts = validate(model, val_loader, loss_fn, device, tcfg.get("threshold", 0.5))
        final_dice = dice(counts)
        seconds = time.perf_counter() - t_epoch
        logger.log_epoch(epoch, float(np.mean(train_losses)) if train_losses else float("nan"), val_loss,
                         final_dice, iou(counts), precision(counts), recall(counts),
                         optimizer.param_groups[0]["lr"], seconds)
        logger.log_system(epoch, _peak_mem_mb(device), n_images / max(seconds, 1e-9))
        if final_dice > best["dice"]:
            best = {"dice": final_dice, "epoch": epoch}
            if tcfg.get("save_checkpoint", True):
                torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_dice": final_dice},
                           Path(run_dir) / "best.pt")

    summary = {"epochs": epochs, "best_epoch": best["epoch"], "best_val_dice": best["dice"],
               "final_val_dice": final_dice, "total_seconds": time.perf_counter() - t_start, "steps": step,
               "diverged": diverged}
    logger.finish(summary)
    return summary


def default_run_dir(cfg: dict, stage: str) -> Path:
    """``runs/<stage>/<arm>/lr{lr:.3e}_seed{seed}``."""
    optim = cfg["optim"]
    return (Path(cfg["output"]["runs_dir"]) / stage / optim.get("arm", optim["name"])
            / f"lr{optim['lr']:.3e}_seed{cfg['train']['seed']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train one configuration of the study.")
    parser.add_argument("--config", type=Path, default=Path("training/configs/base.yaml"))
    parser.add_argument("--optim", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.optim, args.set)
    print(train(cfg, args.run_dir or default_run_dir(cfg, args.stage), args.stage))


if __name__ == "__main__":
    main()

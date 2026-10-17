"""Pre-train a gate once, by hypergradient descent, on a train-split proxy task; then freeze it.

The gate is pre-trained so that the study can use it the way it uses Celo2: as a fixed,
pretrained component (spec 2026-10-17 §5). Celo2 itself stays frozen here; only the gate's
few weights φ (8 or 12 circuit angles, or the 9 MLP weights) are learned.

The meta-objective — hypergradient descent
------------------------------------------
Following Baydin et al., "Online Learning Rate Adaptation with Hypergradient Descent"
(ICLR 2018), which adapts the learning rate by differentiating the loss *after* a step with
respect to the step's hyperparameter, we differentiate with respect to φ instead. One
training step is

    θ_{t+1} = θ_t − η · (ũ_t(φ) + wd · θ_t),     ũ_t(φ) = restore_rms(u_t ⊙ (1 + gate_φ(a_t)))

so the loss after the step depends on φ through ũ_t, and

    ∂L(θ_{t+1}) / ∂φ = −η · ⟨ ∇L(θ_{t+1}) , ∂ũ_t / ∂φ ⟩.

∇L(θ_{t+1}) is exactly the gradient computed at the *next* step, which training computes
anyway, so the hypergradient costs no extra forward or backward pass through the network —
only a backward pass through the small gate. We implement it through the scalar surrogate

    J(φ) = −η · Σ ( ∇L(θ_{t+1}) ⊙ ũ_t(φ) ),      with ∇L(θ_{t+1}) held constant,

whose gradient is the hypergradient (:func:`surrogate_hyperloss`; checked against finite
differences in the tests). Memory: storing the gate's autograd graph for all ~14M elements ×
8 amplitudes would not fit in 12 GB, so each tensor's gated step is **recomputed** from the
stored angles and un-gated step when the next gradient is known, and back-propagated one
tensor at a time.

Limitation (stated in the article): this is a one-step horizon, which is known to be
myopic — the short-horizon bias of Wu et al., ICLR 2018. Full meta-training with
Persistent Evolution Strategies, as used for Celo2, was outside the time budget.

The proxy task
--------------
The same UNet-ResNet18 from ImageNet weights, on the **train split only** (val and test are
never seen; enforced here), at a 768-px long side with 256-px crops and batch 8: 4 episodes
of 1,000 steps, each from a fresh model with its own seed, Celo2 at lr 1e-4 and wd 0.1 with
the shared warmup–cosine schedule per episode. φ is updated with Adam (lr 1e-2), its
gradient clipped to norm 1. The gate (and the meta-optimiser) carry over between episodes.

Outputs (``gates/<arm>/``): ``phi.pt`` + ``phi.sha256``, ``config.yaml``, ``pretrain_log.csv``,
per-episode checkpoints (a rerun resumes after the last finished episode), and for quantum
gates ``fourier_sim.json`` — the circuit's 3^d Fourier coefficients fitted from the simulator.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from dentseg.data.cache import build_cache
from dentseg.data.dataset import CariesTrainDataset, make_generator, seed_worker
from dentseg.data.splits import load_splits
from dentseg.data.transforms import build_train_transforms
from dentseg.gates.base import Gate
from dentseg.gates.loading import build_gate
from dentseg.gates.quantum.circuit import QuantumGate
from dentseg.gates.quantum.fourier import angle_grid, fit_coefficients, fit_report, save_coefficients
from dentseg.losses import DiceBCELoss
from dentseg.model import build_model
from dentseg.optimizers.gated_celo2 import GatedCelo2, restore_rms
from dentseg.runlog import append_csv
from dentseg.schedule import build_scheduler
from dentseg.train import resolve_device, seed_everything

LOG_COLUMNS = ["episode", "step", "loss", "hyper_J", "hypergrad_norm", "s_mean", "s_std"]


def surrogate_hyperloss(gate: Gate, angles: torch.Tensor, step: torch.Tensor, next_grad_jax: torch.Tensor,
                        lr: float) -> torch.Tensor:
    """``J = −lr · Σ(∇L(θ_{t+1}) ⊙ restore_rms(step ⊙ (1 + gate(angles))))``; ∂J/∂φ is the hypergradient."""
    gated = restore_rms(step * (1 + gate(angles).to(step.dtype)).view_as(step))
    return -lr * (next_grad_jax.detach() * gated).sum()


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def _write_log(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _run_episode(episode: int, gate: Gate, meta_opt: torch.optim.Optimizer, loader: DataLoader, steps: int,
                 device: torch.device, settings: dict, log_path: Path) -> None:
    """One episode: a fresh model trained by gated Celo2 while the gate learns from hypergradients."""
    seed_everything(episode)
    model = build_model({"model": {"encoder": "resnet18", "encoder_weights": settings["encoder_weights"]}}).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = GatedCelo2(params, lr=settings["lr"], weight_decay=settings["weight_decay"], gate=gate, record_hyper=True)
    sched = build_scheduler(opt, steps)
    loss_fn = DiceBCELoss()
    batches = iter(loader)
    prev_lr = None
    for t in range(steps):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(batch["image"].to(device)), batch["mask"].to(device))
        loss.backward()
        hyper_j, hyper_norm = float("nan"), float("nan")
        if opt.records:
            meta_opt.zero_grad(set_to_none=True)
            hyper_j = opt.accumulate_hypergradient({p: p.grad for p in params}, prev_lr)
            hyper_norm = float(torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0))
            meta_opt.step()
        prev_lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        stats = opt.stats()
        append_csv(log_path, LOG_COLUMNS, {"episode": episode, "step": t, "loss": float(loss.detach()),
                                           "hyper_J": hyper_j, "hypergrad_norm": hyper_norm,
                                           "s_mean": stats["s_mean"], "s_std": stats["s_std"]})


def pretrain_gate(gate_cfg: dict, data_dir: Path, out_dir: Path, *, split: str = "train", episodes: int = 4,
                  steps: int = 1000, device: str = "auto", crop: int = 256, long_side: int = 768,
                  batch_size: int = 8, lr: float = 1e-4, weight_decay: float = 0.1, meta_lr: float = 1e-2,
                  encoder_weights: str | None = "imagenet", num_workers: int = 0) -> Path:
    """Pre-train the gate described by ``gate_cfg`` (``weights: null``) and write ``out_dir``."""
    if split != "train":
        raise ValueError("gate pre-training may only see the train split")
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(device)
    settings = {"split": split, "episodes": episodes, "steps": steps, "crop": crop, "long_side": long_side,
                "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay, "meta_lr": meta_lr,
                "encoder_weights": encoder_weights, "method": "one-step hypergradient (Baydin et al. 2018)"}
    record = {"gate": {**gate_cfg, "weights": None}, "pretrain": settings}
    existing = list(out_dir.glob("checkpoint_ep*.pt"))
    if existing and (out_dir / "config.yaml").exists():
        old = yaml.safe_load((out_dir / "config.yaml").read_text())
        same = {**old, "pretrain": {k: v for k, v in old["pretrain"].items() if k != "episodes"}} == \
            {**record, "pretrain": {k: v for k, v in settings.items() if k != "episodes"}}
        if not same:
            raise ValueError(f"{out_dir} holds checkpoints made with other settings; refusing to resume. "
                             f"Use a new output folder (or delete the old one deliberately).")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(record, sort_keys=False))

    cache = data_dir / f"cache_{long_side}"
    if not (cache / "meta.json").exists():
        build_cache(data_dir, long_side=long_side)
    train_ids = load_splits(data_dir)["train"]
    dataset = CariesTrainDataset(cache, train_ids, crop=crop, lesion_crop_prob=0.5, transforms=build_train_transforms())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=len(dataset) > batch_size,
                        num_workers=num_workers, worker_init_fn=seed_worker, generator=make_generator(0))

    gate = build_gate({**gate_cfg, "weights": None}).to(dev)
    meta_opt = torch.optim.Adam(gate.parameters(), lr=meta_lr)
    log_path = out_dir / "pretrain_log.csv"
    done = sorted(int(p.stem.removeprefix("checkpoint_ep")) for p in out_dir.glob("checkpoint_ep*.pt"))
    start = 0
    if done:
        ckpt = torch.load(out_dir / f"checkpoint_ep{done[-1]}.pt", map_location=dev, weights_only=True)
        gate.load_state_dict(ckpt["gate"])
        meta_opt.load_state_dict(ckpt["meta_opt"])
        start = done[-1] + 1
    _write_log(log_path, [r for r in _read_log(log_path) if int(r["episode"]) < start])

    for episode in range(start, episodes):
        _run_episode(episode, gate, meta_opt, loader, steps, dev, settings, log_path)
        torch.save({"gate": gate.state_dict(), "meta_opt": meta_opt.state_dict(), "episode": episode},
                   out_dir / f"checkpoint_ep{episode}.pt")

    gate = gate.cpu()
    torch.save(gate.state_dict(), out_dir / "phi.pt")
    (out_dir / "phi.sha256").write_text(hashlib.sha256((out_dir / "phi.pt").read_bytes()).hexdigest() + "\n")
    if isinstance(gate, QuantumGate):
        grid = angle_grid(gate.n_qubits)
        with torch.no_grad():
            z = gate.double()(grid)
        coeffs = fit_coefficients(grid, z)
        save_coefficients(out_dir / "fourier_sim.json", coeffs,
                          {"source": "simulator", "fit": fit_report(grid, z, coeffs), "phi_sha256":
                           (out_dir / "phi.sha256").read_text().strip()})
    return out_dir

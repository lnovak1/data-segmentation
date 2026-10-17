"""Self-describing run folders: everything an article figure needs, written as the run goes.

A run folder (``runs/<stage>/<arm>/lr…_seed…/``) contains:

* ``config.yaml`` — the exact merged configuration;
* ``env.json`` — library versions, device, host, git commit, seed, start time, and the
  optimizer's own provenance (e.g. the SHA-256 of the Celo2 weights or of a gate);
* ``steps.csv`` — per step: lr, loss, global gradient norm, global update norm, and the
  forward/backward and optimizer-step times (so optimizer cost can be compared);
* ``epochs.csv`` — per epoch: train/val loss and val Dice, IoU, precision, recall;
* ``system.csv`` — per epoch: peak memory and throughput;
* ``optimizer_stats.csv`` — optional per-optimizer statistics every 50 steps;
* TensorBoard event files, for live monitoring only;
* ``DONE.json`` — written last; a run without it is unfinished and will be re-run.

When a run finishes, one row is appended to ``results/index.csv`` (append-only). Its
``optimizer`` column holds the study **arm** name (``cfg["optim"]["arm"]``).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import platform
import socket
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

INDEX_COLUMNS = ["run_dir", "stage", "optimizer", "lr", "weight_decay", "seed", "epochs", "best_epoch",
                 "best_val_dice", "final_val_dice", "total_seconds"]
STEP_COLUMNS = ["step", "epoch", "lr", "loss", "grad_norm", "update_norm", "fwd_bwd_ms", "opt_step_ms"]
EPOCH_COLUMNS = ["epoch", "train_loss", "val_loss", "val_dice", "val_iou", "val_precision", "val_recall", "lr",
                 "epoch_seconds"]
SYSTEM_COLUMNS = ["epoch", "peak_mem_mb", "images_per_sec"]


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def append_csv(path: Path, columns: list[str], row: dict) -> None:
    """Append ``row`` to ``path``, writing the header first if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new:
            writer.writeheader()
        writer.writerow({k: row[k] for k in columns})


class RunLogger:
    """Writes one run folder (see the module docstring)."""

    def __init__(self, run_dir: Path, cfg: dict, stage: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.cfg, self.stage = cfg, stage
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        import segmentation_models_pytorch as smp

        self.env = {
            "python": platform.python_version(), "torch": torch.__version__, "smp": smp.__version__,
            "numpy": np.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": cfg.get("train", {}).get("device", "auto"), "hostname": socket.gethostname(),
            "git_commit": _git_commit(), "seed": cfg.get("train", {}).get("seed"), "stage": stage,
            "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        self._write_env()
        self._stats_columns: list[str] | None = None
        self._tb = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(log_dir=str(self.run_dir / "tb"))
        except Exception:  # TensorBoard is a convenience; never fail a run because of it
            self._tb = None

    def _write_env(self) -> None:
        (self.run_dir / "env.json").write_text(json.dumps(self.env, indent=1, default=str))

    def add_env(self, key: str, value) -> None:
        """Add a field to ``env.json`` (e.g. the resolved device or the optimizer's provenance)."""
        self.env[key] = value
        self._write_env()

    def log_step(self, step: int, epoch: int, lr: float, loss: float, grad_norm: float, update_norm: float,
                 fwd_bwd_ms: float, opt_step_ms: float) -> None:
        append_csv(self.run_dir / "steps.csv", STEP_COLUMNS, dict(
            step=step, epoch=epoch, lr=lr, loss=loss, grad_norm=grad_norm, update_norm=update_norm,
            fwd_bwd_ms=fwd_bwd_ms, opt_step_ms=opt_step_ms))

    def log_epoch(self, epoch: int, train_loss: float, val_loss: float, val_dice: float, val_iou: float,
                  val_precision: float, val_recall: float, lr: float, epoch_seconds: float) -> None:
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_dice=val_dice, val_iou=val_iou,
                   val_precision=val_precision, val_recall=val_recall, lr=lr, epoch_seconds=epoch_seconds)
        append_csv(self.run_dir / "epochs.csv", EPOCH_COLUMNS, row)
        if self._tb is not None:
            for k, v in row.items():
                if k != "epoch":
                    self._tb.add_scalar(k, v, epoch)

    def log_system(self, epoch: int, peak_mem_mb: float, images_per_sec: float) -> None:
        append_csv(self.run_dir / "system.csv", SYSTEM_COLUMNS,
                   dict(epoch=epoch, peak_mem_mb=peak_mem_mb, images_per_sec=images_per_sec))

    def log_optimizer_stats(self, step: int, stats: dict) -> None:
        """Append optimizer statistics; columns are fixed by the first call."""
        if self._stats_columns is None:
            self._stats_columns = ["step", *stats.keys()]
        append_csv(self.run_dir / "optimizer_stats.csv", self._stats_columns, {"step": step, **stats})

    def finish(self, summary: dict) -> None:
        """Append the run's row to ``results/index.csv``, then write ``DONE.json``.

        In that order: a crash in between leaves a run without ``DONE.json``, which the sweep
        simply re-runs (a duplicate index row is resolved by keeping the last one), instead of a
        finished run that the index never sees.
        """
        if self._tb is not None:
            self._tb.close()
        optim = self.cfg["optim"]
        results_dir = Path(self.cfg.get("output", {}).get("results_dir", "results"))
        append_csv(results_dir / "index.csv", INDEX_COLUMNS, dict(
            run_dir=str(self.run_dir), stage=self.stage, optimizer=optim.get("arm", optim["name"]), lr=optim["lr"],
            weight_decay=optim["weight_decay"], seed=self.cfg["train"]["seed"], epochs=summary["epochs"],
            best_epoch=summary["best_epoch"], best_val_dice=summary["best_val_dice"],
            final_val_dice=summary["final_val_dice"], total_seconds=summary["total_seconds"]))
        (self.run_dir / "DONE.json").write_text(json.dumps(summary, indent=1))

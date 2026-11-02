"""Self-describing run folders: everything a paper figure or table needs, written as the run goes (spec §8).

A run folder ``runs/<arm>/lr<lr>_seed<seed>/`` holds:

* ``config.cfg`` — the exact configuration file used;
* ``env.json`` — library versions, device, GPU and driver, host, repository commit, start time, the
  numeric flags (matmul precision, determinism), the SHA-256 of every input, and the optimizer's
  provenance (arm, lr, Celo2 weights and code commit);
* ``steps.csv`` and ``epochs.csv`` — fixed columns (:data:`STEP_COLUMNS`, :data:`EPOCH_COLUMNS`); a row
  with a missing or unknown column raises, so a record can never silently change shape;
* ``DONE.json`` — written last; ``FAILED.json`` with the error and its context if the run stopped.

Finished runs append one row to ``results/index.csv`` (:data:`INDEX_COLUMNS`), which is never rewritten.

Files that are rewritten go through :func:`replace_durably`, so a crash or a power cut leaves the whole old file
or the whole new one, never a mix.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

STEP_COLUMNS = ["step", "epoch", "lr", "loss", "grad_norm", "update_norm", "step_ms"]
EPOCH_COLUMNS = ["epoch", "train_loss", "val_loss",
                 "val_dice_micro", "val_iou_micro", "val_precision_micro", "val_recall_micro",
                 "val_dice_mean", "val_iou_mean", "val_precision_mean", "val_recall_mean",
                 "epoch_seconds", "images_per_sec", "peak_mem_mb"]
INDEX_COLUMNS = ["run_dir", "arm", "lr", "weight_decay", "seed", "epochs", "best_epoch", "best_val_dice",
                 "final_val_dice", "test_dice", "total_seconds"]
PACKAGES = ("jax", "jaxlib", "jax-cuda13-plugin", "jax-cuda12-plugin", "flax", "optax", "dm-haiku", "celo2-optax",
            "numpy", "scipy", "opencv-python-headless", "pillow", "safetensors", "huggingface_hub")


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fsync(path: Path) -> None:
    """Make the disk, not just the operating system's memory, hold a file or a folder."""
    fd = os.open(path, os.O_RDONLY if Path(path).is_dir() else os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def replace_durably(tmp: Path, path: Path) -> None:
    """Move the finished file ``tmp`` onto ``path``. Without the first fsync, the rename could reach the disk
    before the data it points to, and a power cut would leave an empty or partial file under the real name."""
    _fsync(tmp)
    os.replace(tmp, path)
    _fsync(Path(path).parent)


def read_rows(path: Path) -> list[dict]:
    """The rows of a CSV file, or ``[]`` if it does not exist."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    replace_durably(tmp, path)


def append_csv(path: Path, columns: list[str], row: dict) -> None:
    unknown, missing = sorted(row.keys() - set(columns)), [c for c in columns if c not in row]
    if unknown or missing:
        raise KeyError(f"{path.name}: unknown columns {unknown}, missing columns {missing}")
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=cwd)
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def env_info(hashes: dict[str, str], flags: dict, provenance: dict) -> dict:
    """Everything needed to say exactly what produced a run."""
    import jax  # imported here so that importing this module (prep.py does, to hash) does not load JAX

    versions = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return {"versions": versions, "device": str(jax.devices()[0]), "platform": jax.devices()[0].platform,
            "gpu": _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
            "host": platform.node(), "os": platform.platform(),
            "git_commit": _run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent),
            "start_time": now(), "flags": flags, "sha256": hashes, "optimizer": provenance}


class RunDir:
    """One run folder (created on first use)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def write_config(self, src: Path) -> None:
        shutil.copyfile(src, self.path / "config.cfg")

    def write_json(self, name: str, obj) -> None:
        tmp = self.path / f"{name}.tmp"
        tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
        replace_durably(tmp, self.path / name)

    def append_step(self, row: dict) -> None:
        append_csv(self.path / "steps.csv", STEP_COLUMNS, row)

    def append_epoch(self, row: dict) -> None:
        append_csv(self.path / "epochs.csv", EPOCH_COLUMNS, row)

    def sync_records(self) -> None:
        """Force the rows logged so far onto the disk. Call it before saving the checkpoint that covers them."""
        for name in ("steps.csv", "epochs.csv"):
            _fsync(self.path / name)
        _fsync(self.path)

    def epochs_logged(self) -> int:
        return len(read_rows(self.path / "epochs.csv"))

    def mark_done(self, summary: dict) -> None:
        self.write_json("DONE.json", {"finished": now(), **summary})

    def mark_failed(self, error: str, context: dict) -> None:
        self.write_json("FAILED.json", {"failed": now(), "error": error, "context": context})


def backup_run(run_dir: Path, backup_dir: Path) -> None:
    """Bring ``backup_dir`` up to date with a run folder, copying only what changed.

    The records go first, then ``checkpoint_last/``, then ``checkpoint_best/``, each file whole. That way, if the
    copy stops anywhere, the backup is still a folder a run can resume from: a resume copes with records ahead of
    a checkpoint, and with a best checkpoint behind the last one.
    """
    rank = {"checkpoint_last": 1, "checkpoint_best": 2}
    files = (p for p in Path(run_dir).rglob("*") if p.is_file() and p.suffix != ".tmp")
    for src in sorted(files, key=lambda p: (rank.get(p.parent.name, 0), p)):
        dst = Path(backup_dir) / src.relative_to(run_dir)
        if dst.exists() and dst.stat().st_mtime_ns >= src.stat().st_mtime_ns:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        replace_durably(tmp, dst)


def append_index(results_dir: Path, row: dict) -> None:
    """Append one finished run to ``results_dir/index.csv`` (created with its header on first use)."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    append_csv(results_dir / "index.csv", INDEX_COLUMNS, row)

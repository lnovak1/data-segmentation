"""Kill a real training run twice, and check that it recovers to exactly the same numbers.

The tests use tiny data on the CPU. This uses the study's real data, GPU and settings: it repeats the finished
run ``runs/<arm>/lr0.0001_seed0`` in a scratch folder and treats that run, which was never interrupted, as the
reference. Three things happen to the repeat:

1. SIGKILL in the middle of epoch 2, then the same command again, which must resume at epoch 2.
2. SIGKILL in the middle of epoch 3, then the run folder is deleted as if its disk had died, and the run is
   started from its backup on the other disk, where it must resume at epoch 3.
3. A last SIGKILL once epoch 3 is finished, to end the drill.

Every row of those three epochs must then equal the reference, except for the timing columns. The result goes to
results/recovery_drill.json. The scratch folders are removed; the real run and the real backup are not touched.

SIGKILL is a fair stand-in for a crash, not for a power cut: the operating system survives it, so anything it had
not yet written still reaches the disk. See docs/findings/2026-11-02-crash-recovery.md.

Usage, from playground/ on WSL (it takes about 15 minutes and needs the GPU free):
    python tools/recovery_drill.py --data-dir ~/caries-jax/data [--arm celo2]
"""
from __future__ import annotations

import argparse
import configparser
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PLAYGROUND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLAYGROUND))

from config import load_config  # noqa: E402
from records import now, read_rows  # noqa: E402

RUN = "lr0.0001_seed0"
LR = "1e-4"
SCRATCH = PLAYGROUND / "outputs" / "recovery_drill"
EPOCHS_CHECKED = 3
TIMING_COLUMNS = {"step_ms", "epoch_seconds", "images_per_sec", "peak_mem_mb"}


def write_config(path: Path, runs_dir: Path, results_dir: Path, backup_dir: Path | str) -> None:
    """The shipped config with only the places changed, so the run is the same run."""
    parser = configparser.ConfigParser(inline_comment_prefixes=(";",), interpolation=None)
    parser.optionxform = str
    parser.read(PLAYGROUND / "config.cfg", encoding="utf-8")
    parser.set("run", "runs_dir", str(runs_dir))
    parser.set("run", "results_dir", str(results_dir))
    parser.set("run", "backup_dir", str(backup_dir))
    parser.set("optim.celo2", "theta", str(PLAYGROUND / "celo2" / "theta.state"))
    with path.open("w", encoding="utf-8") as f:
        parser.write(f)


def rows_in(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as f:
        return max(sum(1 for _ in f) - 1, 0)  # the header is not a row


def train_until(config: Path, arm: str, data_dir: Path, run_dir: Path, steps: int, log: Path) -> None:
    """Run ``train.py`` and SIGKILL it once ``steps`` rows are in the run's ``steps.csv``."""
    with log.open("a") as out:
        process = subprocess.Popen([sys.executable, str(PLAYGROUND / "train.py"), "--config", str(config), "--arm", arm,
                                    "--lr", LR, "--seed", "0", "--data-dir", str(data_dir)],
                                   stdout=out, stderr=subprocess.STDOUT, cwd=PLAYGROUND)
        while rows_in(run_dir / "steps.csv") < steps:
            if process.poll() is not None:
                raise SystemExit(f"train.py ended by itself with code {process.returncode}; see {log}")
            time.sleep(0.5)
        process.kill()
        process.wait()


def differing_rows(ours: list[dict], reference: list[dict]) -> int:
    columns = [c for c in reference[0] if c not in TIMING_COLUMNS]
    return sum(any(a[c] != b[c] for c in columns) for a, b in zip(ours, reference, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("celo2", "adamw"), default="celo2")
    args = parser.parse_args()

    backup_root = load_config(PLAYGROUND / "config.cfg")["run"]["backup_dir"]
    reference_dir = PLAYGROUND / "runs" / args.arm / RUN
    steps_per_epoch = json.loads((reference_dir / "env.json").read_text())["flags"]["steps_per_epoch"]
    backup = backup_root / "recovery_drill"
    shutil.rmtree(SCRATCH, ignore_errors=True)
    shutil.rmtree(backup, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    backup.mkdir()
    log = SCRATCH / "train.log"
    run_dir, copy = SCRATCH / "runs" / args.arm / RUN, backup / args.arm / RUN

    started = now()
    config = SCRATCH / "config.cfg"
    write_config(config, SCRATCH / "runs", SCRATCH / "results", backup)
    train_until(config, args.arm, args.data_dir, run_dir, 3 * steps_per_epoch // 2, log)  # mid epoch 2
    print("killed in epoch 2", flush=True)
    train_until(config, args.arm, args.data_dir, run_dir, 5 * steps_per_epoch // 2, log)  # mid epoch 3
    print("killed in epoch 3", flush=True)
    resumed_on_same_disk = (run_dir / "env_resume_epoch2.json").exists()

    shutil.rmtree(SCRATCH / "runs")  # the run's disk is gone; only the backup is left
    moved = SCRATCH / "config_moved.cfg"
    write_config(moved, backup, SCRATCH / "results", "")
    train_until(moved, args.arm, args.data_dir, copy, EPOCHS_CHECKED * steps_per_epoch + 1, log)  # epoch 3 finished
    print("killed after epoch 3", flush=True)
    resumed_from_backup = (copy / "env_resume_epoch3.json").exists()

    n_steps = EPOCHS_CHECKED * steps_per_epoch
    steps = differing_rows(read_rows(copy / "steps.csv")[:n_steps], read_rows(reference_dir / "steps.csv")[:n_steps])
    epochs = differing_rows(read_rows(copy / "epochs.csv")[:EPOCHS_CHECKED],
                            read_rows(reference_dir / "epochs.csv")[:EPOCHS_CHECKED])
    result = {"started": started, "finished": now(), "arm": args.arm, "run": RUN, "reference": str(reference_dir),
              "backup_disk": str(backup_root), "kills": "SIGKILL mid epoch 2, mid epoch 3, after epoch 3",
              "resumed_at_epoch_2_on_the_same_disk": resumed_on_same_disk,
              "resumed_at_epoch_3_from_the_backup": resumed_from_backup,
              "steps_compared": n_steps, "steps_differing": steps,
              "epochs_compared": EPOCHS_CHECKED, "epochs_differing": epochs}
    (PLAYGROUND / "results" / "recovery_drill.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    shutil.rmtree(SCRATCH)
    shutil.rmtree(backup)


if __name__ == "__main__":
    main()

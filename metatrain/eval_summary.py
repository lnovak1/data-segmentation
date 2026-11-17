"""Summarise the evaluations written by eval_all.sh: one row per set of weights and task.

    python metatrain/eval_summary.py EVAL_DIR [OUT.json]

EVAL_DIR is ``$METATRAIN_HOME/runs/eval``. For every run (one task, one seed) it takes

* ``train_loss_last100``: the mean training loss of the last 100 steps (a single step is one batch of 64);
* ``train_loss_mean``: the mean training loss over all steps, which is what the meta-training minimises;
* ``test_loss`` and ``test_accuracy``: the last test evaluation of the run (10,000 test images);

and reports their mean over the seeds. Only the standard library is used, so it runs in any environment.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

QUANTITIES = ("train_loss_last100", "train_loss_mean", "test_loss", "test_accuracy")


def summarise_run(path: Path) -> dict[str, float]:
    """The four quantities of one run; raises if a training loss is not finite."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    losses = [row["train loss"] for row in rows]
    if not all(math.isfinite(loss) for loss in losses):
        raise ValueError(f"{path}: a training loss is not finite")
    tests = [row for row in rows if "test loss" in row]
    return {
        "steps": len(rows),
        "train_loss_last100": statistics.fmean(losses[-100:]),
        "train_loss_mean": statistics.fmean(losses),
        "test_loss": tests[-1]["test loss"],
        "test_accuracy": tests[-1]["test accuracy"],
    }


def summarise(eval_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    """``{weights: {task: {quantity: mean over seeds, "seeds": n}}}``, plus the task ``"mean of tasks"``."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for weights_dir in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        by_task: dict[str, list[dict[str, float]]] = {}
        for path in sorted(weights_dir.glob("*_seed*.jsonl")):
            by_task.setdefault(path.name.rsplit("_seed", 1)[0], []).append(summarise_run(path))
        if not by_task:
            continue
        table = {
            task: {q: statistics.fmean(run[q] for run in runs) for q in QUANTITIES} | {"seeds": len(runs)}
            for task, runs in by_task.items()
        }
        table["mean of tasks"] = {q: statistics.fmean(row[q] for row in table.values()) for q in QUANTITIES}
        out[weights_dir.name] = table
    return out


def main(argv: list[str]) -> None:
    summary = summarise(Path(argv[0]))
    for weights, table in summary.items():
        print(weights)
        for task, row in table.items():
            cells = "  ".join(f"{q} {row[q]:.4f}" for q in QUANTITIES)
            print(f"  {task:32s} {cells}  seeds {row.get('seeds', '-')}")
    if len(argv) > 1:
        Path(argv[1]).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])

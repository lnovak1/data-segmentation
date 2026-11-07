"""Do dropout and early stopping help on the standalone files' small problem? Behind docs/findings/.

For each optimizer it runs ``fit`` over ``SEEDS``: a few learning rates without dropout or early stopping, and
then every mix of dropout and patience at the file's default learning rate. The data is the same in every run.
It writes one row per run to results/standalone_regularisation.csv and prints the mean of each setting. This is
a small classroom problem, so the numbers describe that problem, not the U-Net study.

Usage, from playground/:
    JAX_PLATFORMS=cpu python -m analysis.standalone_regularisation
"""

import contextlib
import csv
import io
from pathlib import Path

import numpy as np

from teaching import adamw_standalone, celo2_standalone

SEEDS = range(5)
TOTAL_STEPS = 500
LRS = (0.001, 0.003, 0.01, 0.03)
DROPOUTS = (0.0, 0.2, 0.5)
PATIENCES = (0, 50, 100)
OUT = Path(__file__).resolve().parents[1] / "results" / "standalone_regularisation.csv"


def one_run(standalone, data, lr, dropout, patience, seed):
    with contextlib.redirect_stdout(io.StringIO()):  # fit logs its progress
        run = standalone.fit(data["train"], data["val"], lr, TOTAL_STEPS, dropout, patience, seed)
    return {
        "optimizer": standalone.OPTIMIZER,
        "lr": lr,
        "dropout": dropout,
        "patience": patience,
        "seed": seed,
        "steps_run": len(run["history"]),
        "best_step": run["best_step"],
        "best_val_loss": run["best_val_loss"],
        "final_val_loss": run["history"][-1]["val_loss"],
        "test_loss": float(standalone.evaluate(run["params"], data["test"])),
    }


def main():
    rows = []
    for standalone in (adamw_standalone, celo2_standalone):
        data = standalone.make_data()
        settings = {(lr, 0.0, 0) for lr in LRS} | {(standalone.LR, d, p) for d in DROPOUTS for p in PATIENCES}
        for lr, dropout, patience in sorted(settings):
            group = [one_run(standalone, data, lr, dropout, patience, seed) for seed in SEEDS]
            rows += group
            mean = {k: np.mean([r[k] for r in group]) for k in group[0] if k != "optimizer"}
            spread = {k: np.std([r[k] for r in group]) for k in ("best_val_loss", "test_loss")}
            print(
                f"{standalone.OPTIMIZER} lr {lr:<6} dropout {dropout:<4} patience {patience:<4}"
                f"steps {mean['steps_run']:5.0f}   best step {mean['best_step']:5.0f}"
                f"   best val {mean['best_val_loss']:.3f} ± {spread['best_val_loss']:.3f}"
                f"   final val {mean['final_val_loss']:.3f}"
                f"   test {mean['test_loss']:.3f} ± {spread['test_loss']:.3f}",
                flush=True,
            )
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

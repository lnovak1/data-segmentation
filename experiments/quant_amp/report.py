"""The table and the curve of the result note of Quant-Amp-ELO-Celo2 (``RESULT.md``).

    python experiments/quant_amp/report.py windows METRICS.jsonl[.gz] OUT.jsonl   # means over 100 outer steps
    python experiments/quant_amp/report.py curve   METRICS_OR_WINDOWS.jsonl OUT.png
    python experiments/quant_amp/report.py table   EVAL_SUMMARY.json RECORD.json   # Markdown, to the terminal

Three things, each from a file that another step wrote:

* :func:`windows` reduces the log of the meta-training run (one line per outer step, about 580 MB for 100,000
  steps) to the means over windows of outer steps, small enough to be committed (:func:`write_windows`);
* :func:`curve` draws the meta-training loss from that log or from its windows;
* :func:`table` puts this test's evaluation (the summary written by the study's ``metatrain/eval_summary.py``)
  beside the numbers the study recorded for Quant-ELO-Celo2 and for the published ELO-Celo2 weights
  (``metatrain/runs/quant_elo_celo2/record.json``). The recorded rows were **not run again**: the table says
  so in each of them.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

# (label of the column, key in eval_summary.json, key in the study's record.json)
QUANTITIES = (
    ("Train loss, last 100 steps", "train_loss_last100", "train_loss_last_100_steps"),
    ("Mean train loss", "train_loss_mean", "train_loss_mean_over_2000_steps"),
    ("Test loss", "test_loss", "test_loss"),
    ("Test accuracy", "test_accuracy", "test_accuracy"),
)
# (label of the row, name of the set of weights in eval_summary.json)
THIS_TEST = (
    ("Quant-Amp-ELO-Celo2, averaged (this test)", "averaged"),
    ("Quant-Amp-ELO-Celo2, last (this test)", "last"),
    ("Quant-Amp-ELO-Celo2, untrained (this test)", "untrained"),
)
# (label of the row, key under "evaluation" in the study's record.json)
NOT_RUN_AGAIN = "recorded 2026-11, not re-run"
RECORDED = (
    (f"Quant-ELO-Celo2, averaged ({NOT_RUN_AGAIN})", "averaged"),
    (f"ELO-Celo2, published weights ({NOT_RUN_AGAIN})", "elo_celo2_published"),
    (f"Quant-ELO-Celo2, untrained ({NOT_RUN_AGAIN})", "untrained_step2"),
)


def table(summary: dict, recorded: dict) -> str:
    """The Markdown table of the result: one row per set of weights, the mean over the four tasks and seeds.

    ``summary`` is ``eval_summary.json`` of this test; ``recorded`` is the study's record of Quant-ELO-Celo2.
    A set of weights that has no evaluation in ``summary`` keeps its row, with "not evaluated" in every cell.
    """
    lines = [
        "| Weights | " + " | ".join(label for label, _, _ in QUANTITIES) + " |",
        "|---|" + "---|" * len(QUANTITIES),
    ]
    for label, name in THIS_TEST:
        row = summary.get(name, {}).get("mean of tasks")
        cells = [f"{row[key]:.4f}" if row else "not evaluated" for _, key, _ in QUANTITIES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    for label, name in RECORDED:
        row = recorded["evaluation"][name]
        lines.append(f"| {label} | " + " | ".join(f"{row[key]:.4f}" for _, _, key in QUANTITIES) + " |")
    return "\n".join(lines) + "\n"


def _lines(path: Path):
    """The lines of a text file, gzipped or not."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        yield from f


def windows(metrics_path: Path, size: int = 100) -> list[dict]:
    """The log of a run as means over consecutive windows of ``size`` outer steps.

    Each row has ``first_step``, ``last_step`` and the mean of every numeric quantity the run logged. The last
    window is shorter when the number of steps is not a multiple of ``size``. A value that is not finite is an
    error: the run's record says "no non-finite value", and this is where it is checked.
    """
    rows: list[dict] = []
    steps: list[int] = []
    sums: dict[str, float] = {}

    def close() -> None:
        row = {"first_step": steps[0], "last_step": steps[-1]}
        row.update({key: total / len(steps) for key, total in sums.items()})
        rows.append(row)
        steps.clear()
        sums.clear()

    for line in _lines(metrics_path):
        if not line.strip():
            continue
        record = json.loads(line)
        for key, value in record.items():
            if key == "step" or isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if not math.isfinite(value):
                raise ValueError(f"{metrics_path}: step {record['step']}: {key} is not finite")
            sums[key] = sums.get(key, 0.0) + value
        steps.append(record["step"])
        if len(steps) == size:
            close()
    if steps:
        close()
    return rows


def write_windows(rows: list[dict], out: Path) -> None:
    """Write the rows of :func:`windows`, one JSON object per line."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))


def curve(metrics_path: Path, out: Path) -> None:
    """Draw the meta-training loss against the outer step, from the log of the run or from its windows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs, ys = [], []
    for line in _lines(metrics_path):
        if not line.strip():
            continue
        record = json.loads(line)
        xs.append(record["step"] if "step" in record else (record["first_step"] + record["last_step"]) / 2)
        ys.append(record["meta loss"])
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.plot(xs, ys, linewidth=0.8, color="#1f4e79")
    ax.set_xlabel("outer step")
    ax.set_ylabel("meta-training loss")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str]) -> None:
    if len(argv) != 3 or argv[0] not in {"windows", "curve", "table"}:
        raise SystemExit(__doc__)
    command, first, second = argv[0], Path(argv[1]), Path(argv[2])
    if command == "windows":
        rows = windows(first)
        write_windows(rows, second)
        print(f"{second}: {len(rows)} windows, outer steps {rows[0]['first_step']} to {rows[-1]['last_step']}")
    elif command == "curve":
        curve(first, second)
        print(second)
    else:
        print(table(json.loads(first.read_text()), json.loads(second.read_text())), end="")


if __name__ == "__main__":
    main(sys.argv[1:])

"""The result note's table and curve (``report.py``), on small made-up inputs."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report  # noqa: E402  (a script beside the package, not part of it)


def _row(last100: float, mean: float, test_loss: float, accuracy: float) -> dict:
    return {
        "mean of tasks": {
            "train_loss_last100": last100,
            "train_loss_mean": mean,
            "test_loss": test_loss,
            "test_accuracy": accuracy,
        }
    }


SUMMARY = {
    "averaged": _row(0.81111, 1.02222, 0.83333, 0.71444),
    "last": _row(0.82, 1.03, 0.84, 0.71),
    "untrained": _row(2.5, 2.6, 2.7, 0.12),
}
RECORDED = {
    "evaluation": {
        "averaged": {
            "train_loss_last_100_steps": 0.8607,
            "train_loss_mean_over_2000_steps": 1.0802,
            "test_loss": 0.896,
            "test_accuracy": 0.7031,
        },
        "elo_celo2_published": {
            "train_loss_last_100_steps": 0.8788,
            "train_loss_mean_over_2000_steps": 1.0651,
            "test_loss": 0.9234,
            "test_accuracy": 0.6947,
        },
        "untrained_step2": {
            "train_loss_last_100_steps": 24.9873,
            "train_loss_mean_over_2000_steps": 10.7816,
            "test_loss": 25.1842,
            "test_accuracy": 0.1659,
        },
    }
}


def _data_rows(markdown: str) -> list[list[str]]:
    lines = [line for line in markdown.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def test_table_has_one_row_per_set_of_weights_and_four_quantities():
    markdown = report.table(SUMMARY, RECORDED)
    header = [cell.strip() for cell in markdown.splitlines()[0].strip("|").split("|")]
    assert header[1:] == ["Train loss, last 100 steps", "Mean train loss", "Test loss", "Test accuracy"]
    rows = _data_rows(markdown)
    assert len(rows) == 6
    assert all(len(row) == 5 for row in rows)
    assert rows[0][1:] == ["0.8111", "1.0222", "0.8333", "0.7144"]
    assert rows[3][1:] == ["0.8607", "1.0802", "0.8960", "0.7031"]
    assert rows[4][1:] == ["0.8788", "1.0651", "0.9234", "0.6947"]


def test_table_marks_the_recorded_rows_as_not_run_again():
    rows = _data_rows(report.table(SUMMARY, RECORDED))
    this_test, recorded = rows[:3], rows[3:]
    assert all("this test" in row[0] for row in this_test)
    assert all("recorded 2026-11" in row[0] and "not re-run" in row[0] for row in recorded)
    assert not any("recorded" in row[0] for row in this_test)


def test_table_says_so_when_a_set_of_weights_has_no_evaluation():
    summary = {name: row for name, row in SUMMARY.items() if name != "untrained"}
    rows = _data_rows(report.table(summary, RECORDED))
    assert len(rows) == 6
    assert rows[2][1:] == ["not evaluated"] * 4


def _metrics(path: Path, steps: int) -> None:
    lines = [json.dumps({"step": s, "meta loss": 2.0 - 0.1 * s, "learning rate": 1e-5}) for s in range(steps)]
    path.write_text("\n".join(lines) + "\n")


def test_windows_are_means_over_consecutive_outer_steps(tmp_path):
    _metrics(tmp_path / "metrics.jsonl", 10)
    rows = report.windows(tmp_path / "metrics.jsonl", size=5)
    assert [(row["first_step"], row["last_step"]) for row in rows] == [(0, 4), (5, 9)]
    assert rows[0]["meta loss"] == pytest.approx(1.8)
    assert rows[1]["meta loss"] == pytest.approx(1.3)
    assert rows[0]["learning rate"] == pytest.approx(1e-5)
    assert "step" not in rows[0]


def test_windows_keep_a_shorter_last_window(tmp_path):
    _metrics(tmp_path / "metrics.jsonl", 7)
    rows = report.windows(tmp_path / "metrics.jsonl", size=5)
    assert [(row["first_step"], row["last_step"]) for row in rows] == [(0, 4), (5, 6)]


def test_windows_read_a_gzipped_file(tmp_path):
    _metrics(tmp_path / "metrics.jsonl", 10)
    packed = tmp_path / "metrics.jsonl.gz"
    packed.write_bytes(gzip.compress((tmp_path / "metrics.jsonl").read_bytes()))
    assert report.windows(packed, size=5) == report.windows(tmp_path / "metrics.jsonl", size=5)


def test_windows_refuse_a_value_that_is_not_finite(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 0, "meta loss": 1.0}\n{"step": 1, "meta loss": NaN}\n')
    with pytest.raises(ValueError, match="not finite"):
        report.windows(path, size=2)


def test_curve_writes_a_png_from_a_ten_line_metrics_file(tmp_path):
    _metrics(tmp_path / "metrics.jsonl", 10)
    out = tmp_path / "curve.png"
    report.curve(tmp_path / "metrics.jsonl", out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert out.stat().st_size > 1000


def test_curve_reads_the_windows_file_too(tmp_path):
    _metrics(tmp_path / "metrics.jsonl", 10)
    reduced = tmp_path / "windows.jsonl"
    report.write_windows(report.windows(tmp_path / "metrics.jsonl", size=5), reduced)
    out = tmp_path / "curve.png"
    report.curve(reduced, out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

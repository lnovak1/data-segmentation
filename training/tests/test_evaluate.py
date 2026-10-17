"""Tests for the three-level test-set evaluation and its stored outputs (dentseg.evaluate)."""
import csv
import json

import numpy as np
import pytest
from PIL import Image

from dentseg.evaluate import LESION_COLUMNS, PER_IMAGE_COLUMNS, evaluate_run
from dentseg.metrics import PixelCounts, dice


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_test_split_requires_allow(trained_run):
    with pytest.raises(PermissionError):
        evaluate_run(trained_run, "test")


def test_outputs_and_columns(trained_run):
    evaluate_run(trained_run, "test", allow_test=True)
    for name in ("test_per_image.csv", "test_lesions.csv", "confusion.npz", "test_summary.json"):
        assert (trained_run / name).exists(), name
    with open(trained_run / "test_per_image.csv") as f:
        assert next(csv.reader(f)) == PER_IMAGE_COLUMNS
    with open(trained_run / "test_lesions.csv") as f:
        assert next(csv.reader(f)) == LESION_COLUMNS
    index = rows(trained_run.parents[3] / "results" / "test_index.csv")
    assert index[-1]["split"] == "test" and index[-1]["optimizer"] == "adamw"


def test_summary_recomputable_from_per_image(trained_run):
    summary = evaluate_run(trained_run, "test", allow_test=True)
    total = PixelCounts(0, 0, 0, 0)
    for r in rows(trained_run / "test_per_image.csv"):
        if r["label_set"] == "box":
            total = total + PixelCounts(int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"]))
    assert summary["box"]["micro"]["dice"] == pytest.approx(dice(total))
    conf = np.load(trained_run / "confusion.npz")["box"]
    assert conf.tolist() == [[total.tn, total.fp], [total.fn, total.tp]]


def test_prediction_png_at_cache_size(trained_run):
    evaluate_run(trained_run, "test", allow_test=True)
    data_root = trained_run.parents[3] / "extracted"
    for png in (trained_run / "predictions").glob("*.png"):
        meta = json.loads((data_root / "cache_128" / "meta.json").read_text())[png.stem]
        assert Image.open(png).size == tuple(meta["cache"]) and Image.open(png).mode == "L"


def test_expert_rows_only_for_done_images(trained_run_with_expert):
    summary = evaluate_run(trained_run_with_expert, "test", allow_test=True)
    expert_rows = [r for r in rows(trained_run_with_expert / "test_per_image.csv") if r["label_set"] == "expert"]
    assert len(expert_rows) == 1 and summary["expert"]["n_images"] == 1
    assert {r["det_gt_set"] for r in expert_rows} == {"box_expert"}


def test_val_split_needs_no_permission(trained_run):
    summary = evaluate_run(trained_run, "val")
    assert summary["box"]["n_images"] == 1

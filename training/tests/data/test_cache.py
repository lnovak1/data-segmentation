"""Tests for the resized image cache (dentseg.data.cache)."""
import json
import os

import numpy as np
from PIL import Image

from dentseg.data.cache import build_cache, cache_size_for


def test_cache_size():
    assert cache_size_for(2440, 1280, 1536) == (1536, 806) and cache_size_for(2648, 1280, 1536) == (1536, 742)


def test_cache_outputs(synthetic_dataset):
    c = synthetic_dataset / "cache_128"
    meta = json.loads((c / "meta.json").read_text())
    assert meta["000001"]["cache"] == [128, 64]
    assert set(np.unique(np.asarray(Image.open(c / "masks_box/000001.png")))) <= {0, 1}


def test_scaled_boxes_cover_resized_mask(synthetic_dataset):
    c = synthetic_dataset / "cache_128"
    boxes = json.loads((c / "boxes.json").read_text())
    for image_id, items in boxes.items():
        mask = np.asarray(Image.open(c / "masks_box" / f"{image_id}.png"))
        covered = np.zeros_like(mask, dtype=bool)
        for b in items:
            covered[b["ymin"]:b["ymax"], b["xmin"]:b["xmax"]] = True
        assert not (mask.astype(bool) & ~covered).any(), image_id


def test_cache_idempotent(synthetic_dataset):
    c = synthetic_dataset / "cache_128"
    files = sorted((c / "images").glob("*.png")) + sorted((c / "masks_box").glob("*.png"))
    before = {p: os.stat(p).st_mtime_ns for p in files}
    build_cache(synthetic_dataset, long_side=128, workers=1)
    assert {p: os.stat(p).st_mtime_ns for p in files} == before

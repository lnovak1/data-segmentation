"""Tests for extracting images, boxes, box-masks and the preparation report."""
import json

import numpy as np
import pytest
from PIL import Image

from dentseg.data.extract import extract_dataset, load_boxes


@pytest.fixture
def run(synthetic_archives, tmp_path):
    out = tmp_path / "out"
    return out, extract_dataset(synthetic_archives, out, workers=2)


def test_extract_writes_expected_files(run):
    out, rep = run
    assert sorted(p.stem for p in (out / "images").glob("*.png")) == [f"00000{i}" for i in range(1, 7)]
    assert Image.open(out / "images/000001.png").mode == "L"
    assert rep["n_images"] == 6 and rep["n_images_without_boxes"] == 1


def test_xml_size_is_ignored(run):
    out, rep = run
    assert rep["xml_size_mismatches"] == {"count": 1, "by_pair": {"260x100->200x100": 1}}
    assert Image.open(out / "masks_box/000002.png").size == (200, 100)
    box = json.loads((out / "boxes.json").read_text())["000002"][0]
    assert (box["xmin"], box["ymin"], box["xmax"], box["ymax"]) == (60, 10, 90, 40)


def test_clipping_and_drops_are_counted(run):
    out, rep = run
    assert rep["boxes_clipped"] == 1 and rep["boxes_dropped"] == 1
    assert json.loads((out / "boxes.json").read_text())["000003"][0]["xmax"] == 200


def test_image_without_boxes_is_kept(run):
    out, _ = run
    assert json.loads((out / "boxes.json").read_text())["000004"] == []
    assert np.asarray(Image.open(out / "masks_box/000004.png")).max() == 0


def test_mask_matches_boxes(run):  # the fixture's boxes are disjoint
    out, _ = run
    expected = sum((b.xmax - b.xmin) * (b.ymax - b.ymin) for b in load_boxes(out)["000001"])
    assert np.asarray(Image.open(out / "masks_box/000001.png")).sum() == expected


def test_extract_is_idempotent(run, synthetic_archives):
    out, _ = run
    before = (out / "images/000001.png").stat().st_mtime_ns
    text = (out / "boxes.json").read_bytes()
    extract_dataset(synthetic_archives, out, workers=2)
    assert (out / "images/000001.png").stat().st_mtime_ns == before
    assert (out / "boxes.json").read_bytes() == text

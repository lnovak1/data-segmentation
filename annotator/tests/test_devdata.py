"""Tests for annotator.devdata: the tiny dataset shared by the tests and the browser previews.

Other tests rely on these exact numbers (for instance a mask drawn "inside img_a_b00"), so
they are written out here by hand rather than imported from the module under test.
"""

import json

import numpy as np
import pytest
from PIL import Image

from annotator.devdata import make_dev_files

# (xmin, ymin, xmax, ymax) with xmax and ymax exclusive, as in data/cariesxrays/boxes.json.
EXPECTED_BOXES = {
    "img_a": [
        {"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100},
        {"box_id": "img_a_b01", "xmin": 150, "ymin": 50, "xmax": 200, "ymax": 100},
    ],
    "img_b": [],
    "img_c": [{"box_id": "img_c_b00", "xmin": 10, "ymin": 10, "xmax": 40, "ymax": 40}],
}
EXPECTED_SPLITS = {
    "test_expert_priority": ["img_c"],
    "test": ["img_c", "img_a"],
    "train": ["img_b"],
}


def test_returns_dest_and_writes_exactly_three_images(tmp_path):
    dest = make_dev_files(tmp_path / "files")
    assert dest == tmp_path / "files"
    assert sorted(p.name for p in (dest / "images").iterdir()) == [
        "img_a.png", "img_b.png", "img_c.jpg"]


@pytest.mark.parametrize("name, mode", [
    ("img_a.png", "L"), ("img_b.png", "L"), ("img_c.jpg", "RGB")])
def test_images_are_300_by_200_with_the_expected_mode(tmp_path, name, mode):
    with Image.open(make_dev_files(tmp_path / "files") / "images" / name) as image:
        assert (image.size, image.mode) == ((300, 200), mode)


def test_the_colour_image_really_has_colour(tmp_path):
    # If R=G=B everywhere it would be a grey picture stored as RGB, which the display-image
    # code treats differently from a true colour one.
    with Image.open(make_dev_files(tmp_path / "files") / "images" / "img_c.jpg") as image:
        r, g, b = (channel.astype(int) for channel in np.moveaxis(np.asarray(image), 2, 0))
    assert np.abs(r - g).mean() > 5 and np.abs(g - b).mean() > 5


def test_boxes_and_splits_follow_the_shared_format(tmp_path):
    dest = make_dev_files(tmp_path / "files")
    assert json.loads((dest / "boxes.json").read_text()) == EXPECTED_BOXES
    assert json.loads((dest / "splits.json").read_text()) == EXPECTED_SPLITS


def test_without_boxes_only_the_images_are_written(tmp_path):
    dest = make_dev_files(tmp_path / "files", with_boxes=False)
    assert sorted(p.name for p in dest.iterdir()) == ["images"]
    assert len(list((dest / "images").iterdir())) == 3


def test_lesions_are_the_only_dark_spots_and_sit_inside_the_boxes(tmp_path):
    # The point of the "texture": a gradient with darker rectangles inside the boxes, so the
    # pictures look like something and a mask drawn around a "lesion" can be checked by eye.
    images = make_dev_files(tmp_path / "files") / "images"
    for image_id, filename in [("img_a", "img_a.png"), ("img_b", "img_b.png"),
                               ("img_c", "img_c.jpg")]:
        with Image.open(images / filename) as image:
            grey = np.asarray(image.convert("L"))
        dark = grey < 90  # darker than anything the background gradient reaches
        for box in EXPECTED_BOXES[image_id]:
            inside = dark[box["ymin"]:box["ymax"], box["xmin"]:box["xmax"]]
            assert inside.any(), f"no dark lesion inside {box['box_id']}"
            dark[box["ymin"]:box["ymax"], box["xmin"]:box["xmax"]] = False
        assert not dark.any(), f"{image_id} has dark pixels outside its boxes"


def test_images_are_not_flat_and_differ_from_each_other(tmp_path):
    images = make_dev_files(tmp_path / "files") / "images"
    pixels = {}
    for filename in ["img_a.png", "img_b.png", "img_c.jpg"]:
        with Image.open(images / filename) as image:
            pixels[filename] = np.asarray(image.convert("L")).astype(int)
        assert pixels[filename].std() > 10
    assert np.abs(pixels["img_a.png"] - pixels["img_b.png"]).mean() > 5


def test_calling_it_again_on_the_same_folder_just_rewrites_the_files(tmp_path):
    make_dev_files(tmp_path / "files")
    dest = make_dev_files(tmp_path / "files")
    assert json.loads((dest / "boxes.json").read_text()) == EXPECTED_BOXES

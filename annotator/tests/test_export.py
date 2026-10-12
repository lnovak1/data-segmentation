"""Tests for annotator.export: the files that the training code reads.

The tiny project has three 300 x 200 images, shown at scale 1, and three boxes (xmin, ymin, xmax,
ymax, the max edges not included): ``img_a_b00`` (50, 50, 100, 100) and ``img_a_b01`` (150, 50,
200, 100) on img_a, and ``img_c_b00`` (10, 10, 40, 40) on img_c. The rectangles that the ``draw``
fixture saves are therefore exactly where the tests expect them in the full-resolution masks.

Every expected picture is written down by hand in the test (slices of a zero array) or, for the
shapes that are too fiddly to write down, worked out by an independent brute-force version of the
rule, one pixel at a time. Nothing is computed with ``annotator.export`` itself.

The tests are grouped by what they check: the semantic masks, the instance masks and their
sidecars, which images are exported, the manifest, the label list, the folder swap (a failed
export must leave the previous one untouched and no temporary folder behind), the guards on
``export_dir``, and the consistency of what an export reads while the expert keeps working. The
tests that the plan names are marked with a comment.
"""

import csv
import json
import os
import uuid
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

import annotator.export as export_module
from annotator.annotations import (
    create_annotation,
    current_mask_path,
    delete_annotation,
    list_annotations,
    update_annotation,
)
from annotator.backup import backup_project
from annotator.boxes import set_box_decision
from annotator.db import open_db
from annotator.export import export_project, reconstruct_instances
from annotator.images import set_status, sync_images
from annotator.labels import PALETTE, create_label, list_labels, rename_label
from annotator.masks import load_mask, save_mask
from annotator.project import ProjectError

# The size of every tiny image, as numpy shapes it: rows (height), then columns (width).
IMAGE_SHAPE = (200, 300)


@pytest.fixture
def l1(tiny_project, conn):
    """The tiny project with its three images registered, and one label, "L1" (returned)."""
    sync_images(conn, tiny_project)
    return create_label(conn, "L1", "pai")


@pytest.fixture
def l2(conn, l1):
    """A second label, "L2". It depends on ``l1`` so that L1 gets the label number 1."""
    return create_label(conn, "L2", "pai")


@pytest.fixture
def draw_shape(png_of):
    """The function ``draw_shape(conn, cfg, label, mask, x0, y0, ...)``: save any shape.

    ``mask`` is a boolean array and (x0, y0) the pixel where its top-left corner goes; ``draw``
    only knows rectangles. The options are those of ``draw``: ``image_id`` and ``unsure``.
    """

    def make(conn, cfg, label, mask, x0, y0, *, image_id="img_a", unsure=False) -> dict:
        return create_annotation(conn, cfg, image_id, uuid.uuid4().hex, png_of(mask), (x0, y0),
                                 label["label_id"], unsure, "pai", 5.0, 1)

    return make


# --------------------------------------------------------------------------- reading an export


def read_png(path) -> np.ndarray:
    """The pixels of a PNG file as an array."""
    with Image.open(path) as picture:
        return np.asarray(picture).copy()


def semantic(cfg, image_id="img_a") -> np.ndarray:
    """The exported semantic mask of an image."""
    return read_png(cfg.export_dir / "semantic" / f"{image_id}.png")


def instances(cfg, image_id="img_a") -> np.ndarray:
    """The exported instance picture of an image."""
    return read_png(cfg.export_dir / "instances" / f"{image_id}.png")


def sidecar(cfg, image_id="img_a") -> dict:
    """The exported instance sidecar of an image, parsed."""
    text = (cfg.export_dir / "instances" / f"{image_id}.json").read_text(encoding="utf-8")
    return json.loads(text)


def manifest(cfg) -> dict[str, dict]:
    """The rows of the exported manifest, as ``{image_id: row}`` where a row is a dict of text."""
    with (cfg.export_dir / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        return {row["image_id"]: row for row in csv.DictReader(stream)}


def tree(folder) -> dict[str, bytes]:
    """Every file under ``folder`` as ``{path relative to folder: its bytes}``."""
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def hidden_entries(folder) -> list[str]:
    """The names in ``folder`` that start with a dot (where an export builds its temporary work)."""
    return sorted(name for name in os.listdir(folder) if name.startswith("."))


def full_mask(conn, cfg, annotation) -> np.ndarray:
    """The stored mask of an annotation, put back where it belongs in the full image."""
    stored = load_mask(current_mask_path(conn, cfg, annotation["annotation_id"]))
    x0, y0, x1, y1 = annotation["bbox"]
    full = np.zeros(IMAGE_SHAPE, dtype=bool)
    full[y0:y1, x0:x1] = stored
    return full


def brute_force_winners(shapes) -> np.ndarray:
    """For every pixel, the annotation number of the smallest annotation that covers it.

    ``shapes`` is a list of ``(annotation_id, area, full-size mask)``. Of the annotations that
    cover a pixel the one with the smallest area wins, and the lowest annotation number if the
    areas are equal. 0 where nothing covers the pixel. Written the slow way, pixel by pixel, to
    be a check that shares nothing with the way ``export`` paints its masks.
    """
    winners = np.zeros(IMAGE_SHAPE, dtype=np.int64)
    covered = np.any([full for _, _, full in shapes], axis=0)
    for y, x in zip(*np.nonzero(covered)):
        winners[y, x] = min((area, annotation_id)
                            for annotation_id, area, full in shapes if full[y, x])[1]
    return winners


# --------------------------------------------------------------------------- semantic masks


# The plan's test, drawn in both orders so that the result cannot depend on which came first.
@pytest.mark.parametrize("small_first", [False, True], ids=["big first", "small first"])
def test_semantic_smaller_annotation_wins(tiny_project, conn, l1, l2, draw, small_first):
    def draw_big():
        draw(conn, tiny_project, l1, 50, 50, 90, 90)  # A: 40 x 40, L1

    def draw_small():
        draw(conn, tiny_project, l2, 60, 60, 70, 70)  # B: 10 x 10, L2, inside A

    for make in (draw_small, draw_big) if small_first else (draw_big, draw_small):
        make()
    export_project(conn, tiny_project)

    expected = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    expected[50:90, 50:90] = l1["label_id"]
    expected[60:70, 60:70] = l2["label_id"]
    result = semantic(tiny_project)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


# The plan's test: pixels covered only by unsure annotations are 255, a certain annotation
# overrides an unsure one, and it does so even where the unsure one is the smaller of the two.
def test_unsure_only_is_ignore_and_certain_overrides(tiny_project, conn, l1, l2, draw):
    draw(conn, tiny_project, l1, 10, 10, 40, 40, unsure=True)    # U1: 30 x 30, unsure
    draw(conn, tiny_project, l2, 30, 30, 50, 50)                 # C1: 20 x 20, overlaps U1's corner
    draw(conn, tiny_project, l1, 100, 100, 130, 130)             # C2: 30 x 30, certain
    draw(conn, tiny_project, l2, 110, 110, 116, 116, unsure=True)  # U2: 6 x 6, unsure, inside C2
    export_project(conn, tiny_project)

    expected = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    expected[10:40, 10:40] = 255                    # U1 alone: "ignore"
    expected[30:50, 30:50] = l2["label_id"]         # C1 overrides U1 where they overlap
    expected[100:130, 100:130] = l1["label_id"]     # C2 stays C2, although U2 is smaller
    np.testing.assert_array_equal(semantic(tiny_project), expected)


def test_equal_areas_go_to_the_lower_annotation_number_in_both_masks(
        tiny_project, conn, l1, l2, draw):
    # Two 10 x 10 squares overlapping in a 5 x 5 corner. The older one (the lower annotation
    # number) wins the corner, in the semantic mask and in the instance picture.
    first = draw(conn, tiny_project, l1, 100, 100, 110, 110)
    second = draw(conn, tiny_project, l2, 105, 105, 115, 115)
    export_project(conn, tiny_project)

    expected = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    expected[105:115, 105:115] = l2["label_id"]
    expected[100:110, 100:110] = l1["label_id"]     # painted last: it keeps the corner
    np.testing.assert_array_equal(semantic(tiny_project), expected)

    expected_ids = np.zeros(IMAGE_SHAPE, dtype=np.uint16)
    expected_ids[105:115, 105:115] = 2
    expected_ids[100:110, 100:110] = 1
    np.testing.assert_array_equal(instances(tiny_project), expected_ids)
    assert [i["annotation_id"] for i in sidecar(tiny_project)["instances"]] == [
        first["annotation_id"], second["annotation_id"]]


def test_tie_break_does_not_depend_on_the_drawing_position_or_label(
        tiny_project, conn, l1, l2, draw):
    # The same two squares, but now the lower-right one is drawn first (so it is the older one).
    # It must win the corner: the rule is about the annotation number, not about where or what.
    draw(conn, tiny_project, l2, 105, 105, 115, 115)
    draw(conn, tiny_project, l1, 100, 100, 110, 110)
    export_project(conn, tiny_project)

    assert semantic(tiny_project)[107, 107] == l2["label_id"]
    assert instances(tiny_project)[107, 107] == 1


# --------------------------------------------------------------------------- instance pictures


# The plan's test: the pictures and the sidecar together give back every stored mask exactly,
# including the parts that the picture shows as another, smaller instance.
def test_instances_reconstruct_exactly(tiny_project, conn, l1, l2, draw, draw_shape):
    draw(conn, tiny_project, l1, 20, 20, 80, 70)        # A: 60 x 50, the biggest
    draw(conn, tiny_project, l2, 30, 30, 40, 40)        # B: inside A
    draw(conn, tiny_project, l1, 70, 40, 110, 60)       # C: overlaps A's right edge
    draw(conn, tiny_project, l1, 150, 100, 162, 112)    # D: 12 x 12 ...
    draw(conn, tiny_project, l2, 156, 106, 168, 118)    # E: ... the same area, overlapping D
    comb = np.zeros((10, 15), dtype=bool)               # F: a comb, three teeth on a base
    comb[:, 0:3] = comb[:, 6:9] = comb[:, 12:15] = True
    comb[8:10, :] = True
    draw_shape(conn, tiny_project, l1, comb, 200, 100)
    draw(conn, tiny_project, l2, 203, 104, 213, 108)    # G: smaller than F, across its teeth
    draw(conn, tiny_project, l1, 200, 20, 220, 30)      # H: 20 x 10 ...
    draw(conn, tiny_project, l2, 200, 20, 210, 30)      # I: ... half covered by I
    draw(conn, tiny_project, l2, 210, 20, 220, 30)      # J: ... and half by J: H is all hidden
    draw(conn, tiny_project, l2, 150, 150, 160, 160, unsure=True)  # K: unsure counts here too
    export_project(conn, tiny_project)

    annotations = list_annotations(conn, "img_a")
    stored = {index: full_mask(conn, tiny_project, annotation)
              for index, annotation in enumerate(annotations, start=1)}
    restored = reconstruct_instances(tiny_project.export_dir / "instances" / "img_a.png",
                                     tiny_project.export_dir / "instances" / "img_a.json")

    assert sorted(restored) == list(range(1, 12))
    for index, mask in stored.items():
        assert restored[index].dtype == bool
        np.testing.assert_array_equal(restored[index], mask, err_msg=f"instance {index}")

    # The picture itself says, for every pixel, the smallest annotation that covers it.
    winners = brute_force_winners([(a["annotation_id"], a["area"], stored[index])
                                   for index, a in enumerate(annotations, start=1)])
    index_of = {a["annotation_id"]: index for index, a in enumerate(annotations, start=1)}
    expected = np.zeros(IMAGE_SHAPE, dtype=np.uint16)
    for annotation_id, index in index_of.items():
        expected[winners == annotation_id] = index
    np.testing.assert_array_equal(instances(tiny_project), expected)

    # The scene really has what makes the sidecar necessary: H (instance 8) cannot be seen
    # in the picture at all, and D (4) wins the pixels it shares with E (5).
    assert not (instances(tiny_project) == 8).any()
    assert restored[8].sum() == 200
    assert instances(tiny_project)[108, 158] == 4


def test_hidden_runs_are_row_runs_with_an_exclusive_end(tiny_project, conn, l1, l2, draw):
    draw(conn, tiny_project, l1, 10, 10, 30, 20)   # A: rows 10-19, columns 10-29
    draw(conn, tiny_project, l2, 14, 12, 18, 15)   # B: rows 12-14, columns 14-17, inside A
    export_project(conn, tiny_project)

    first, second = sidecar(tiny_project)["instances"]
    assert first["hidden_runs"] == [[12, 14, 18], [13, 14, 18], [14, 14, 18]]  # [y, x0, x1)
    assert second["hidden_runs"] == []


def test_a_row_can_have_several_runs(tiny_project, conn, l1, l2, draw):
    draw(conn, tiny_project, l1, 10, 30, 30, 31)   # A: one row, columns 10-29
    draw(conn, tiny_project, l2, 12, 30, 14, 31)   # B: two pixels inside A
    draw(conn, tiny_project, l2, 18, 30, 20, 31)   # C: two other pixels inside A
    export_project(conn, tiny_project)

    assert sidecar(tiny_project)["instances"][0]["hidden_runs"] == [[30, 12, 14], [30, 18, 20]]


def test_instance_numbers_follow_the_annotation_numbers_not_the_sizes(
        tiny_project, conn, l1, l2, draw):
    big = draw(conn, tiny_project, l1, 50, 50, 90, 90)
    small = draw(conn, tiny_project, l2, 60, 60, 70, 70)
    export_project(conn, tiny_project)

    described = sidecar(tiny_project)["instances"]
    assert [(i["index"], i["annotation_id"]) for i in described] == [
        (1, big["annotation_id"]), (2, small["annotation_id"])]
    picture = instances(tiny_project)
    assert (picture[65, 65], picture[55, 55], picture[0, 0]) == (2, 1, 0)


def test_sidecar_describes_each_instance(tiny_project, conn, l1, l2, draw):
    first = draw(conn, tiny_project, l1, 50, 50, 90, 90)                  # inside img_a_b00
    second = draw(conn, tiny_project, l2, 200, 120, 210, 130, unsure=True)  # outside the boxes
    set_status(conn, "img_a", "done", "pai")
    export_project(conn, tiny_project)

    described = sidecar(tiny_project)
    assert list(described) == ["image_id", "width", "height", "status", "wrong_boxes",
                               "instances"]
    assert list(described["instances"][0]) == [
        "index", "annotation_id", "label_id", "label", "unsure", "source", "linked_boxes",
        "bbox", "area", "hidden_runs"]
    assert described == {
        "image_id": "img_a", "width": 300, "height": 200, "status": "done", "wrong_boxes": [],
        "instances": [
            {"index": 1, "annotation_id": first["annotation_id"], "label_id": l1["label_id"],
             "label": "L1", "unsure": False, "source": "box", "linked_boxes": ["img_a_b00"],
             "bbox": [50, 50, 90, 90], "area": 1600, "hidden_runs": []},
            {"index": 2, "annotation_id": second["annotation_id"], "label_id": l2["label_id"],
             "label": "L2", "unsure": True, "source": "expert_added", "linked_boxes": [],
             "bbox": [200, 120, 210, 130], "area": 100, "hidden_runs": []},
        ]}


def test_unsure_annotations_are_ordinary_instances(tiny_project, conn, l1, l2, draw):
    draw(conn, tiny_project, l1, 100, 100, 130, 130)
    draw(conn, tiny_project, l2, 110, 110, 116, 116, unsure=True)
    export_project(conn, tiny_project)

    assert instances(tiny_project)[112, 112] == 2     # the small unsure one is the smallest
    assert instances(tiny_project)[102, 102] == 1


def test_the_current_mask_of_each_annotation_is_exported(
        tiny_project, conn, l1, l2, draw, png_of):
    # A label-only version reuses the file of the version before, and a new drawing gets a file
    # of its own: the export must follow ``mask_path`` and not guess ``_v<version>``.
    relabelled = draw(conn, tiny_project, l1, 50, 50, 70, 70)
    update_annotation(conn, tiny_project, relabelled["annotation_id"], 1, "pai",
                      label_id=l2["label_id"])
    redrawn = draw(conn, tiny_project, l1, 120, 120, 140, 140)
    update_annotation(conn, tiny_project, redrawn["annotation_id"], 1, "pai",
                      mask_png=png_of(np.ones((5, 5), dtype=bool)), offset_xy=(200, 150))
    export_project(conn, tiny_project)

    expected = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    expected[50:70, 50:70] = l2["label_id"]           # the new label, the old drawing
    expected[150:155, 200:205] = l1["label_id"]       # the new drawing, not the old one
    np.testing.assert_array_equal(semantic(tiny_project), expected)


def test_label_renames_show_in_the_next_export(tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    rename_label(conn, l1["label_id"], "Cárie oclusal", "pai")
    export_project(conn, tiny_project)

    assert sidecar(tiny_project)["instances"][0]["label"] == "Cárie oclusal"
    assert json.loads(manifest(tiny_project)["img_a"]["annotations_by_label"]) == {
        "Cárie oclusal": 1}


# --------------------------------------------------------------------------- file formats


def test_pixel_files_are_8_bit_and_16_bit_grey_pngs_at_full_resolution(
        tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    draw(conn, tiny_project, l1, 15, 15, 35, 35, image_id="img_c")  # img_c is a colour JPEG
    export_project(conn, tiny_project)

    for image_id in ("img_a", "img_c"):
        semantic_file = tiny_project.export_dir / "semantic" / f"{image_id}.png"
        instance_file = tiny_project.export_dir / "instances" / f"{image_id}.png"
        with Image.open(semantic_file) as picture:
            assert (picture.mode, picture.size) == ("L", (300, 200))
        with Image.open(instance_file) as picture:
            assert (picture.mode, picture.size) == ("I;16", (300, 200))
        # Bytes 24 and 25 of a PNG are the bit depth and the colour type (0 = grey).
        assert semantic_file.read_bytes()[24:26] == bytes([8, 0])
        assert instance_file.read_bytes()[24:26] == bytes([16, 0])


def test_instance_numbers_above_255_survive_in_16_bits(tiny_project, conn, l1, draw):
    for column in range(260):
        draw(conn, tiny_project, l1, column, 0, column + 1, 1)    # 260 one-pixel annotations
    export_project(conn, tiny_project)

    assert instances(tiny_project)[0, :260].tolist() == list(range(1, 261))
    assert sidecar(tiny_project)["instances"][-1]["index"] == 260


# The plan's test.
def test_labels_json_lists_ids_and_colors(tiny_project, conn, l1, l2, draw):
    create_label(conn, "Cárie, \"oclusal\"", "pai")
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    # The label picker puts the label used last first, so its order is not the order of the
    # numbers; labels.json must be sorted by number all the same.
    assert [label["label_id"] for label in list_labels(conn)] == [1, 3, 2]
    export_project(conn, tiny_project)

    text = (tiny_project.export_dir / "labels.json").read_text(encoding="utf-8")
    assert json.loads(text) == [
        {"id": 1, "name": "L1", "color": PALETTE[0]},
        {"id": 2, "name": "L2", "color": PALETTE[1]},
        {"id": 3, "name": "Cárie, \"oclusal\"", "color": PALETTE[2]},
    ]
    assert "Cárie" in text                          # UTF-8 text, not á escapes
    assert all(set(label) == {"id", "name", "color"} for label in json.loads(text))


def test_labels_json_is_an_empty_list_for_a_project_without_labels(tiny_project, conn):
    export_project(conn, tiny_project)

    assert json.loads((tiny_project.export_dir / "labels.json").read_text(encoding="utf-8")) == []


# --------------------------------------------------------------------------- deleted annotations


# The plan's test.
def test_deleted_annotations_not_exported(tiny_project, conn, l1, l2, draw):
    first = draw(conn, tiny_project, l1, 50, 50, 90, 90)
    doomed = draw(conn, tiny_project, l2, 150, 50, 190, 90)       # linked to img_a_b01
    third = draw(conn, tiny_project, l1, 100, 120, 120, 140)
    delete_annotation(conn, doomed["annotation_id"], doomed["version"], "pai")
    export_project(conn, tiny_project)

    described = sidecar(tiny_project)["instances"]
    assert [(i["index"], i["annotation_id"]) for i in described] == [
        (1, first["annotation_id"]), (2, third["annotation_id"])]    # numbered again, 1..N
    expected = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    expected[50:90, 50:90] = l1["label_id"]
    expected[120:140, 100:120] = l1["label_id"]
    np.testing.assert_array_equal(semantic(tiny_project), expected)
    assert sorted(set(instances(tiny_project).ravel().tolist())) == [0, 1, 2]
    row = manifest(tiny_project)["img_a"]
    assert row["n_annotations"] == "2"
    assert json.loads(row["annotations_by_label"]) == {"L1": 2}      # no L2: it was deleted
    assert row["boxes_linked"] == "1"                                # img_a_b01 is open again


# --------------------------------------------------------------------------- which images


def test_an_annotated_image_is_exported_and_a_blank_one_is_not(tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    export_project(conn, tiny_project)

    exported = sorted(path.name for path in (tiny_project.export_dir / "semantic").iterdir())
    assert exported == ["img_a.png"]
    assert sorted(path.name for path in (tiny_project.export_dir / "instances").iterdir()) == [
        "img_a.json", "img_a.png"]
    assert sorted(manifest(tiny_project)) == ["img_a", "img_b", "img_c"]   # the manifest has all


def test_a_done_image_without_annotations_is_exported_with_blank_masks(tiny_project, conn, l1):
    set_status(conn, "img_b", "done", "pai")
    export_project(conn, tiny_project)

    assert not semantic(tiny_project, "img_b").any()
    assert semantic(tiny_project, "img_b").shape == IMAGE_SHAPE
    assert not instances(tiny_project, "img_b").any()
    described = sidecar(tiny_project, "img_b")
    assert (described["status"], described["wrong_boxes"], described["instances"]) == (
        "done", [], [])
    assert reconstruct_instances(tiny_project.export_dir / "instances" / "img_b.png",
                                 tiny_project.export_dir / "instances" / "img_b.json") == {}


def test_a_wrong_box_exports_the_image_but_a_cleared_one_does_not(tiny_project, conn, l1):
    set_box_decision(conn, tiny_project, "img_c_b00", "wrong_box", "artefact", "pai")
    set_box_decision(conn, tiny_project, "img_a_b00", "wrong_box", "healthy", "pai")
    set_box_decision(conn, tiny_project, "img_a_b00", "cleared", None, "pai")   # taken back
    export_project(conn, tiny_project)

    assert [path.name for path in (tiny_project.export_dir / "semantic").iterdir()] == [
        "img_c.png"]
    assert sidecar(tiny_project, "img_c")["wrong_boxes"] == ["img_c_b00"]
    assert sidecar(tiny_project, "img_c")["instances"] == []
    assert not semantic(tiny_project, "img_c").any()
    rows = manifest(tiny_project)
    assert (rows["img_c"]["boxes_wrong"], rows["img_a"]["boxes_wrong"]) == ("1", "0")


def test_an_image_whose_only_annotation_was_deleted_is_not_exported(
        tiny_project, conn, l1, draw):
    only = draw(conn, tiny_project, l1, 50, 50, 90, 90)
    delete_annotation(conn, only["annotation_id"], only["version"], "pai")
    export_project(conn, tiny_project)

    assert list((tiny_project.export_dir / "semantic").iterdir()) == []
    assert manifest(tiny_project)["img_a"]["n_annotations"] == "0"


@pytest.mark.parametrize("status", ["in_progress", "skipped", "todo"])
def test_an_annotated_image_is_exported_whatever_its_status(
        tiny_project, conn, l1, draw, status):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    set_status(conn, "img_a", status, "pai")
    export_project(conn, tiny_project)

    assert (tiny_project.export_dir / "semantic" / "img_a.png").is_file()
    assert sidecar(tiny_project)["status"] == status
    assert manifest(tiny_project)["img_a"]["status"] == status


# --------------------------------------------------------------------------- manifest


def test_manifest_has_every_image_with_the_documented_columns(tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 55, 55, 95, 95)    # img_a only
    export_project(conn, tiny_project)

    text = (tiny_project.export_dir / "manifest.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == (
        "image_id,status,annotator,n_annotations,annotations_by_label,boxes_total,boxes_linked,"
        "boxes_wrong,n_expert_added,done_at")
    rows = manifest(tiny_project)
    assert list(rows) == ["img_a", "img_b", "img_c"]                  # sorted by image_id
    assert rows["img_b"] == {                                         # nothing done on it
        "image_id": "img_b", "status": "todo", "annotator": "", "n_annotations": "0",
        "annotations_by_label": "{}", "boxes_total": "0", "boxes_linked": "0",
        "boxes_wrong": "0", "n_expert_added": "0", "done_at": ""}
    assert rows["img_c"]["boxes_total"] == "1"
    # Plain \n line ends. Read as bytes: reading as text would turn \r\n into \n.
    assert b"\r" not in (tiny_project.export_dir / "manifest.csv").read_bytes()


# The plan's test.
def test_wrong_boxes_and_manifest_row(tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 55, 55, 95, 95)    # inside img_a_b00, so linked to it
    set_box_decision(conn, tiny_project, "img_a_b01", "wrong_box", "healthy", "pai")
    export_project(conn, tiny_project)

    row = manifest(tiny_project)["img_a"]
    assert (row["boxes_total"], row["boxes_linked"], row["boxes_wrong"]) == ("2", "1", "1")
    assert json.loads(row["annotations_by_label"]) == {"L1": 1}
    assert sidecar(tiny_project)["wrong_boxes"] == ["img_a_b01"]


def test_wrong_boxes_are_only_those_whose_latest_decision_is_wrong_box(
        tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 55, 55, 95, 95)
    set_box_decision(conn, tiny_project, "img_a_b00", "wrong_box", None, "pai")
    set_box_decision(conn, tiny_project, "img_a_b00", "cleared", None, "pai")
    set_box_decision(conn, tiny_project, "img_a_b01", "cleared", None, "pai")
    set_box_decision(conn, tiny_project, "img_a_b01", "wrong_box", None, "pai")
    export_project(conn, tiny_project)

    assert sidecar(tiny_project)["wrong_boxes"] == ["img_a_b01"]
    assert manifest(tiny_project)["img_a"]["boxes_wrong"] == "1"


def test_manifest_counts_linked_boxes_and_expert_added_annotations(
        tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 55, 55, 95, 95)       # linked to img_a_b00
    draw(conn, tiny_project, l1, 60, 60, 70, 70)       # linked to img_a_b00 as well
    draw(conn, tiny_project, l1, 250, 150, 270, 170)   # in no box: expert-added
    export_project(conn, tiny_project)

    row = manifest(tiny_project)["img_a"]
    assert (row["n_annotations"], row["boxes_total"], row["boxes_linked"]) == ("3", "2", "1")
    assert row["n_expert_added"] == "1"


def test_manifest_shows_the_annotator_and_the_time_an_image_was_done(
        tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 55, 55, 95, 95)
    set_status(conn, "img_a", "done", "pai")
    export_project(conn, tiny_project)

    row = manifest(tiny_project)["img_a"]
    stored = conn.execute("SELECT done_at FROM images WHERE image_id = 'img_a'").fetchone()
    assert row["status"] == "done" and row["annotator"] == "pai"
    assert row["done_at"] == stored["done_at"] != ""


def test_done_at_is_blank_unless_the_image_is_done_now(tiny_project, conn, l1, draw):
    # ``images.done_at`` keeps the last time the image became done, even after it is opened again
    # for review (see images.set_status); in the manifest it is only there while it is done.
    draw(conn, tiny_project, l1, 55, 55, 95, 95)
    set_status(conn, "img_a", "done", "pai")
    set_status(conn, "img_a", "in_progress", "pai")
    export_project(conn, tiny_project)

    row = manifest(tiny_project)["img_a"]
    assert (row["status"], row["done_at"]) == ("in_progress", "")


def test_manifest_label_names_with_commas_quotes_and_accents_round_trip(
        tiny_project, conn, l1, draw):
    tricky = create_label(conn, 'Cárie, "oclusal"', "pai")
    draw(conn, tiny_project, tricky, 55, 55, 95, 95)
    draw(conn, tiny_project, tricky, 100, 120, 120, 140)
    draw(conn, tiny_project, l1, 200, 120, 210, 130)
    export_project(conn, tiny_project)

    row = manifest(tiny_project)["img_a"]
    assert json.loads(row["annotations_by_label"]) == {'Cárie, "oclusal"': 2, "L1": 1}
    assert "Cárie" in (tiny_project.export_dir / "manifest.csv").read_text(encoding="utf-8")


def test_manifest_of_a_project_with_no_registered_images_is_just_the_header(
        tiny_project, conn):
    export_project(conn, tiny_project)     # no sync_images: the database has no image yet

    text = (tiny_project.export_dir / "manifest.csv").read_text(encoding="utf-8")
    assert text == ("image_id,status,annotator,n_annotations,annotations_by_label,boxes_total,"
                    "boxes_linked,boxes_wrong,n_expert_added,done_at\n")
    assert list((tiny_project.export_dir / "semantic").iterdir()) == []   # the folders exist
    assert list((tiny_project.export_dir / "instances").iterdir()) == []


def test_a_project_without_boxes_exports_without_boxes(plain_project, draw):
    with closing(open_db(plain_project)) as plain_conn:
        sync_images(plain_conn, plain_project)
        label = create_label(plain_conn, "L1", "pai")
        draw(plain_conn, plain_project, label, 5, 5, 15, 15)
        export_project(plain_conn, plain_project)

    described = sidecar(plain_project)
    assert described["wrong_boxes"] == []
    assert described["instances"][0]["source"] is None
    assert described["instances"][0]["linked_boxes"] == []
    row = manifest(plain_project)["img_a"]
    assert (row["boxes_total"], row["boxes_linked"], row["boxes_wrong"],
            row["n_expert_added"]) == ("0", "0", "0", "0")


# --------------------------------------------------------------------------- return value


def test_export_returns_counts(tiny_project, conn, l1, l2, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    draw(conn, tiny_project, l2, 150, 50, 190, 90)
    set_status(conn, "img_b", "done", "pai")

    counts = export_project(conn, tiny_project)

    assert counts == {"labels": 2, "images_total": 3, "images_exported": 2, "images_done": 1,
                      "annotations": 2}


# --------------------------------------------------------------------------- the folder swap


def test_a_second_export_replaces_the_first_completely(tiny_project, conn, l1, draw):
    only = draw(conn, tiny_project, l1, 50, 50, 90, 90)
    export_project(conn, tiny_project)
    assert (tiny_project.export_dir / "semantic" / "img_a.png").is_file()

    delete_annotation(conn, only["annotation_id"], only["version"], "pai")
    draw(conn, tiny_project, l1, 15, 15, 35, 35, image_id="img_c")
    export_project(conn, tiny_project)

    assert sorted(tree(tiny_project.export_dir)) == [
        ".annotator-export", "instances/img_c.json", "instances/img_c.png", "labels.json",
        "manifest.csv", "semantic/img_c.png"]         # nothing of the first export is left
    assert hidden_entries(tiny_project.export_dir.parent) == []


def test_exporting_unchanged_work_twice_gives_identical_files(tiny_project, conn, l1, l2, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    draw(conn, tiny_project, l2, 60, 60, 70, 70, unsure=True)
    set_status(conn, "img_a", "done", "pai")
    export_project(conn, tiny_project)
    first = tree(tiny_project.export_dir)

    export_project(conn, tiny_project)

    assert tree(tiny_project.export_dir) == first        # nothing in the files is a timestamp


def test_each_project_exports_only_its_own_work(tiny_project, conn, l1, draw, plain_project):
    with closing(open_db(plain_project)) as plain_conn:
        sync_images(plain_conn, plain_project)
        other = create_label(plain_conn, "Outro", "pai")
        draw(plain_conn, plain_project, other, 5, 5, 15, 15)
        draw(conn, tiny_project, l1, 50, 50, 90, 90)
        export_project(conn, tiny_project)
        export_project(plain_conn, plain_project)

    assert tiny_project.export_dir != plain_project.export_dir
    for cfg, name, area in ((tiny_project, "L1", 1600), (plain_project, "Outro", 100)):
        labels = json.loads((cfg.export_dir / "labels.json").read_text(encoding="utf-8"))
        assert [label["name"] for label in labels] == [name]
        assert [(i["label"], i["area"]) for i in sidecar(cfg)["instances"]] == [(name, area)]


def test_the_export_folder_and_its_parents_are_created(tmp_path, tiny_project, conn, l1):
    nested = replace(tiny_project, export_dir=tmp_path / "data" / "deeper" / "expert")
    export_project(conn, nested)

    assert (nested.export_dir / "manifest.csv").is_file()
    assert hidden_entries(nested.export_dir.parent) == []


def test_a_failed_export_keeps_the_previous_one_and_leaves_no_temporary_folder(
        tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    export_project(conn, tiny_project)
    before = tree(tiny_project.export_dir)
    second = draw(conn, tiny_project, l1, 15, 15, 35, 35, image_id="img_c")
    mask_file = current_mask_path(conn, tiny_project, second["annotation_id"])
    mask_file.unlink()                                 # the file of an annotation has gone

    with pytest.raises(ProjectError, match=mask_file.name):
        export_project(conn, tiny_project)

    assert tree(tiny_project.export_dir) == before
    assert hidden_entries(tiny_project.export_dir.parent) == []


def test_a_mask_that_does_not_fit_its_bbox_is_refused(tiny_project, conn, l1, draw):
    annotation = draw(conn, tiny_project, l1, 50, 50, 90, 90)
    save_mask(current_mask_path(conn, tiny_project, annotation["annotation_id"]),
              np.ones((3, 3), dtype=bool))             # not the 40 x 40 that the bbox says

    with pytest.raises(ProjectError, match="does not fit"):
        export_project(conn, tiny_project)

    assert not tiny_project.export_dir.exists()
    assert hidden_entries(tiny_project.export_dir.parent) == []


def test_a_failed_swap_puts_the_previous_export_back(
        tiny_project, conn, l1, draw, monkeypatch):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    export_project(conn, tiny_project)
    before = tree(tiny_project.export_dir)
    draw(conn, tiny_project, l1, 15, 15, 35, 35, image_id="img_c")

    real_rename = os.rename

    def rename_that_fails_for_the_new_folder(source, target, *args, **kwargs):
        if "building" in os.path.basename(source):     # the step that moves the new export in
            raise OSError("the disk went away")
        return real_rename(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "rename", rename_that_fails_for_the_new_folder)
    with pytest.raises(OSError, match="the disk went away"):
        export_project(conn, tiny_project)
    monkeypatch.undo()

    assert tree(tiny_project.export_dir) == before
    assert hidden_entries(tiny_project.export_dir.parent) == []


@pytest.mark.parametrize("where", ["project", "images", "inputs", "everything"])
def test_export_refuses_a_folder_that_holds_the_projects_own_inputs(
        tmp_path, tiny_files, tiny_project, conn, where):
    # The swap deletes the old export_dir as a whole. If a mistyped setting pointed it at the
    # project, at the images or at a folder above them, the export would delete those.
    folder = {"project": tiny_project.dir, "images": tiny_project.images_dir,
              "inputs": tiny_files, "everything": tmp_path}[where]

    with pytest.raises(ProjectError, match="export_dir"):
        export_project(conn, replace(tiny_project, export_dir=folder))

    assert sorted(path.name for path in tiny_project.images_dir.iterdir()) == [
        "img_a.png", "img_b.png", "img_c.jpg"]
    assert (tiny_files / "boxes.json").is_file() and (tiny_project.dir / "project.yaml").is_file()


@pytest.mark.parametrize("held", ["the boxes file", "the queue file"])
def test_export_refuses_a_folder_that_holds_the_boxes_or_the_queue_file(
        tmp_path, tiny_files, tiny_project, conn, held):
    # Here the images are somewhere else, so only one of the data files is in the way.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cfg = replace(tiny_project, images_dir=elsewhere, export_dir=tiny_files,
                  boxes_file=tiny_files / "boxes.json" if held == "the boxes file" else None,
                  queue_file=tiny_files / "splits.json" if held == "the queue file" else None)

    with pytest.raises(ProjectError, match=held):
        export_project(conn, cfg)

    assert (tiny_files / "boxes.json").is_file() and (tiny_files / "splits.json").is_file()


def test_export_refuses_a_file_where_the_folder_should_be(tiny_project, conn):
    tiny_project.export_dir.write_text("not a folder")

    with pytest.raises(ProjectError, match="not a folder"):
        export_project(conn, tiny_project)

    assert tiny_project.export_dir.read_text() == "not a folder"
    assert hidden_entries(tiny_project.export_dir.parent) == []


# --------------------------------------------------------------------------- what export_dir may be
#
# The swap deletes the old export_dir as a whole, so export_dir is an allow-list: a folder that is
# not there yet, an empty one, or an earlier export of the same project. Anything else, and every
# place where a project keeps its data, is refused, and the data is left exactly as it was.


@pytest.fixture
def worked_on(tiny_project, conn, l1, draw):
    """The tiny project with one annotation drawn and one backup made: work that must survive."""
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    backup_project(tiny_project)
    return tiny_project


def assert_the_work_is_untouched(cfg):
    """The project of ``worked_on`` still has its settings, its annotation, mask and backup."""
    assert (cfg.dir / "project.yaml").is_file()
    with closing(open_db(cfg)) as check:      # (a new, empty database if state/ had gone)
        assert check.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1
    assert [path.name for path in (cfg.state_dir / "instance_masks").iterdir()] == ["1_v1.png"]
    assert len(list((cfg.dir / "backups").glob("*.zip"))) == 1


@pytest.mark.parametrize("where", ["state", "state/instance_masks", "backups"])
def test_export_refuses_a_folder_where_the_project_keeps_its_data(worked_on, conn, where):
    # state/ holds the database and the masks, backups/ the zips: replacing either deletes them.
    with pytest.raises(ProjectError, match="export_dir"):
        export_project(conn, replace(worked_on, export_dir=worked_on.dir / where))

    assert_the_work_is_untouched(worked_on)
    assert hidden_entries(worked_on.dir) == [] and hidden_entries(worked_on.state_dir) == []


@pytest.mark.parametrize("where", ["the other project", "its state", "its backups",
                                   "the projects folder"])
def test_export_refuses_a_folder_of_another_project(tiny_project, conn, l1, plain_project, draw,
                                                    where):
    # Two projects side by side: a second project given "--export annotator/projects/CariesXrays"
    # would replace the first project as a whole.
    with closing(open_db(plain_project)) as plain_conn:
        sync_images(plain_conn, plain_project)
        draw(plain_conn, plain_project, create_label(plain_conn, "Outro", "pai"), 5, 5, 15, 15)
    backup_project(plain_project)
    folder = {"the other project": plain_project.dir, "its state": plain_project.state_dir,
              "its backups": plain_project.dir / "backups",
              "the projects folder": plain_project.dir.parent}[where]

    with pytest.raises(ProjectError, match="export_dir"):
        export_project(conn, replace(tiny_project, export_dir=folder))

    assert (plain_project.dir / "project.yaml").is_file()
    with closing(open_db(plain_project)) as plain_conn:
        assert plain_conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1
    assert len(list((plain_project.dir / "backups").glob("*.zip"))) == 1


def test_export_refuses_a_folder_that_holds_files_of_its_own(tmp_path, tiny_project, conn, l1):
    folder = tmp_path / "expert"
    (folder / "notes").mkdir(parents=True)
    (folder / "thesis.docx").write_bytes(b"years of work")
    (folder / "labels.json").write_text("[]\n", encoding="utf-8")   # export files change nothing

    with pytest.raises(ProjectError, match="thesis.docx"):
        export_project(conn, replace(tiny_project, export_dir=folder))

    assert sorted(path.name for path in folder.iterdir()) == ["labels.json", "notes", "thesis.docx"]
    assert (folder / "thesis.docx").read_bytes() == b"years of work"
    assert hidden_entries(tmp_path) == []


def test_an_export_says_in_a_hidden_marker_which_project_it_is(tiny_project, conn, l1):
    export_project(conn, tiny_project)

    marker = tiny_project.export_dir / ".annotator-export"
    assert json.loads(marker.read_text(encoding="utf-8")) == {"project": "tiny"}


def test_export_refuses_to_replace_the_export_of_another_project(
        tmp_path, tiny_project, conn, l1, draw, plain_project):
    # Two projects given the same export_dir would replace each other's export: the marker says
    # whose export the folder holds.
    shared = tmp_path / "shared_export"
    with closing(open_db(plain_project)) as plain_conn:
        sync_images(plain_conn, plain_project)
        export_project(plain_conn, replace(plain_project, export_dir=shared))
    before = tree(shared)
    draw(conn, tiny_project, l1, 50, 50, 90, 90)

    with pytest.raises(ProjectError, match="'plain'"):
        export_project(conn, replace(tiny_project, export_dir=shared))

    assert tree(shared) == before
    assert hidden_entries(tmp_path) == []


def test_export_refuses_a_marker_it_cannot_read(tmp_path, tiny_project, conn, l1):
    folder = tmp_path / "expert"
    folder.mkdir()
    (folder / ".annotator-export").write_text("{not json", encoding="utf-8")

    with pytest.raises(ProjectError, match="export_dir"):
        export_project(conn, replace(tiny_project, export_dir=folder))

    assert (folder / ".annotator-export").read_text(encoding="utf-8") == "{not json"


@pytest.mark.parametrize("before", ["missing", "empty", "its own export",
                                    "its own export, without a marker", "with a .DS_Store"])
def test_export_replaces_a_new_or_empty_folder_or_an_earlier_export_of_its_own(
        tmp_path, tiny_project, conn, l1, draw, before):
    cfg = replace(tiny_project, export_dir=tmp_path / "expert")
    if before != "missing":
        cfg.export_dir.mkdir()
    if before.startswith("its own export"):
        export_project(conn, cfg)
    if before == "its own export, without a marker":      # an export made before markers were
        (cfg.export_dir / ".annotator-export").unlink()
    if before == "with a .DS_Store":                      # macOS leaves one in a folder it shows
        (cfg.export_dir / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    draw(conn, tiny_project, l1, 50, 50, 90, 90)

    export_project(conn, cfg)

    assert sorted(tree(cfg.export_dir)) == [
        ".annotator-export", "instances/img_a.json", "instances/img_a.png", "labels.json",
        "manifest.csv", "semantic/img_a.png"]
    assert hidden_entries(tmp_path) == []


# --------------------------------------------------------------------------- one snapshot


def test_an_export_reads_one_consistent_snapshot_of_the_database(
        tiny_project, conn, l1, draw, monkeypatch):
    # The server keeps saving while an export runs. If the export asked the database its
    # questions one by one, a save in between could make its answers disagree with each other
    # (one more annotation, but the old count of linked boxes). So the export reads the database
    # in one read transaction. Here a second connection saves another annotation right after the
    # export has listed the annotations of img_a.
    draw(conn, tiny_project, l1, 55, 55, 95, 95)            # img_a, in img_a_b00
    real_list = export_module.list_annotations
    interruptions = []

    def list_and_then_let_the_expert_save(connection, image_id, *args, **kwargs):
        listed = real_list(connection, image_id, *args, **kwargs)
        if not interruptions:
            interruptions.append(image_id)
            with closing(open_db(tiny_project)) as server:
                draw(server, tiny_project, l1, 155, 55, 195, 95)   # img_a, in img_a_b01
        return listed

    monkeypatch.setattr(export_module, "list_annotations", list_and_then_let_the_expert_save)
    export_project(conn, tiny_project)

    assert interruptions == ["img_a"]
    assert [i["annotation_id"] for i in sidecar(tiny_project)["instances"]] == [1]
    row = manifest(tiny_project)["img_a"]
    assert (row["n_annotations"], row["boxes_linked"]) == ("1", "1")    # they agree
    assert not conn.in_transaction                                       # nothing left open

    export_project(conn, tiny_project)                                   # the next one has it
    row = manifest(tiny_project)["img_a"]
    assert (row["n_annotations"], row["boxes_linked"]) == ("2", "2")

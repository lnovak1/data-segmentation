"""Tests for annotator.annotations: saving, changing, linking and deleting annotations.

The tiny project has three 300 x 200 images that are shown as they are (scale 1), so a pixel of
the display is a pixel of the image, and three boxes (xmin, ymin, xmax, ymax, the max edges not
included): ``img_a_b00`` (50, 50, 100, 100) and ``img_a_b01`` (150, 50, 200, 100) on img_a, and
``img_c_b00`` (10, 10, 40, 40) on img_c. The ``plain`` project has no boxes. The label "Cárie"
(the ``carie`` fixture) is created in each test that needs one, with the images registered.

Annotations are made with the fixtures of ``conftest.py``: ``draw(conn, cfg, label, x0, y0, x1,
y1)`` saves a rectangle, and ``png_of(mask)`` makes the PNG for a drawing of any other shape.

The tests are grouped by what they check: placing a drawing in the image, creating (the
rectangles' labels, boxes and the mask file), versions and their history, soft deletes, links to
boxes, listing, ids that do not exist, times, and transactions (what a failed save leaves behind,
and how a repeated one is answered). The tests that the plan names are marked with a comment.
"""

import itertools
import re
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image

from annotator import annotations
from annotator.annotations import (
    EmptyMaskError,
    UnknownAnnotationError,
    UnknownLabelError,
    VersionConflictError,
    create_annotation,
    current_mask_path,
    delete_annotation,
    get_annotation,
    list_annotations,
    set_links,
    update_annotation,
)
from annotator.boxes import UnknownBoxError, box_status, unresolved_boxes
from annotator.db import open_db
from annotator.images import UnknownImageError, sync_images
from annotator.labels import (
    LabelInUseError,
    LabelNotFoundError,
    create_label,
    delete_label,
    list_labels,
    rename_label,
)
from annotator.masks import InvalidMaskError, load_mask, place_mask
from annotator.project import create_project


@pytest.fixture
def carie(tiny_project, conn):
    """The tiny project with its three images registered, and one label, "Cárie" (returned)."""
    sync_images(conn, tiny_project)
    return create_label(conn, "Cárie", "pai")


@pytest.fixture
def clock(monkeypatch):
    """A fake clock for ``annotator.annotations``: every reading is one second after the one before.

    Two real readings made one after the other can fall in the same millisecond, and then a test
    of "which came first" could not tell them apart. The first reading is 09:00:00.
    """
    start = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)
    readings = itertools.count()
    monkeypatch.setattr(
        annotations, "utc_now",
        lambda: (start + timedelta(seconds=next(readings))).isoformat(timespec="milliseconds"))


def table_count(conn, table):
    """How many rows a table has."""
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def annotation_row(conn, annotation_id):
    """One row of the annotations table (the current state of an annotation), as a dict."""
    return dict(conn.execute("SELECT * FROM annotations WHERE annotation_id = ?",
                             (annotation_id,)).fetchone())


def version_rows(conn, annotation_id):
    """Every row of the history of an annotation, oldest version first, as dicts."""
    return [dict(row) for row in conn.execute(
        "SELECT * FROM annotation_versions WHERE annotation_id = ? ORDER BY version",
        (annotation_id,))]


def link_rows(conn, annotation_id):
    """The ids of the boxes that the box_links table says the annotation is linked to."""
    return sorted(row["box_id"] for row in conn.execute(
        "SELECT box_id FROM box_links WHERE annotation_id = ?", (annotation_id,)))


def mask_files(cfg):
    """The names of the files in the project's folder of instance masks (none if no folder)."""
    folder = cfg.state_dir / "instance_masks"
    return sorted(path.name for path in folder.iterdir()) if folder.is_dir() else []


def rectangle(rows, columns):
    """A mask of ``rows`` x ``columns`` pixels that is set everywhere."""
    return np.ones((rows, columns), dtype=bool)


# --------------------------------------------------------------------------- placing a drawing


def test_place_mask_clips_to_image():
    # The plan's test: 10 x 10 pixels at (295, 5) stick out of a 300 x 200 image on the right.
    mask, bbox = place_mask(rectangle(10, 10), (295, 5), 1.0, (300, 200))
    assert bbox == (295, 5, 300, 15)
    assert mask.shape == (10, 5) and mask.sum() == 50


def test_place_mask_upsamples_display_scale():
    # The plan's test: shown at half size, every display pixel is 2 x 2 pixels of the image.
    mask, bbox = place_mask(rectangle(4, 4), (10, 10), 0.5, (300, 200))
    assert bbox == (20, 20, 28, 28)
    assert mask.shape == (8, 8) and mask.sum() == 64


# --------------------------------------------------------------------------- creating


def test_create_links_box_and_writes_v1(tiny_project, conn, carie, draw):
    # The plan's test: a drawing inside img_a_b00 is linked to it, and is saved as version 1.
    annotation = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    assert annotation == {
        "annotation_id": 1, "image_id": "img_a", "label_id": carie["label_id"],
        "label_name": "Cárie", "color": carie["color"], "unsure": False, "deleted": False,
        "source": "box", "linked_boxes": ["img_a_b00"], "bbox": [60, 60, 80, 80], "area": 400,
        "version": 1}
    assert (tiny_project.state_dir / "instance_masks" / "1_v1.png").is_file()
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b01"]    # b00 is resolved now


def test_create_stores_the_row_and_its_first_version(tiny_project, conn, carie, draw):
    annotation = draw(conn, tiny_project, carie, 60, 60, 80, 80, client_uuid="abc", unsure=True,
                      annotator="filho", active_seconds=12.5, stroke_count=3)
    row = annotation_row(conn, annotation["annotation_id"])
    assert (row["client_uuid"], row["image_id"], row["label_id"], row["annotator"],
            row["source"], row["unsure"], row["deleted"], row["links_manual"]) == (
        "abc", "img_a", carie["label_id"], "filho", "box", 1, 0, 0)
    assert (row["mask_path"], row["x0"], row["y0"], row["x1"], row["y1"], row["area"]) == (
        "instance_masks/1_v1.png", 60, 60, 80, 80, 400)    # the path is relative to state/
    assert (row["active_seconds"], row["stroke_count"], row["version"]) == (12.5, 3, 1)
    assert link_rows(conn, 1) == ["img_a_b00"]

    [first] = version_rows(conn, 1)
    assert (first["version"], first["label_id"], first["unsure"], first["deleted"],
            first["mask_path"], first["x0"], first["y0"], first["x1"], first["y1"], first["area"],
            first["linked_boxes"], first["annotator"], first["active_seconds"],
            first["stroke_count"]) == (
        1, carie["label_id"], 1, 0, "instance_masks/1_v1.png", 60, 60, 80, 80, 400,
        '["img_a_b00"]', "filho", 12.5, 3)
    assert first["saved_at"] == row["created_at"] == row["updated_at"]
    assert current_mask_path(conn, tiny_project, 1) == (
        tiny_project.state_dir / "instance_masks" / "1_v1.png")


def test_the_stored_mask_is_the_drawing_in_full_resolution_tight_bounds(
        tiny_project, conn, carie, png_of):
    crop = np.zeros((10, 12), dtype=bool)
    crop[2:5, 3:9] = True                       # three rows of six pixels ...
    crop[5:8, 3:5] = True                       # ... and a foot of three rows of two: an L
    annotation = create_annotation(conn, tiny_project, "img_a", "u1", png_of(crop), (100, 120),
                                   carie["label_id"], False, "pai", 5.0, 2)
    assert annotation["bbox"] == [103, 122, 109, 128]       # the crop's corner + the L's bounds
    assert annotation["area"] == 24

    path = tiny_project.state_dir / "instance_masks" / "1_v1.png"
    assert np.array_equal(load_mask(path), crop[2:8, 3:9])  # the L, without the empty margins
    with Image.open(path) as stored:
        assert (stored.format, stored.mode) == ("PNG", "1")


def test_the_transparent_margin_of_the_png_is_not_part_of_the_mask(
        tiny_project, conn, carie, png_of):
    picture = png_of(rectangle(10, 10), (40, 40))           # a 40 x 40 PNG, drawn in a corner
    annotation = create_annotation(conn, tiny_project, "img_a", "u1", picture, (60, 60),
                                   carie["label_id"], False, "pai", 1.0, 1)
    assert annotation["bbox"] == [60, 60, 70, 70] and annotation["area"] == 100


def test_a_stroke_running_past_the_image_edge_is_clipped(tiny_project, conn, carie, png_of):
    # 50 x 30 display pixels with the corner at (280, -10): out of the image on the right and top.
    annotation = create_annotation(conn, tiny_project, "img_a", "u1", png_of(rectangle(30, 50)),
                                   (280, -10), carie["label_id"], False, "pai", 1.0, 1)
    assert annotation["bbox"] == [280, 0, 300, 20] and annotation["area"] == 400
    assert load_mask(current_mask_path(conn, tiny_project, 1)).shape == (20, 20)


@pytest.fixture
def big_project(tmp_path):
    """A project of two images too large to be shown as they are.

    ``half`` is 8192 x 1000, shown at exactly half its size (scale 0.5), and ``wide`` is
    5472 x 3648, a 20-megapixel photo, shown at 4096 pixels wide (scale 4096 / 5472).
    """
    folder = tmp_path / "big_images"
    folder.mkdir()
    Image.new("L", (8192, 1000)).save(folder / "half.png")
    Image.new("L", (5472, 3648)).save(folder / "wide.png")
    return create_project(tmp_path / "projects", "big", images=folder)


def test_a_drawing_made_at_display_scale_is_stored_in_full_resolution(big_project, png_of):
    with closing(open_db(big_project)) as big:
        sync_images(big, big_project)
        label = create_label(big, "Cárie", "pai")

        # Shown at half size, every display pixel is 2 x 2 pixels of the image: 10 x 6 display
        # pixels at (100, 20) are 20 x 12 pixels at (200, 40).
        half = create_annotation(big, big_project, "half", "u1", png_of(rectangle(6, 10)),
                                 (100, 20), label["label_id"], False, "pai", 1.0, 1)
        assert half["bbox"] == [200, 40, 220, 52] and half["area"] == 240
        half_mask = load_mask(current_mask_path(big, big_project, half["annotation_id"]))
        assert half_mask.shape == (12, 20)

        # At a scale that is not a simple fraction, the position and size are the display's
        # divided by the scale, to within a pixel.
        scale = 4096 / 5472
        wide = create_annotation(big, big_project, "wide", "u2", png_of(rectangle(100, 100)),
                                 (1000, 500), label["label_id"], False, "pai", 1.0, 1)
        x0, y0, x1, y1 = wide["bbox"]
        assert (x0, y0) == pytest.approx((1000 / scale, 500 / scale), abs=1)
        assert (x1 - x0, y1 - y0) == pytest.approx((100 / scale, 100 / scale), abs=1)
        assert wide["area"] == (x1 - x0) * (y1 - y0)


def test_outside_boxes_is_expert_added(tiny_project, conn, carie, draw):
    # The plan's test: between the two boxes of img_a (x = 50..99 and x = 150..199).
    annotation = draw(conn, tiny_project, carie, 110, 60, 140, 90)
    assert annotation["source"] == "expert_added" and annotation["linked_boxes"] == []
    assert link_rows(conn, annotation["annotation_id"]) == []
    # Drawing something the boxes missed does not settle any box.
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]


def test_an_image_without_boxes_in_a_project_with_boxes_is_expert_added(
        tiny_project, conn, carie, draw):
    annotation = draw(conn, tiny_project, carie, 60, 60, 80, 80, image_id="img_b")
    assert annotation["source"] == "expert_added" and annotation["linked_boxes"] == []


def test_project_without_boxes_has_no_source(plain_project, draw):
    # The plan's test: "box or expert_added" means nothing where there are no boxes.
    with closing(open_db(plain_project)) as plain:
        sync_images(plain, plain_project)
        label = create_label(plain, "Cárie", "pai")
        annotation = draw(plain, plain_project, label, 60, 60, 80, 80)
        assert annotation["source"] is None and annotation["linked_boxes"] == []
        assert annotation_row(plain, annotation["annotation_id"])["source"] is None


def test_majority_box_wins(tiny_project, conn, carie, png_of):
    # The plan's test: one drawing in two parts, 70 pixels inside img_a_b00 (x = 50..99) and
    # 30 inside img_a_b01 (x = 150..199); it is linked to the one that holds most of it.
    crop = np.zeros((10, 103), dtype=bool)
    crop[:, 0:7] = True                         # x = 60..66 : 70 pixels
    crop[:, 100:103] = True                     # x = 160..162 : 30 pixels
    annotation = create_annotation(conn, tiny_project, "img_a", "u1", png_of(crop), (60, 60),
                                   carie["label_id"], False, "pai", 1.0, 1)
    assert annotation["area"] == 100
    assert annotation["linked_boxes"] == ["img_a_b00"] and annotation["source"] == "box"
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b01"]

    crop = np.zeros((10, 107), dtype=bool)
    crop[:, 0:3] = True                         # x = 60..62 : 30 pixels
    crop[:, 100:107] = True                     # x = 160..166 : 70 pixels
    other = create_annotation(conn, tiny_project, "img_a", "u2", png_of(crop), (60, 60),
                              carie["label_id"], False, "pai", 1.0, 1)
    assert other["linked_boxes"] == ["img_a_b01"]


def test_empty_mask_rejected(tiny_project, conn, carie, png_of):
    # The plan's test, and the ways a drawing can come to have no pixel.
    nothing = [
        (png_of(np.zeros((20, 20), dtype=bool)), (60, 60)),     # a transparent picture
        (png_of(rectangle(20, 20)), (300, 0)),                  # all past the right edge
        (png_of(rectangle(20, 20)), (-20, 0)),                  # all past the left edge
        (png_of(rectangle(20, 20)), (0, 200)),                  # all below the image
    ]
    for picture, offset in nothing:
        with pytest.raises(EmptyMaskError):
            create_annotation(conn, tiny_project, "img_a", "u1", picture, offset,
                              carie["label_id"], False, "pai", 1.0, 1)
    assert table_count(conn, "annotations") == 0 and mask_files(tiny_project) == []


@pytest.mark.parametrize("data", [b"", b"not a picture at all"])
def test_a_file_that_is_not_a_png_is_rejected(tiny_project, conn, carie, data):
    with pytest.raises(InvalidMaskError):
        create_annotation(conn, tiny_project, "img_a", "u1", data, (60, 60),
                          carie["label_id"], False, "pai", 1.0, 1)
    assert table_count(conn, "annotations") == 0 and mask_files(tiny_project) == []


def test_repeated_client_uuid_returns_same(tiny_project, conn, carie, draw):
    # The plan's test: the iPad sends the same drawing twice (a double tap on Save, or a retry
    # after a timeout), and gets the same annotation, saved once.
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80, client_uuid="abc")
    again = draw(conn, tiny_project, carie, 60, 60, 80, 80, client_uuid="abc")
    assert again == first
    assert table_count(conn, "annotations") == 1 and table_count(conn, "annotation_versions") == 1
    assert mask_files(tiny_project) == ["1_v1.png"]

    # The repeat is answered with what is stored, whatever it carries.
    other = create_label(conn, "Restauração", "pai")
    assert draw(conn, tiny_project, other, 120, 120, 140, 140, client_uuid="abc") == first
    assert table_count(conn, "annotations") == 1 and mask_files(tiny_project) == ["1_v1.png"]

    # And if the annotation has changed since, the repeat shows it as it is now.
    edited = update_annotation(conn, tiny_project, 1, 1, "pai", unsure=True)
    assert draw(conn, tiny_project, carie, 60, 60, 80, 80, client_uuid="abc") == edited


@pytest.mark.parametrize("client_uuid", ["", "   ", None])
def test_a_save_without_a_client_uuid_is_refused(tiny_project, conn, carie, png_of, client_uuid):
    # An empty id would make every such save "the same drawing" as the one before.
    with pytest.raises(ValueError, match="client_uuid"):
        create_annotation(conn, tiny_project, "img_a", client_uuid, png_of(rectangle(20, 20)),
                          (60, 60), carie["label_id"], False, "pai", 1.0, 1)
    assert table_count(conn, "annotations") == 0


def test_unknown_label_rejected(tiny_project, conn, carie, draw):
    with pytest.raises(UnknownLabelError) as error:
        draw(conn, tiny_project, {"label_id": 99}, 60, 60, 80, 80)
    assert "99" in str(error.value)
    assert table_count(conn, "annotations") == 0 and mask_files(tiny_project) == []


def test_unknown_label_is_the_error_of_the_labels_module():
    # One condition, one error class: the plan's name is another name for the labels' one.
    assert UnknownLabelError is LabelNotFoundError


def test_unknown_image_rejected(tiny_project, conn, carie, draw):
    for image_id in ("img_zz", "img_a.png", "../x"):        # only registered ids are accepted
        with pytest.raises(UnknownImageError):
            draw(conn, tiny_project, carie, 60, 60, 80, 80, image_id=image_id)
    assert table_count(conn, "annotations") == 0


def test_an_image_that_is_in_the_folder_but_not_registered_is_rejected(tiny_project, conn, draw):
    label = create_label(conn, "Cárie", "pai")              # the images were not registered
    with pytest.raises(UnknownImageError):
        draw(conn, tiny_project, label, 60, 60, 80, 80)


# --------------------------------------------------------------------------- versions


def test_label_change_bumps_version_and_keeps_history(tiny_project, conn, carie, draw):
    # The plan's test.
    other = create_label(conn, "Restauração", "pai")
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)

    second = update_annotation(conn, tiny_project, first["annotation_id"], 1, "filho",
                               label_id=other["label_id"])
    assert second == {**first, "label_id": other["label_id"], "label_name": "Restauração",
                      "color": other["color"], "version": 2}

    rows = version_rows(conn, first["annotation_id"])
    assert [(r["version"], r["label_id"], r["annotator"]) for r in rows] == [
        (1, carie["label_id"], "pai"), (2, other["label_id"], "filho")]
    assert (tiny_project.state_dir / "instance_masks" / "1_v1.png").is_file()   # still there
    # The row is the author's; the versions say who saved each one.
    assert annotation_row(conn, first["annotation_id"])["annotator"] == "pai"


def test_a_version_that_does_not_change_the_mask_reuses_the_mask_file(
        tiny_project, conn, carie, draw, png_of):
    other = create_label(conn, "Restauração", "pai")
    draw(conn, tiny_project, carie, 60, 60, 80, 80)
    update_annotation(conn, tiny_project, 1, 1, "pai", label_id=other["label_id"])      # v2
    update_annotation(conn, tiny_project, 1, 2, "pai", unsure=True)                     # v3
    # Nothing was drawn, so no new file: the versions point to the one file they share.
    assert mask_files(tiny_project) == ["1_v1.png"]
    assert {row["mask_path"] for row in version_rows(conn, 1)} == {"instance_masks/1_v1.png"}
    assert annotation_row(conn, 1)["mask_path"] == "instance_masks/1_v1.png"
    assert current_mask_path(conn, tiny_project, 1).name == "1_v1.png"

    # A new drawing is named for the version it makes, not for the last file.
    update_annotation(conn, tiny_project, 1, 3, "pai", mask_png=png_of(rectangle(10, 10)),
                      offset_xy=(60, 60))
    assert mask_files(tiny_project) == ["1_v1.png", "1_v4.png"]
    assert current_mask_path(conn, tiny_project, 1).name == "1_v4.png"


def test_a_new_mask_is_a_new_file_and_the_old_one_is_kept(
        tiny_project, conn, carie, draw, png_of):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    old = tiny_project.state_dir / "instance_masks" / "1_v1.png"
    old_bytes = old.read_bytes()

    second = update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=png_of(rectangle(10, 30)),
                               offset_xy=(65, 70))
    assert second == {**first, "version": 2, "bbox": [65, 70, 95, 80], "area": 300}
    assert mask_files(tiny_project) == ["1_v1.png", "1_v2.png"]
    assert old.read_bytes() == old_bytes                    # version 1 is exactly as it was
    assert load_mask(current_mask_path(conn, tiny_project, 1)).shape == (10, 30)

    v1, v2 = version_rows(conn, 1)
    assert (v1["mask_path"], v1["x0"], v1["x1"], v1["area"]) == (
        "instance_masks/1_v1.png", 60, 80, 400)
    assert (v2["mask_path"], v2["x0"], v2["x1"], v2["area"]) == (
        "instance_masks/1_v2.png", 65, 95, 300)
    row = annotation_row(conn, 1)
    assert (row["mask_path"], row["x0"], row["y0"], row["x1"], row["y1"], row["area"]) == (
        "instance_masks/1_v2.png", 65, 70, 95, 80, 300)


def test_the_unsure_flag_is_part_of_the_history(tiny_project, conn, carie, draw):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    flagged = update_annotation(conn, tiny_project, 1, 1, "pai", unsure=True)
    assert flagged == {**first, "unsure": True, "version": 2}
    cleared = update_annotation(conn, tiny_project, 1, 2, "pai", unsure=False)
    assert cleared == {**first, "version": 3}
    assert [row["unsure"] for row in version_rows(conn, 1)] == [0, 1, 0]


def test_stale_version_conflicts(tiny_project, conn, carie, draw, png_of):
    # The plan's test: a second tab, or a second device, saves from a version that is out of date.
    draw(conn, tiny_project, carie, 60, 60, 80, 80)
    second = update_annotation(conn, tiny_project, 1, 1, "pai", unsure=True)

    with pytest.raises(VersionConflictError) as error:
        update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=png_of(rectangle(10, 10)),
                          offset_xy=(65, 65))
    assert error.value.current_version == 2
    assert "version 2" in str(error.value)
    with pytest.raises(VersionConflictError) as error:
        delete_annotation(conn, 1, 1, "pai")
    assert error.value.current_version == 2
    with pytest.raises(VersionConflictError):
        set_links(conn, tiny_project, 1, 1, [], "pai")
    with pytest.raises(VersionConflictError):                   # a version from the future
        update_annotation(conn, tiny_project, 1, 7, "pai", unsure=False)

    # Nothing was changed by the refused saves: not the annotation, nor the history, nor the files.
    assert get_annotation(conn, 1) == second
    assert len(version_rows(conn, 1)) == 2
    assert mask_files(tiny_project) == ["1_v1.png"]


def test_time_and_strokes_add_up_over_the_versions(tiny_project, conn, carie, draw, png_of):
    other = create_label(conn, "Restauração", "pai")
    draw(conn, tiny_project, carie, 60, 60, 80, 80, active_seconds=12.0, stroke_count=3)
    update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=png_of(rectangle(10, 10)),
                      offset_xy=(60, 60), active_seconds=8.5, stroke_count=2)
    update_annotation(conn, tiny_project, 1, 2, "pai", label_id=other["label_id"],
                      active_seconds=4.0)

    # The annotation holds the total, and each version the share that went into it.
    row = annotation_row(conn, 1)
    assert (row["active_seconds"], row["stroke_count"]) == (24.5, 5)
    assert [(r["active_seconds"], r["stroke_count"]) for r in version_rows(conn, 1)] == [
        (12.0, 3), (8.5, 2), (4.0, 0)]


@pytest.mark.parametrize("seconds", [-5.0, float("nan"), float("inf")])
def test_time_that_makes_no_sense_counts_as_zero(tiny_project, conn, carie, draw, seconds):
    draw(conn, tiny_project, carie, 60, 60, 80, 80, active_seconds=10.0, stroke_count=3)
    update_annotation(conn, tiny_project, 1, 1, "pai", unsure=True, active_seconds=seconds,
                      stroke_count=-4)
    row = annotation_row(conn, 1)
    assert (row["active_seconds"], row["stroke_count"]) == (10.0, 3)


def test_update_refuses_what_it_cannot_apply(tiny_project, conn, carie, draw, png_of):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    with pytest.raises(ValueError, match="offset_xy"):          # a drawing needs to say where it is
        update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=png_of(rectangle(10, 10)))
    with pytest.raises(UnknownLabelError):
        update_annotation(conn, tiny_project, 1, 1, "pai", label_id=99)
    with pytest.raises(EmptyMaskError):
        update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=png_of(rectangle(10, 10)),
                          offset_xy=(400, 0))
    with pytest.raises(InvalidMaskError):
        update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=b"nope", offset_xy=(0, 0))
    assert get_annotation(conn, 1) == first
    assert len(version_rows(conn, 1)) == 1 and mask_files(tiny_project) == ["1_v1.png"]


# --------------------------------------------------------------------------- deleting


def test_delete_unresolves_box(tiny_project, conn, carie, draw):
    # The plan's test: the only annotation linked to img_a_b00 is deleted.
    annotation = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b01"]

    deleted = delete_annotation(conn, annotation["annotation_id"], 1, "pai")
    assert deleted["deleted"] is True and deleted["version"] == 2
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]


def test_delete_is_a_soft_delete_with_a_version_of_its_own(tiny_project, conn, carie, draw):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    deleted = delete_annotation(conn, 1, 1, "filho")
    assert deleted == {**first, "deleted": True, "version": 2}

    # The row stays, with its file and its links, and the deletion is in the history.
    assert table_count(conn, "annotations") == 1
    assert annotation_row(conn, 1)["deleted"] == 1
    assert get_annotation(conn, 1) == deleted
    v1, v2 = version_rows(conn, 1)
    assert (v1["deleted"], v2["deleted"], v2["annotator"]) == (0, 1, "filho")
    assert v2["mask_path"] == v1["mask_path"] and mask_files(tiny_project) == ["1_v1.png"]
    assert link_rows(conn, 1) == ["img_a_b00"]
    assert v2["linked_boxes"] == '["img_a_b00"]'

    # It is out of the way of the image, unless it is asked for.
    assert list_annotations(conn, "img_a") == []
    assert list_annotations(conn, "img_a", include_deleted=True) == [deleted]
    # And the label still counts it as a use, so the label cannot be deleted from under it.
    assert [label["n_uses"] for label in list_labels(conn)] == [1]
    with pytest.raises(LabelInUseError):
        delete_label(conn, carie["label_id"])


# --------------------------------------------------------------------------- links


def test_manual_links_survive_mask_edit(tiny_project, conn, carie, draw, png_of):
    # The plan's test: the expert chose the box by hand, and redrawing does not undo the choice.
    draw(conn, tiny_project, carie, 60, 60, 80, 80)             # linked to img_a_b00 on its own
    chosen = set_links(conn, tiny_project, 1, 1, ["img_a_b01"], "pai")
    assert chosen["linked_boxes"] == ["img_a_b01"] and chosen["version"] == 2
    assert annotation_row(conn, 1)["links_manual"] == 1

    # The new drawing is still inside img_a_b00, but the links are no longer the program's to set.
    edited = update_annotation(conn, tiny_project, 1, 2, "pai", mask_png=png_of(rectangle(15, 15)),
                               offset_xy=(62, 62))
    assert edited["version"] == 3 and edited["bbox"] == [62, 62, 77, 77]
    assert edited["linked_boxes"] == ["img_a_b01"] and edited["source"] == "box"
    assert link_rows(conn, 1) == ["img_a_b01"]
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00"]


def test_a_new_mask_links_again_unless_the_links_were_set_by_hand(
        tiny_project, conn, carie, draw, png_of):
    draw(conn, tiny_project, carie, 60, 60, 80, 80)                         # inside img_a_b00

    # Moved into the other box: the link moves with it, and the old one is gone.
    moved = update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=png_of(rectangle(20, 20)),
                              offset_xy=(160, 60))
    assert moved["linked_boxes"] == ["img_a_b01"] and moved["source"] == "box"
    assert link_rows(conn, 1) == ["img_a_b01"]

    # Moved out of every box: no link, and it becomes something the expert added.
    outside = update_annotation(conn, tiny_project, 1, 2, "pai",
                                mask_png=png_of(rectangle(20, 20)), offset_xy=(110, 110))
    assert outside["linked_boxes"] == [] and outside["source"] == "expert_added"
    assert link_rows(conn, 1) == []
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]

    # And back into a box.
    back = update_annotation(conn, tiny_project, 1, 3, "pai", mask_png=png_of(rectangle(20, 20)),
                             offset_xy=(60, 60))
    assert back["linked_boxes"] == ["img_a_b00"] and back["source"] == "box"

    # Each version of the history remembers the links it had.
    assert [r["linked_boxes"] for r in version_rows(conn, 1)] == [
        '["img_a_b00"]', '["img_a_b01"]', "[]", '["img_a_b00"]']
    assert annotation_row(conn, 1)["links_manual"] == 0


def test_a_change_that_is_not_a_drawing_does_not_touch_the_links(tiny_project, conn, carie, draw):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    other = create_label(conn, "Restauração", "pai")
    update_annotation(conn, tiny_project, 1, 1, "pai", label_id=other["label_id"])
    flagged = update_annotation(conn, tiny_project, 1, 2, "pai", unsure=True)
    assert flagged["linked_boxes"] == first["linked_boxes"] == ["img_a_b00"]
    assert flagged["source"] == "box"
    assert [r["linked_boxes"] for r in version_rows(conn, 1)] == ['["img_a_b00"]'] * 3


def test_set_links_replaces_the_links_and_is_a_version(tiny_project, conn, carie, draw):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)                 # img_a_b00
    outside = draw(conn, tiny_project, carie, 110, 60, 140, 90)             # expert_added
    assert outside["source"] == "expert_added"

    # The boxes come in any order, and one twice. The annotation becomes one of a box.
    linked = set_links(conn, tiny_project, outside["annotation_id"], 1,
                       ["img_a_b01", "img_a_b00", "img_a_b01"], "filho")
    assert linked == {**outside, "linked_boxes": ["img_a_b00", "img_a_b01"], "source": "box",
                      "version": 2}
    assert link_rows(conn, 2) == ["img_a_b00", "img_a_b01"]
    assert annotation_row(conn, 2)["links_manual"] == 1

    # A box can have several annotations, and an annotation several boxes.
    statuses = {s["box_id"]: s for s in box_status(conn, tiny_project, "img_a")}
    assert statuses["img_a_b00"]["linked_annotations"] == [first["annotation_id"], 2]
    assert statuses["img_a_b01"]["linked_annotations"] == [2]

    # The history has the new links and who made them, and the drawing is not touched.
    v1, v2 = version_rows(conn, 2)
    assert (v1["linked_boxes"], v2["linked_boxes"], v2["annotator"]) == (
        "[]", '["img_a_b00", "img_a_b01"]', "filho")
    assert v2["mask_path"] == v1["mask_path"]
    assert mask_files(tiny_project) == ["1_v1.png", "2_v1.png"]


def test_set_links_can_take_every_link_away(tiny_project, conn, carie, draw, png_of):
    draw(conn, tiny_project, carie, 60, 60, 80, 80)                         # img_a_b00
    unlinked = set_links(conn, tiny_project, 1, 1, [], "pai")
    assert unlinked["linked_boxes"] == [] and unlinked["source"] == "expert_added"
    assert unlinked["version"] == 2
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]

    # It was the expert's choice, so redrawing inside img_a_b00 does not link it again.
    again = update_annotation(conn, tiny_project, 1, 2, "pai", mask_png=png_of(rectangle(10, 10)),
                              offset_xy=(60, 60))
    assert again["linked_boxes"] == [] and again["source"] == "expert_added"


def test_set_links_refuses_boxes_that_are_not_on_the_image(tiny_project, conn, carie, draw):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)                 # on img_a
    with pytest.raises(UnknownBoxError) as error:
        set_links(conn, tiny_project, 1, 1, ["img_c_b00"], "pai")           # a box of img_c
    assert error.value.box_id == "img_c_b00" and "img_a" in str(error.value)
    with pytest.raises(UnknownBoxError):
        set_links(conn, tiny_project, 1, 1, ["nope"], "pai")
    with pytest.raises(UnknownBoxError):                                    # all or nothing
        set_links(conn, tiny_project, 1, 1, ["img_a_b01", "nope"], "pai")

    assert get_annotation(conn, 1) == first
    assert annotation_row(conn, 1)["links_manual"] == 0 and len(version_rows(conn, 1)) == 1
    assert link_rows(conn, 1) == ["img_a_b00"]


def test_set_links_in_a_project_without_boxes(plain_project, draw):
    with closing(open_db(plain_project)) as plain:
        sync_images(plain, plain_project)
        label = create_label(plain, "Cárie", "pai")
        draw(plain, plain_project, label, 60, 60, 80, 80)
        with pytest.raises(UnknownBoxError):
            set_links(plain, plain_project, 1, 1, ["img_a_b00"], "pai")
        unlinked = set_links(plain, plain_project, 1, 1, [], "pai")         # nothing to say
        assert unlinked["linked_boxes"] == [] and unlinked["source"] is None


# --------------------------------------------------------------------------- listing


def test_list_annotations(tiny_project, conn, carie, draw):
    a = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    b = draw(conn, tiny_project, carie, 110, 60, 140, 90)
    c = draw(conn, tiny_project, carie, 10, 10, 40, 40, image_id="img_c")

    assert list_annotations(conn, "img_a") == [a, b]            # in the order they were made
    assert list_annotations(conn, "img_c") == [c]
    assert list_annotations(conn, "img_b") == []
    assert list_annotations(conn, "img_zz") == []
    assert list_annotations(conn, "img_a")[0] == get_annotation(conn, a["annotation_id"])

    gone = delete_annotation(conn, b["annotation_id"], 1, "pai")
    assert list_annotations(conn, "img_a") == [a]
    assert list_annotations(conn, "img_a", include_deleted=True) == [a, gone]


def test_annotations_carry_the_current_name_and_colour_of_their_label(
        tiny_project, conn, carie, draw):
    draw(conn, tiny_project, carie, 60, 60, 80, 80)
    rename_label(conn, carie["label_id"], "Cárie oclusal", "pai")
    [annotation] = list_annotations(conn, "img_a")
    assert (annotation["label_name"], annotation["color"]) == ("Cárie oclusal", carie["color"])
    assert annotation["version"] == 1                           # renaming a label is not an edit


def test_unknown_annotation_rejected(tiny_project, conn, carie, png_of):
    calls = [
        lambda: get_annotation(conn, 42),
        lambda: current_mask_path(conn, tiny_project, 42),
        lambda: update_annotation(conn, tiny_project, 42, 1, "pai", unsure=True),
        lambda: update_annotation(conn, tiny_project, 42, 1, "pai",
                                  mask_png=png_of(rectangle(10, 10)), offset_xy=(0, 0)),
        lambda: delete_annotation(conn, 42, 1, "pai"),
        lambda: set_links(conn, tiny_project, 42, 1, [], "pai"),
    ]
    for call in calls:
        with pytest.raises(UnknownAnnotationError) as error:
            call()
        assert error.value.annotation_id == 42
        assert str(error.value) == "there is no annotation with the number 42 in the project"
        assert isinstance(error.value, KeyError)        # the number is a key the table lacks


# --------------------------------------------------------------------------- times and labels


def test_times_are_utc_text_in_the_form_of_the_whole_database(tiny_project, conn, carie, draw):
    draw(conn, tiny_project, carie, 60, 60, 80, 80)
    update_annotation(conn, tiny_project, 1, 1, "pai", unsure=True)
    form = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00")
    row = annotation_row(conn, 1)
    saved = [r["saved_at"] for r in version_rows(conn, 1)]
    for text in (row["created_at"], row["updated_at"], *saved):
        assert form.fullmatch(text)
        assert abs(datetime.now(timezone.utc) - datetime.fromisoformat(text)) < timedelta(minutes=1)
    assert row["created_at"] <= row["updated_at"]


def test_every_save_stamps_the_row_and_its_version_with_the_same_time(
        tiny_project, conn, carie, draw, clock):
    draw(conn, tiny_project, carie, 60, 60, 80, 80)                             # 09:00:00
    update_annotation(conn, tiny_project, 1, 1, "pai", unsure=True)             # 09:00:01
    delete_annotation(conn, 1, 2, "pai")                                        # 09:00:02
    row = annotation_row(conn, 1)
    assert row["created_at"] == "2026-10-11T09:00:00.000+00:00"
    assert row["updated_at"] == "2026-10-11T09:00:02.000+00:00"
    assert [r["saved_at"] for r in version_rows(conn, 1)] == [
        "2026-10-11T09:00:00.000+00:00", "2026-10-11T09:00:01.000+00:00",
        "2026-10-11T09:00:02.000+00:00"]


def test_saving_an_annotation_moves_its_label_to_the_top_of_the_picker(
        tiny_project, conn, carie, draw, clock):
    other = create_label(conn, "Restauração", "pai")
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    draw(conn, tiny_project, other, 110, 60, 140, 90)
    assert [label["name"] for label in list_labels(conn)] == ["Restauração", "Cárie"]

    update_annotation(conn, tiny_project, first["annotation_id"], 1, "pai", unsure=True)
    assert [label["name"] for label in list_labels(conn)] == ["Cárie", "Restauração"]


# --------------------------------------------------------------------------- transactions


def break_the_history_table(conn):
    """Make every write to the history table fail, as a full disk or a crash would."""
    conn.execute("CREATE TRIGGER no_history BEFORE INSERT ON annotation_versions "
                 "BEGIN SELECT RAISE(ABORT, 'disk on fire'); END")


def test_a_failed_save_leaves_no_row_and_no_file(tiny_project, conn, carie, draw):
    break_the_history_table(conn)
    with pytest.raises(sqlite3.IntegrityError, match="disk on fire"):
        draw(conn, tiny_project, carie, 60, 60, 80, 80)
    assert not conn.in_transaction
    assert table_count(conn, "annotations") == 0 and table_count(conn, "box_links") == 0
    # The mask had been written by then: it is taken away again, with any temporary file.
    assert mask_files(tiny_project) == []


def test_a_failed_update_leaves_the_annotation_as_it_was(tiny_project, conn, carie, draw, png_of):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    break_the_history_table(conn)
    with pytest.raises(sqlite3.IntegrityError, match="disk on fire"):
        update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=png_of(rectangle(10, 30)),
                          offset_xy=(160, 60))
    assert get_annotation(conn, 1) == first
    assert link_rows(conn, 1) == ["img_a_b00"] and len(version_rows(conn, 1)) == 1
    assert mask_files(tiny_project) == ["1_v1.png"]

    # Nothing is left in the way: once the fault is gone, the same save works.
    conn.execute("DROP TRIGGER no_history")
    second = update_annotation(conn, tiny_project, 1, 1, "pai", mask_png=png_of(rectangle(10, 30)),
                               offset_xy=(160, 60))
    assert second["version"] == 2 and mask_files(tiny_project) == ["1_v1.png", "1_v2.png"]


def test_a_refused_operation_leaves_no_lock_behind(tiny_project, conn, carie, draw, png_of):
    draw(conn, tiny_project, carie, 60, 60, 80, 80)
    with pytest.raises(VersionConflictError):
        update_annotation(conn, tiny_project, 1, 9, "pai", unsure=True)
    with pytest.raises(UnknownLabelError):
        update_annotation(conn, tiny_project, 1, 1, "pai", label_id=99)
    with pytest.raises(EmptyMaskError):
        create_annotation(conn, tiny_project, "img_a", "u2", png_of(np.zeros((9, 9), dtype=bool)),
                          (60, 60), carie["label_id"], False, "pai", 1.0, 1)
    with pytest.raises(UnknownBoxError):
        set_links(conn, tiny_project, 1, 1, ["nope"], "pai")
    with pytest.raises(UnknownAnnotationError):
        delete_annotation(conn, 9, 1, "pai")
    assert not conn.in_transaction
    with closing(open_db(tiny_project)) as second:
        second.execute("PRAGMA busy_timeout = 0")       # fail now instead of waiting for the lock
        update_annotation(second, tiny_project, 1, 1, "filho", unsure=True)
    assert get_annotation(conn, 1)["version"] == 2


def test_changes_are_committed(tiny_project, conn, carie, draw):
    # A request opens its own connection, so what one connection wrote has to be committed.
    draw(conn, tiny_project, carie, 60, 60, 80, 80)
    update_annotation(conn, tiny_project, 1, 1, "pai", unsure=True)
    set_links(conn, tiny_project, 1, 2, ["img_a_b01"], "pai")
    delete_annotation(conn, 1, 3, "pai")
    with closing(open_db(tiny_project)) as second:
        assert get_annotation(second, 1)["version"] == 4
        assert len(version_rows(second, 1)) == 4


def test_a_repeat_that_comes_while_the_first_save_is_not_yet_committed_gets_the_first(
        tiny_project, conn, carie, draw):
    # The iPad does not hear back in time and sends the save again. Request 1 (the test, on
    # `conn`) has saved the annotation and has not committed yet; request 2, in another thread
    # and on its own connection, carries the same client_uuid. If request 2 looked for the
    # client_uuid before waiting for the lock it would find nothing, and would then fail on the
    # database's UNIQUE rule or save a second copy. It must wait first, then find the annotation.
    ready, go = threading.Event(), threading.Event()
    outcome = {}

    def request_2():
        second = open_db(tiny_project)  # a connection can only be used by the thread that made it
        try:
            ready.set()
            go.wait(5)
            outcome["annotation"] = draw(second, tiny_project, carie, 60, 60, 80, 80,
                                         client_uuid="same")
        except Exception as error:  # recorded here, checked by the test below
            outcome["error"] = error
        finally:
            second.close()

    thread = threading.Thread(target=request_2, daemon=True)
    thread.start()
    assert ready.wait(5)

    conn.execute("BEGIN IMMEDIATE")
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80, client_uuid="same")
    go.set()
    time.sleep(0.3)  # long enough for request 2 to run into the lock
    conn.commit()

    thread.join(10)
    assert not thread.is_alive()
    assert "error" not in outcome, outcome
    assert outcome["annotation"] == first
    assert table_count(conn, "annotations") == 1 and mask_files(tiny_project) == ["1_v1.png"]


def test_annotation_functions_take_part_in_a_transaction_the_caller_has_open(
        tiny_project, conn, carie, draw):
    conn.execute("BEGIN IMMEDIATE")
    draw(conn, tiny_project, carie, 60, 60, 80, 80)
    update_annotation(conn, tiny_project, 1, 1, "pai", unsure=True)
    set_links(conn, tiny_project, 1, 2, [], "pai")
    delete_annotation(conn, 1, 3, "pai")
    assert conn.in_transaction                  # nothing was committed behind the caller's back

    conn.rollback()                             # what happens to the caller's work is up to it
    assert table_count(conn, "annotations") == 0
    assert table_count(conn, "annotation_versions") == 0 and table_count(conn, "box_links") == 0


# --------------------------------------------------------------------------- projects


def test_annotations_of_one_project_are_not_visible_in_another(
        tiny_project, plain_project, conn, carie, draw):
    draw(conn, tiny_project, carie, 60, 60, 80, 80)
    with closing(open_db(plain_project)) as plain:
        sync_images(plain, plain_project)
        assert list_annotations(plain, "img_a") == []
        assert list_labels(plain) == []
        with pytest.raises(UnknownAnnotationError):
            get_annotation(plain, 1)
    assert mask_files(plain_project) == []
    assert mask_files(tiny_project) == ["1_v1.png"]

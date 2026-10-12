"""Tests for annotator.boxes: the reference boxes, linking a drawing to one, and decisions on them.

The tiny project has three boxes (xmin, ymin, xmax, ymax; the max edges are not included):
``img_a_b00`` (50, 50, 100, 100) and ``img_a_b01`` (150, 50, 200, 100) on img_a, none on img_b,
and ``img_c_b00`` (10, 10, 40, 40) on img_c. The ``plain`` project has no boxes at all.

The tests are grouped by what they check: reading the boxes file (and keeping the parsed file
while it does not change), choosing the box an annotation belongs to (``auto_link``, which works
on plain arrays), the expert's decisions, the status of the boxes of an image, the progress of the
project, a done image whose box is open again, and transactions. The three tests that the plan
names come first in their groups. Annotations are made with the ``draw`` fixture of
``conftest.py``, which saves a rectangle; on the tiny images, a display pixel is an image pixel.
"""

import itertools
import json
import os
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from annotator import boxes
from annotator.annotations import delete_annotation
from annotator.boxes import (
    UnknownBoxError,
    auto_link,
    box_status,
    load_boxes,
    progress,
    set_box_decision,
    unresolved_boxes,
)
from annotator.db import open_db
from annotator.images import queue, set_status, sync_images
from annotator.labels import create_label
from annotator.project import ProjectError


@pytest.fixture
def carie(tiny_project, conn):
    """The tiny project with its three images registered, and one label, "Cárie" (returned)."""
    sync_images(conn, tiny_project)
    return create_label(conn, "Cárie", "pai")


@pytest.fixture
def clock(monkeypatch):
    """A fake clock for ``annotator.boxes``: every reading is one second after the one before."""
    start = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)
    readings = itertools.count()
    monkeypatch.setattr(
        boxes, "utc_now",
        lambda: (start + timedelta(seconds=next(readings))).isoformat(timespec="milliseconds"))


def decision_rows(conn):
    """Every row of the decisions table, oldest first, as ``(box_id, decision, reason)``."""
    return [(r["box_id"], r["decision"], r["reason"]) for r in
            conn.execute("SELECT * FROM box_decisions ORDER BY row_id")]


def by_box(statuses):
    """The list that ``box_status`` returns, as ``{box_id: status}``."""
    return {status["box_id"]: status for status in statuses}


# --------------------------------------------------------------------------- the boxes file


def test_load_boxes_reads_the_shared_file(tiny_project):
    all_boxes = load_boxes(tiny_project)
    assert set(all_boxes) == {"img_a", "img_b", "img_c"}
    assert all_boxes["img_a"] == [
        {"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100},
        {"box_id": "img_a_b01", "xmin": 150, "ymin": 50, "xmax": 200, "ymax": 100}]
    assert all_boxes["img_b"] == []            # an image without boxes is in the file, with a list
    assert all_boxes["img_c"] == [
        {"box_id": "img_c_b00", "xmin": 10, "ymin": 10, "xmax": 40, "ymax": 40}]


def test_a_project_without_a_boxes_file_has_no_boxes(plain_project):
    assert plain_project.boxes_file is None
    assert load_boxes(plain_project) == {}


def test_load_boxes_sees_a_boxes_file_that_was_rewritten(tiny_project):
    # data-preparation can write a new boxes.json while the server runs; the next call sees it.
    tiny_project.boxes_file.write_text(json.dumps(
        {"img_a": [{"box_id": "new", "xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}]}),
        encoding="utf-8")
    assert load_boxes(tiny_project) == {
        "img_a": [{"box_id": "new", "xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}]}


# --------------------------------------------------------------------------- the cache
# The API asks for the boxes on almost every request (progress, box_status, the annotation that is
# being saved) and the export asks once per image, so the parsed file is kept while the file on
# disk has not changed. "Changed" means a different modification time or a different size.


def test_load_boxes_returns_the_parsed_file_again_while_it_is_unchanged(tiny_project):
    first = load_boxes(tiny_project)
    assert load_boxes(tiny_project) is first        # the same object: the file was not parsed again


def test_the_boxes_file_is_parsed_once_however_many_calls_read_it(tiny_project, conn, monkeypatch):
    # progress, box_status and unresolved_boxes all start from load_boxes. The export calls
    # box_status once per image, so a project of 3,000 images would parse boxes.json 3,000 times.
    parsed = []
    check = boxes._check_boxes

    def counting_check(cfg, data):
        parsed.append(cfg.boxes_file)
        check(cfg, data)

    monkeypatch.setattr(boxes, "_check_boxes", counting_check)
    sync_images(conn, tiny_project)
    for _ in range(3):
        progress(conn, tiny_project)
        box_status(conn, tiny_project, "img_a")
        unresolved_boxes(conn, tiny_project, "img_a")
    assert parsed == [tiny_project.boxes_file]


def test_rewriting_the_boxes_file_invalidates_the_cache(tiny_project):
    first = load_boxes(tiny_project)
    new_content = {"img_a": [{"box_id": "new", "xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}]}
    tiny_project.boxes_file.write_text(json.dumps(new_content), encoding="utf-8")

    second = load_boxes(tiny_project)
    assert second == new_content
    assert second is not first
    assert load_boxes(tiny_project) is second       # and the new content is cached in its turn


def test_a_rewrite_of_the_same_size_is_noticed_through_the_modification_time(tiny_project):
    path = tiny_project.boxes_file
    first = load_boxes(tiny_project)
    size = path.stat().st_size

    path.write_text(path.read_text(encoding="utf-8").replace("img_a_b00", "img_a_bXX"),
                    encoding="utf-8")                # the same number of bytes, other content
    stat = path.stat()
    assert stat.st_size == size
    # Make sure the clock moved: some file systems keep time in coarse steps, and the cache key
    # must not depend on two writes landing in different ticks. (Setting it is what a later
    # write does.)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000))

    second = load_boxes(tiny_project)
    assert second is not first
    assert second["img_a"][0]["box_id"] == "img_a_bXX"


def test_a_damaged_boxes_file_is_refused_not_served_from_the_cache(tiny_project):
    path = tiny_project.boxes_file
    good = path.read_text(encoding="utf-8")
    load_boxes(tiny_project)                        # now cached

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProjectError, match="cannot be read"):
        load_boxes(tiny_project)                    # the copy of the old file is not handed out
    with pytest.raises(ProjectError, match="cannot be read"):
        load_boxes(tiny_project)                    # and a failure is not cached either

    path.write_text(good + "\n", encoding="utf-8")  # repaired (another size, as the cache sees it)
    assert load_boxes(tiny_project)["img_a"][0]["box_id"] == "img_a_b00"


def test_a_vanished_boxes_file_is_a_project_error_not_a_stale_answer(tiny_project):
    load_boxes(tiny_project)
    tiny_project.boxes_file.unlink()
    with pytest.raises(ProjectError, match="cannot be read"):
        load_boxes(tiny_project)


def test_each_boxes_file_has_its_own_cache_entry(tiny_project, tmp_path):
    other_file = tmp_path / "other_boxes.json"
    other_file.write_text(json.dumps(
        {"img_x": [{"box_id": "x0", "xmin": 0, "ymin": 0, "xmax": 5, "ymax": 5}]}),
        encoding="utf-8")
    other = replace(tiny_project, boxes_file=other_file)

    tiny_boxes = load_boxes(tiny_project)
    assert set(load_boxes(other)) == {"img_x"}
    assert load_boxes(tiny_project) is tiny_boxes   # the other file did not push this one out


# --------------------------------------------------------------------------- the box of an id


def test_image_of_box_finds_the_image_that_has_the_box(tiny_project):
    assert boxes.image_of_box(tiny_project, "img_a_b01") == "img_a"
    assert boxes.image_of_box(tiny_project, "img_c_b00") == "img_c"


def test_image_of_box_refuses_an_unknown_box(tiny_project, plain_project):
    with pytest.raises(UnknownBoxError, match="img_a_b99"):
        boxes.image_of_box(tiny_project, "img_a_b99")
    with pytest.raises(UnknownBoxError):
        boxes.image_of_box(plain_project, "img_a_b00")      # a project without a boxes file


GOOD_BOX = '{"box_id": "x", "xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}'


@pytest.mark.parametrize("content, complaint", [
    ("{not json", "cannot be read"),
    ("[]", "must be a JSON object"),
    ('{"img_a": {"box_id": "x"}}', "must be a list"),
    ('{"img_a": [5]}', "must be an object"),
    ('{"img_a": [{"xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}]}', "box_id"),
    ('{"img_a": [{"box_id": 7, "xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}]}', "box_id"),
    ('{"img_a": [{"box_id": "x", "xmin": 1, "ymin": 2, "xmax": 3}]}', "ymax"),
    ('{"img_a": [{"box_id": "x", "xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4.5}]}', "ymax"),
    ('{"img_a": [{"box_id": "x", "xmin": true, "ymin": 2, "xmax": 3, "ymax": 4}]}', "xmin"),
    ('{"img_a": [{"box_id": "x", "xmin": "1", "ymin": 2, "xmax": 3, "ymax": 4}]}', "xmin"),
    (f'{{"img_a": [{GOOD_BOX}], "img_b": [{GOOD_BOX}]}}', "used twice"),   # ids must be unique
    (f'{{"img_a": [{GOOD_BOX}, {GOOD_BOX}]}}', "used twice"),
])
def test_load_boxes_refuses_a_file_that_is_not_in_the_shared_format(tiny_project, content,
                                                                    complaint):
    # Quietly skipping a bad box would tell the expert that a box was reviewed when it never
    # was, so the file is refused as a whole, and the message names the file.
    tiny_project.boxes_file.write_text(content, encoding="utf-8")
    with pytest.raises(ProjectError, match=complaint) as error:
        load_boxes(tiny_project)
    assert str(tiny_project.boxes_file) in str(error.value)


# --------------------------------------------------------------------------- auto_link

# Two boxes 10 pixels wide and 10 high, with a gap between them: A covers x = 0..9, B covers
# x = 20..29, both y = 0..9.
BOX_A = {"box_id": "A", "xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}
BOX_B = {"box_id": "B", "xmin": 20, "ymin": 0, "xmax": 30, "ymax": 10}


def striped(width, height, columns):
    """A mask of ``width`` x ``height`` set in the given column ranges, e.g. ``[(0, 7)]``."""
    mask = np.zeros((height, width), dtype=bool)
    for first, stop in columns:
        mask[:, first:stop] = True
    return mask


def test_auto_link_picks_the_box_that_holds_most_of_the_mask():
    mask = striped(30, 10, [(0, 7), (20, 23)])          # 70 pixels in A, 30 in B
    assert auto_link(mask, (0, 0, 30, 10), [BOX_A, BOX_B]) == "A"
    mask = striped(30, 10, [(0, 3), (20, 27)])          # 30 pixels in A, 70 in B
    assert auto_link(mask, (0, 0, 30, 10), [BOX_A, BOX_B]) == "B"


def test_auto_link_needs_at_least_half_of_the_pixels_inside_the_box():
    # The mask has 100 pixels. 50 in A is exactly half: that is enough ("at least 50 %") ...
    half = striped(20, 10, [(0, 5), (12, 17)])          # 50 in A, 50 in the gap
    assert auto_link(half, (0, 0, 20, 10), [BOX_A, BOX_B]) == "A"

    # ... and 49 is not: the other 51 pixels are outside every box.
    less = striped(20, 10, [(12, 17)])                  # 50 in the gap
    less[:, 0:4] = True                                 # 40 more in A
    less[0:9, 4] = True                                 # and 9 more: 49 in A
    less[0, 17] = True                                  # and one more pixel outside: 100 in all
    assert less.sum() == 100
    assert auto_link(less, (0, 0, 20, 10), [BOX_A, BOX_B]) is None


def test_auto_link_prefers_the_box_listed_first_when_two_hold_the_same():
    mask = striped(30, 10, [(0, 5), (20, 25)])          # 50 pixels in A, 50 in B
    assert auto_link(mask, (0, 0, 30, 10), [BOX_A, BOX_B]) == "A"
    assert auto_link(mask, (0, 0, 30, 10), [BOX_B, BOX_A]) == "B"


def test_auto_link_counts_the_pixels_inside_a_box_that_starts_in_the_middle_of_the_mask():
    mask = np.ones((10, 10), dtype=bool)                # x = 0..9
    box = {"box_id": "C", "xmin": 5, "ymin": 0, "xmax": 20, "ymax": 10}    # holds x = 5..9
    assert auto_link(mask, (0, 0, 10, 10), [box]) == "C"                    # half of the mask


def test_auto_link_uses_the_position_of_the_mask_in_the_image():
    mask = np.ones((4, 4), dtype=bool)
    assert auto_link(mask, (6, 6, 10, 10), [BOX_A]) == "A"          # x, y = 6..9: inside A
    assert auto_link(mask, (8, 8, 12, 12), [BOX_A]) is None         # only a quarter inside A
    assert auto_link(mask, (100, 100, 104, 104), [BOX_A]) is None   # far from every box


def test_the_max_edges_of_a_box_are_not_inside_it():
    column = np.ones((10, 1), dtype=bool)
    assert auto_link(column, (9, 0, 10, 10), [BOX_A]) == "A"        # x = 9 is the last column of A
    assert auto_link(column, (10, 0, 11, 10), [BOX_A]) is None      # x = 10 is already outside
    row = np.ones((1, 10), dtype=bool)
    assert auto_link(row, (0, 9, 10, 10), [BOX_A]) == "A"
    assert auto_link(row, (0, 10, 10, 11), [BOX_A]) is None


def test_auto_link_with_nothing_to_link():
    assert auto_link(np.ones((4, 4), dtype=bool), (0, 0, 4, 4), []) is None      # no boxes
    assert auto_link(np.zeros((4, 4), dtype=bool), (0, 0, 4, 4), [BOX_A]) is None  # no pixels


def test_auto_link_refuses_a_mask_that_does_not_fit_its_bbox():
    with pytest.raises(ValueError):
        auto_link(np.ones((4, 4), dtype=bool), (0, 0, 5, 4), [BOX_A])


# --------------------------------------------------------------------------- decisions


def test_wrong_box_resolves_and_cleared_unresolves(tiny_project, conn):
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]

    set_box_decision(conn, tiny_project, "img_a_b01", "wrong_box", "artefato", "pai")
    statuses = by_box(box_status(conn, tiny_project, "img_a"))
    assert (statuses["img_a_b01"]["resolved"], statuses["img_a_b01"]["decision"]) == (
        True, "wrong_box")
    assert (statuses["img_a_b00"]["resolved"], statuses["img_a_b00"]["decision"]) == (False, None)
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00"]

    # "Cleared" takes the flag back: the box needs an annotation or a new flag again.
    set_box_decision(conn, tiny_project, "img_a_b01", "cleared", None, "pai")
    statuses = by_box(box_status(conn, tiny_project, "img_a"))
    assert (statuses["img_a_b01"]["resolved"], statuses["img_a_b01"]["decision"]) == (
        False, "cleared")
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]


def test_the_latest_decision_is_the_one_that_counts(tiny_project, conn):
    for decision in ("wrong_box", "cleared", "wrong_box"):
        set_box_decision(conn, tiny_project, "img_a_b00", decision, None, "pai")
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b01"]    # flagged again
    # Nothing was overwritten: the box has its whole history.
    assert [decision for _, decision, _ in decision_rows(conn)] == [
        "wrong_box", "cleared", "wrong_box"]

    set_box_decision(conn, tiny_project, "img_a_b00", "cleared", None, "pai")
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]


def test_decisions_about_one_box_do_not_touch_another(tiny_project, conn):
    set_box_decision(conn, tiny_project, "img_a_b00", "wrong_box", None, "pai")
    set_box_decision(conn, tiny_project, "img_a_b01", "wrong_box", None, "pai")
    set_box_decision(conn, tiny_project, "img_a_b00", "cleared", None, "pai")
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00"]
    assert unresolved_boxes(conn, tiny_project, "img_c") == ["img_c_b00"]


def test_a_decision_records_who_why_and_when(tiny_project, conn, clock):
    set_box_decision(conn, tiny_project, "img_c_b00", "wrong_box", "restauração", "filho")
    set_box_decision(conn, tiny_project, "img_c_b00", "cleared", None, "pai")
    rows = conn.execute("SELECT * FROM box_decisions ORDER BY row_id").fetchall()
    assert [(r["box_id"], r["image_id"], r["annotator"], r["decision"], r["reason"],
             r["decided_at"]) for r in rows] == [
        ("img_c_b00", "img_c", "filho", "wrong_box", "restauração",
         "2026-10-11T09:00:00.000+00:00"),
        ("img_c_b00", "img_c", "pai", "cleared", None, "2026-10-11T09:00:01.000+00:00"),
    ]


def test_unknown_box_rejected(tiny_project, plain_project, conn):
    with pytest.raises(UnknownBoxError) as error:
        set_box_decision(conn, tiny_project, "img_a_b99", "wrong_box", None, "pai")
    assert error.value.box_id == "img_a_b99"
    assert str(error.value) == "there is no box with the id 'img_a_b99' in the project"
    assert isinstance(error.value, KeyError)            # the id is a key the boxes do not have
    assert decision_rows(conn) == []                    # nothing was written

    # An image id is not a box id, and a project without boxes has no box at all.
    with pytest.raises(UnknownBoxError):
        set_box_decision(conn, tiny_project, "img_a", "wrong_box", None, "pai")
    with closing(open_db(plain_project)) as plain:
        with pytest.raises(UnknownBoxError):
            set_box_decision(plain, plain_project, "img_a_b00", "wrong_box", None, "pai")


@pytest.mark.parametrize("decision", ["maybe", "WRONG_BOX", "", None])
def test_an_unknown_decision_is_refused(tiny_project, conn, decision):
    with pytest.raises(ValueError, match="wrong_box"):
        set_box_decision(conn, tiny_project, "img_a_b00", decision, None, "pai")
    assert decision_rows(conn) == []


# --------------------------------------------------------------------------- the status of boxes


def test_box_status_describes_every_box_of_the_image(tiny_project, conn):
    assert box_status(conn, tiny_project, "img_a") == [
        {"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100,
         "decision": None, "linked_annotations": [], "resolved": False},
        {"box_id": "img_a_b01", "xmin": 150, "ymin": 50, "xmax": 200, "ymax": 100,
         "decision": None, "linked_annotations": [], "resolved": False}]
    assert box_status(conn, tiny_project, "img_c") == [
        {"box_id": "img_c_b00", "xmin": 10, "ymin": 10, "xmax": 40, "ymax": 40,
         "decision": None, "linked_annotations": [], "resolved": False}]


def test_box_status_lists_the_annotations_linked_to_a_box(tiny_project, conn, carie, draw):
    first = draw(conn, tiny_project, carie, 60, 60, 80, 80)       # inside img_a_b00
    second = draw(conn, tiny_project, carie, 70, 70, 90, 90)      # inside img_a_b00 as well
    other = draw(conn, tiny_project, carie, 160, 60, 180, 80)     # inside img_a_b01
    statuses = by_box(box_status(conn, tiny_project, "img_a"))
    assert statuses["img_a_b00"]["linked_annotations"] == [first["annotation_id"],
                                                           second["annotation_id"]]
    assert statuses["img_a_b01"]["linked_annotations"] == [other["annotation_id"]]
    assert statuses["img_a_b00"]["resolved"] and statuses["img_a_b01"]["resolved"]
    assert unresolved_boxes(conn, tiny_project, "img_a") == []

    # Only an annotation that is not deleted counts, and one is enough to resolve the box.
    delete_annotation(conn, first["annotation_id"], 1, "pai")
    statuses = by_box(box_status(conn, tiny_project, "img_a"))
    assert statuses["img_a_b00"]["linked_annotations"] == [second["annotation_id"]]
    assert statuses["img_a_b00"]["resolved"]
    delete_annotation(conn, second["annotation_id"], 1, "pai")
    statuses = by_box(box_status(conn, tiny_project, "img_a"))
    assert statuses["img_a_b00"]["linked_annotations"] == []
    assert not statuses["img_a_b00"]["resolved"]
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00"]


def test_a_box_is_resolved_by_a_flag_or_by_an_annotation_whichever_is_still_there(
        tiny_project, conn, carie, draw):
    annotation = draw(conn, tiny_project, carie, 160, 60, 180, 80)         # img_a_b01
    set_box_decision(conn, tiny_project, "img_a_b01", "wrong_box", None, "pai")
    delete_annotation(conn, annotation["annotation_id"], 1, "pai")
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00"]   # the flag still holds
    set_box_decision(conn, tiny_project, "img_a_b01", "cleared", None, "pai")
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]


def test_an_annotation_on_another_image_does_not_resolve_the_box(tiny_project, conn, carie, draw):
    draw(conn, tiny_project, carie, 10, 10, 40, 40, image_id="img_c")      # img_c_b00 only
    assert unresolved_boxes(conn, tiny_project, "img_a") == ["img_a_b00", "img_a_b01"]
    assert unresolved_boxes(conn, tiny_project, "img_c") == []


def test_images_without_boxes_have_nothing_to_resolve(tiny_project, plain_project, conn):
    assert box_status(conn, tiny_project, "img_b") == []        # in the file, with an empty list
    assert box_status(conn, tiny_project, "img_zz") == []       # not in the file at all
    assert unresolved_boxes(conn, tiny_project, "img_b") == []
    with closing(open_db(plain_project)) as plain:
        assert box_status(plain, plain_project, "img_a") == []
        assert unresolved_boxes(plain, plain_project, "img_a") == []


# --------------------------------------------------------------------------- progress


def test_progress_counts(tiny_project, conn, carie, draw):
    assert progress(conn, tiny_project) == {
        "images_total": 3, "images_done": 0, "boxes_total": 3, "boxes_resolved": 0}

    draw(conn, tiny_project, carie, 60, 60, 80, 80)                  # links img_a_b00
    assert progress(conn, tiny_project)["boxes_resolved"] == 1

    set_box_decision(conn, tiny_project, "img_a_b01", "wrong_box", None, "pai")
    set_status(conn, "img_a", "done", "pai")
    assert progress(conn, tiny_project) == {
        "images_total": 3, "images_done": 1, "boxes_total": 3, "boxes_resolved": 2}

    set_box_decision(conn, tiny_project, "img_a_b01", "cleared", None, "pai")
    assert progress(conn, tiny_project)["boxes_resolved"] == 1       # back to one


def test_progress_counts_a_box_once_however_it_was_resolved(tiny_project, conn, carie, draw):
    draw(conn, tiny_project, carie, 60, 60, 80, 80)                  # an annotation ...
    draw(conn, tiny_project, carie, 65, 65, 85, 85)                  # ... and another ...
    set_box_decision(conn, tiny_project, "img_a_b00", "wrong_box", None, "pai")   # ... and a flag
    assert progress(conn, tiny_project)["boxes_resolved"] == 1


def test_progress_counts_done_images_and_not_the_others(tiny_project, conn):
    sync_images(conn, tiny_project)
    set_status(conn, "img_a", "done", "pai")
    set_status(conn, "img_b", "skipped", "pai")
    set_status(conn, "img_c", "in_progress", "pai")
    assert progress(conn, tiny_project)["images_done"] == 1


def test_progress_looks_only_at_the_registered_images(tiny_project, conn):
    # Before the first sync there are no images, so no boxes either.
    assert progress(conn, tiny_project) == {
        "images_total": 0, "images_done": 0, "boxes_total": 0, "boxes_resolved": 0}

    # A box of an image that has no file (so is never registered) is not part of the work.
    boxes_json = json.loads(tiny_project.boxes_file.read_text(encoding="utf-8"))
    boxes_json["img_zz"] = [{"box_id": "img_zz_b00", "xmin": 1, "ymin": 1, "xmax": 5, "ymax": 5}]
    tiny_project.boxes_file.write_text(json.dumps(boxes_json), encoding="utf-8")
    sync_images(conn, tiny_project)
    set_box_decision(conn, tiny_project, "img_zz_b00", "wrong_box", None, "pai")
    assert progress(conn, tiny_project) == {
        "images_total": 3, "images_done": 0, "boxes_total": 3, "boxes_resolved": 0}


def test_progress_in_a_project_without_boxes(plain_project):
    with closing(open_db(plain_project)) as plain:
        sync_images(plain, plain_project)
        assert progress(plain, plain_project) == {
            "images_total": 3, "images_done": 0, "boxes_total": 0, "boxes_resolved": 0}


# --------------------------------------------------------------------------- a done image stays resolved


def image_row(conn, image_id="img_a"):
    """The status, annotator and done_at of an image, as a tuple."""
    row = conn.execute("SELECT status, annotator, done_at FROM images WHERE image_id = ?",
                       (image_id,)).fetchone()
    return tuple(row)


@pytest.fixture
def done_img_a(tiny_project, conn, carie, draw):
    """img_a done by "pai": an annotation in img_a_b00, img_a_b01 flagged wrong. The annotation."""
    annotation = draw(conn, tiny_project, carie, 60, 60, 80, 80)
    set_box_decision(conn, tiny_project, "img_a_b01", "wrong_box", None, "pai")
    set_status(conn, "img_a", "done", "pai")
    return annotation


def test_a_done_image_with_a_box_open_again_goes_back_to_the_queue(tiny_project, conn, done_img_a):
    delete_annotation(conn, done_img_a["annotation_id"], 1, "filho")    # img_a_b00 is open again

    assert boxes.reopen_if_unresolved(conn, tiny_project, "img_a", "filho") is True

    assert image_row(conn)[:2] == ("in_progress", "filho")
    assert "img_a" in queue(conn)


def test_a_done_image_whose_boxes_are_all_still_resolved_stays_done(tiny_project, conn, carie,
                                                                     draw, done_img_a):
    draw(conn, tiny_project, carie, 70, 70, 90, 90)                     # a second one in img_a_b00
    delete_annotation(conn, done_img_a["annotation_id"], 1, "filho")
    before = image_row(conn)

    assert boxes.reopen_if_unresolved(conn, tiny_project, "img_a", "filho") is False

    assert image_row(conn) == before and before[0] == "done"


@pytest.mark.parametrize("status", ["todo", "in_progress", "skipped"])
def test_only_a_done_image_is_sent_back(tiny_project, conn, carie, status):
    set_status(conn, "img_a", status, "pai")                            # both boxes are open
    before = image_row(conn)

    assert boxes.reopen_if_unresolved(conn, tiny_project, "img_a", "filho") is False

    assert image_row(conn) == before


def test_an_image_that_is_not_registered_has_nothing_to_send_back(tiny_project, conn):
    # A decision may be made on a box of an image that has no file (see the progress tests).
    assert boxes.reopen_if_unresolved(conn, tiny_project, "img_zz", "pai") is False


def test_sending_back_takes_part_in_the_transaction_of_the_change(tiny_project, conn, done_img_a):
    # The routes run the change and this in one transaction: never a done image with an open box.
    conn.execute("BEGIN IMMEDIATE")
    set_box_decision(conn, tiny_project, "img_a_b01", "cleared", None, "filho")
    assert boxes.reopen_if_unresolved(conn, tiny_project, "img_a", "filho") is True
    assert conn.in_transaction
    conn.rollback()                             # the change goes, and the sending back with it

    assert image_row(conn)[0] == "done"
    assert box_status(conn, tiny_project, "img_a")[1]["decision"] == "wrong_box"


# --------------------------------------------------------------------------- transactions


def test_a_decision_is_committed(tiny_project, conn):
    # A request opens its own connection, so what one connection wrote has to be committed.
    set_box_decision(conn, tiny_project, "img_a_b00", "wrong_box", None, "pai")
    with closing(open_db(tiny_project)) as second:
        assert decision_rows(second) == [("img_a_b00", "wrong_box", None)]


def test_a_decision_takes_part_in_a_transaction_the_caller_has_open(tiny_project, conn):
    conn.execute("BEGIN IMMEDIATE")
    set_box_decision(conn, tiny_project, "img_a_b00", "wrong_box", None, "pai")
    assert conn.in_transaction                  # nothing was committed behind the caller's back
    conn.rollback()                             # what happens to the caller's work is up to it
    assert decision_rows(conn) == []


def test_a_refused_decision_leaves_no_lock_behind(tiny_project, conn):
    with pytest.raises(UnknownBoxError):
        set_box_decision(conn, tiny_project, "img_a_b99", "wrong_box", None, "pai")
    with pytest.raises(ValueError):
        set_box_decision(conn, tiny_project, "img_a_b00", "maybe", None, "pai")
    assert not conn.in_transaction
    with closing(open_db(tiny_project)) as second:
        second.execute("PRAGMA busy_timeout = 0")   # fail now instead of waiting for the lock
        set_box_decision(second, tiny_project, "img_a_b00", "wrong_box", None, "filho")
    assert decision_rows(conn) == [("img_a_b00", "wrong_box", None)]

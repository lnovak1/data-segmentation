"""Tests for annotator.infrastructure.coco: the COCO file, from the rows of the database to the bytes on the disk.

The export has three parts and each is tested where it lives:

* **``rle_of`` and ``build_coco``** are pure: a mask in, a dictionary out. They are tested without a database, on
  snapshots made by hand, so that the format of spec 8.1 is checked key by key and sort order by sort order.
* **``FileExportStore``** writes the file: its name, UTF-8, the atomic write, and that nothing is ever overwritten
  or left behind. It is tested on a folder in ``tmp_path``.
* **``SqlExportReader``** takes the snapshot in one ``REPEATABLE READ, READ ONLY`` transaction. It is tested against
  PostgreSQL, and its data comes the way the program's does, through the use cases: the ``services`` and ``tiny``
  fixtures (``conftest.py``) make the project, and the tests draw, finish and export through ``services``.

What an export is for is the last test of the first group: ``pycocotools`` loads the file, and every mask it
decodes is the pixel-exact mask that was drawn (a hole stays a hole).

The tests of the use case itself, over fakes, are ``test_application_export.py``, those of the routes
``test_web_admin_export.py`` and that of the command ``test_cli.py``.
"""

import dataclasses
import errno
import itertools
import json
import os
import re
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pycocotools.mask as coco_mask
import pytest
from pycocotools.coco import COCO
from sqlalchemy import create_engine, event, text

from annotator.application.errors import ExportFailed, UnknownExport
from annotator.application.export import Exports
from annotator.application.ports import (
    ExportAnnotation,
    ExportBox,
    ExportImage,
    ExportReader,
    ExportSnapshot,
    ExportStore,
)
from annotator.application.views import format_time
from annotator.domain.boxes import BoxDecision, ReferenceBox
from annotator.domain.errors import UnknownProject
from annotator.domain.geometry import BBox
from annotator.domain.labels import Label
from annotator.domain.projects import Project
from annotator.infrastructure.coco import (
    EXPORT_NAME,
    FileExportStore,
    SqlExportReader,
    build_coco,
    in_one_moment,
    rle_of,
)
from annotator.infrastructure.png_codec import encode_mask_png

from application_support import png_of
from domain_support import NOW
from fakes import FixedClock
from port_support import assert_has_every_method

# pycocotools 2.0.11 decodes through numpy's ``__array__`` without the ``copy`` argument that numpy 2 asks for, and
# says so at every ``decode`` the tests make. The warning is about the library, not about this code: the program only
# ever ``encode``s.
pytestmark = pytest.mark.filterwarnings("ignore:__array__ implementation doesn't accept a copy keyword")

# 15:30:00.123456 UTC on 12 October 2026, the moment the examples of the spec use.
SPEC_NOW = datetime(2026, 10, 12, 15, 30, 0, 123456, tzinfo=timezone.utc)
SPEC_NAME = "CariesXrays-coco-20261012-153000Z.json"


# --------------------------------------------------------------------------- the two adapters have their ports


def test_the_adapters_have_every_method_of_their_ports():
    assert_has_every_method(ExportReader, SqlExportReader)
    assert_has_every_method(ExportStore, FileExportStore)


# --------------------------------------------------------------------------- rle_of


def a_ring() -> np.ndarray:
    """A square of 10 x 10 pixels with a hole of 4 x 4 in it, inside a blank image of 16 x 16."""
    ring = np.zeros((16, 16), dtype=bool)
    ring[3:13, 3:13] = True
    ring[6:10, 6:10] = False
    return ring


# The masks that rle_of is tried on, by name: each is made from a random generator (so that the same masks are made
# every time).
MASKS = {
    "noise": lambda rng: rng.random((37, 53)) > 0.5,
    "mostly empty": lambda rng: rng.random((40, 60)) > 0.97,
    "mostly full": lambda rng: rng.random((40, 60)) > 0.03,
    "nothing": lambda rng: np.zeros((20, 30), dtype=bool),
    "everything": lambda rng: np.ones((20, 30), dtype=bool),
    "one pixel": lambda rng: np.pad(np.ones((1, 1), dtype=bool), ((7, 12), (3, 20))),
    "one row": lambda rng: np.ones((1, 25), dtype=bool),
    "one column": lambda rng: np.ones((25, 1), dtype=bool),
    "a ring": lambda rng: a_ring(),
}


@pytest.mark.parametrize("name", MASKS)
def test_rle_of_decodes_back_to_exactly_the_mask(name):
    mask = MASKS[name](np.random.default_rng(7))

    rle = rle_of(mask)

    assert np.array_equal(coco_mask.decode(rle).astype(bool), mask)
    assert rle["size"] == [mask.shape[0], mask.shape[1]]            # COCO writes [height, width]


def test_rle_of_gives_plain_json_values_counts_as_text_and_size_as_python_numbers():
    rle = rle_of(np.ones((4, 6), dtype=bool))

    assert set(rle) == {"size", "counts"}
    assert isinstance(rle["counts"], str)                         # pycocotools makes bytes; JSON has no bytes
    assert all(type(number) is int for number in rle["size"])
    assert json.loads(json.dumps(rle)) == rle


def test_rle_of_takes_a_mask_that_is_not_laid_out_in_columns_or_not_contiguous():
    # pycocotools insists on a Fortran-ordered array of bytes; a slice, a transposed array or a boolean array
    # is none of these, and the caller should not have to know.
    big = np.random.default_rng(3).random((50, 70)) > 0.5
    slice_of_it = big[5:40, 10:60]                                  # not contiguous
    transposed = np.ascontiguousarray(big.T).T                      # laid out in columns already
    for mask in (slice_of_it, transposed, big.astype(np.uint8), np.asfortranarray(big)):
        assert np.array_equal(coco_mask.decode(rle_of(mask)).astype(bool), mask.astype(bool))


def test_rle_of_is_compressed_so_a_lesion_on_a_large_image_is_a_short_text():
    # Only the columns that the drawing touches have runs of their own; the rest of the image is one run of empty
    # pixels. The image has 1.9 million pixels and the text about ninety characters.
    mask = np.zeros((976, 1976), dtype=bool)
    mask[300:340, 400:440] = True

    rle = rle_of(mask)

    assert len(rle["counts"]) < 150
    assert coco_mask.area(rle) == 40 * 40


# --------------------------------------------------------------------------- build_coco, on a snapshot made by hand


def block(width: int, height: int) -> bytes:
    """The PNG of a drawing that fills a ``width`` x ``height`` rectangle."""
    return encode_mask_png(np.ones((height, width), dtype=bool))


def hand_made_snapshot(*, include_unfinished: bool = False) -> ExportSnapshot:
    """A small snapshot, deliberately in the wrong order: labels 2 then 1, images 17 then 5, annotations 42 then 7.

    Image 17 (6 x 4) is ``000001.png`` with two boxes: the first is linked to annotation 42, the second was flagged
    as a wrong box ("artefact"). Image 5 (8 x 5) is ``000000.png``, still ``in_progress``, with one box that was
    flagged and then cleared, and annotation 7, which is not linked to any box.
    """
    project = Project.new("CariesXrays", "cariesxrays/images", "cariesxrays/boxes.json", "cariesxrays/splits.json",
                          ("test_expert_priority", "test"), {"test": ["000001"]}, NOW)
    labels = (Label(2, "Restauração", "restauracao", "#3cb44b", "pai", NOW),
              Label(1, "Cárie", "carie", "#e6194b", "pai", NOW))
    decided = datetime(2026, 10, 12, 14, 0, 0, tzinfo=timezone.utc)
    finished = ExportImage(
        image_id=17, key="000001", file_name="000001.png", width=6, height=4, status="done",
        queue_group="test_expert_priority", annotator="pai", done_at=decided, active_seconds=312.5,
        boxes=(ExportBox(ReferenceBox("000001_b00", BBox(1, 1, 3, 3)), None, (42,)),
               ExportBox(ReferenceBox("000001_b01", BBox(4, 0, 6, 2)),
                         BoxDecision("000001_b01", "wrong_box", "artefact", "pai", decided), ())))
    unfinished = ExportImage(
        image_id=5, key="000000", file_name="000000.png", width=8, height=5, status="in_progress",
        queue_group="train", annotator=None, done_at=None, active_seconds=0.0,
        boxes=(ExportBox(ReferenceBox("000000_b00", BBox(0, 0, 4, 4)),
                         BoxDecision("000000_b00", "cleared", None, "pai", decided), ()),))
    linked = ExportAnnotation(
        annotation_id=42, image_id=17, label_id=1, png=block(2, 2), bbox=BBox(1, 1, 3, 3), unsure=False,
        source="box", linked_boxes=("000001_b00",), annotator="pai", version=3, active_seconds=41.2,
        created_at=decided, updated_at=decided + timedelta(minutes=5))
    added = ExportAnnotation(
        annotation_id=7, image_id=5, label_id=2, png=block(3, 1), bbox=BBox(2, 3, 5, 4), unsure=True,
        source="expert_added", linked_boxes=(), annotator="ana", version=1, active_seconds=0.0,
        created_at=decided, updated_at=decided)
    return ExportSnapshot(project=project, include_unfinished=include_unfinished, labels=labels,
                          images=(finished, unfinished) if include_unfinished else (finished,),
                          annotations=(linked, added) if include_unfinished else (linked,))


def test_build_coco_makes_the_file_of_the_spec_key_by_key():
    document = build_coco(hand_made_snapshot(), SPEC_NOW)

    rle = coco_mask.encode(np.asfortranarray(np.pad(np.ones((2, 2), dtype=np.uint8), ((1, 1), (1, 3)))))
    assert list(document) == ["info", "licenses", "categories", "images", "annotations"]
    assert document == {
        "info": {"description": "CariesXrays expert annotations", "version": "1",
                 "date_created": "2026-10-12T15:30:00.123+00:00", "project": "CariesXrays",
                 "images_dir": "cariesxrays/images", "scope": "finished"},
        "licenses": [],
        "categories": [{"id": 1, "name": "Cárie", "supercategory": "", "color": "#e6194b"},
                       {"id": 2, "name": "Restauração", "supercategory": "", "color": "#3cb44b"}],
        "images": [{
            "id": 17, "file_name": "000001.png", "width": 6, "height": 4, "image_key": "000001",
            "status": "done", "queue_group": "test_expert_priority", "annotator": "pai",
            "done_at": "2026-10-12T14:00:00.000+00:00", "active_seconds": 312.5,
            "reference_boxes": [
                {"box_id": "000001_b00", "bbox": [1, 1, 2, 2], "linked_annotations": [42],
                 "wrong_box": False, "reason": None},
                {"box_id": "000001_b01", "bbox": [4, 0, 2, 2], "linked_annotations": [],
                 "wrong_box": True, "reason": "artefact"}]}],
        "annotations": [{
            "id": 42, "image_id": 17, "category_id": 1,
            "segmentation": {"size": [4, 6], "counts": rle["counts"].decode("ascii")},
            "area": 4, "bbox": [1, 1, 2, 2], "iscrowd": 0,
            "attributes": {"unsure": False, "source": "box", "linked_boxes": ["000001_b00"],
                           "annotator": "pai", "version": 3, "active_seconds": 41.2,
                           "created_at": "2026-10-12T14:00:00.000+00:00",
                           "updated_at": "2026-10-12T14:05:00.000+00:00"}}],
    }
    # Every key of the image and of the annotation is in the order of the spec, which is the order a person reads.
    assert list(document["images"][0]) == ["id", "file_name", "width", "height", "image_key", "status", "queue_group",
                                           "annotator", "done_at", "active_seconds", "reference_boxes"]
    assert list(document["annotations"][0]) == ["id", "image_id", "category_id", "segmentation", "area", "bbox",
                                                "iscrowd", "attributes"]
    assert list(document["annotations"][0]["attributes"]) == [
        "unsure", "source", "linked_boxes", "annotator", "version", "active_seconds", "created_at", "updated_at"]


def test_build_coco_sorts_categories_images_and_annotations_by_id_whatever_order_it_is_given():
    document = build_coco(hand_made_snapshot(include_unfinished=True), SPEC_NOW)

    assert [category["id"] for category in document["categories"]] == [1, 2]
    assert [image["id"] for image in document["images"]] == [5, 17]
    assert [annotation["id"] for annotation in document["annotations"]] == [7, 42]


def test_build_coco_says_the_scope_and_gives_unfinished_images_their_status():
    finished = build_coco(hand_made_snapshot(), SPEC_NOW)
    everything = build_coco(hand_made_snapshot(include_unfinished=True), SPEC_NOW)

    assert finished["info"]["scope"] == "finished" and everything["info"]["scope"] == "all"
    five = everything["images"][0]
    assert (five["status"], five["annotator"], five["done_at"], five["active_seconds"]) == (
        "in_progress", None, None, 0.0)


def test_build_coco_says_wrong_box_and_reason_from_the_latest_verdict_only():
    everything = build_coco(hand_made_snapshot(include_unfinished=True), SPEC_NOW)

    flagged, = [box for box in everything["images"][1]["reference_boxes"] if box["box_id"] == "000001_b01"]
    cleared, = everything["images"][0]["reference_boxes"]
    assert (flagged["wrong_box"], flagged["reason"]) == (True, "artefact")
    assert (cleared["wrong_box"], cleared["reason"]) == (False, None)         # flagged once, then cleared


def test_build_coco_keeps_a_hole_a_hole_and_puts_the_mask_where_it_belongs():
    pixels = np.ones((5, 5), dtype=bool)
    pixels[2, 2] = False                                                       # a ring of 24 pixels
    snapshot = hand_made_snapshot()
    ring = ExportAnnotation(
        annotation_id=1, image_id=17, label_id=1, png=encode_mask_png(pixels), bbox=BBox(0, 0, 5, 5), unsure=False,
        source=None, linked_boxes=(), annotator=None, version=1, active_seconds=0.0, created_at=NOW, updated_at=NOW)
    image = ExportImage(image_id=17, key="000001", file_name="000001.png", width=9, height=7, status="done",
                        queue_group="train", annotator=None, done_at=None, active_seconds=0.0, boxes=())
    document = build_coco(ExportSnapshot(snapshot.project, False, snapshot.labels, (image,), (ring,)), SPEC_NOW)

    annotation, = document["annotations"]
    expected = np.zeros((7, 9), dtype=bool)
    expected[0:5, 0:5] = pixels
    assert annotation["segmentation"]["size"] == [7, 9]
    assert np.array_equal(coco_mask.decode(annotation["segmentation"]).astype(bool), expected)
    assert annotation["area"] == 24 and annotation["bbox"] == [0, 0, 5, 5]
    assert (annotation["attributes"]["source"], annotation["attributes"]["annotator"]) == (None, None)


def test_build_coco_makes_plain_json_and_changes_nothing_it_was_given():
    snapshot = hand_made_snapshot(include_unfinished=True)
    before = (snapshot.images, snapshot.annotations, snapshot.labels)

    first = build_coco(snapshot, SPEC_NOW)
    second = build_coco(snapshot, SPEC_NOW)

    assert first == second
    assert json.loads(json.dumps(first)) == first
    assert (snapshot.images, snapshot.annotations, snapshot.labels) == before


def test_build_coco_of_a_project_with_nothing_in_it_is_an_empty_but_complete_file():
    snapshot = hand_made_snapshot()
    document = build_coco(ExportSnapshot(snapshot.project, False, (), (), ()), SPEC_NOW)

    assert (document["categories"], document["images"], document["annotations"]) == ([], [], [])
    assert document["info"]["scope"] == "finished"


# --------------------------------------------------------------------------- FileExportStore: the name, the bytes


def folder_of(tmp_path, project="CariesXrays"):
    return tmp_path / "exports" / project


def test_write_makes_the_folder_of_the_project_and_names_the_file_after_the_utc_second(tmp_path):
    store = FileExportStore(tmp_path / "exports")               # neither exports/ nor exports/CariesXrays/ is there

    written = store.write("CariesXrays", {"images": []}, SPEC_NOW)

    assert written == {"file": SPEC_NAME, "created_at": "2026-10-12T15:30:00.000+00:00",
                       "bytes": (folder_of(tmp_path) / SPEC_NAME).stat().st_size}
    assert [path.name for path in folder_of(tmp_path).iterdir()] == [SPEC_NAME]


def test_the_name_is_in_utc_whatever_the_zone_of_the_moment_it_is_given(tmp_path):
    store = FileExportStore(tmp_path / "exports")
    in_sao_paulo = SPEC_NOW.astimezone(timezone(timedelta(hours=-3)))             # 12:30 there, the same instant

    written = store.write("CariesXrays", {}, in_sao_paulo)

    assert written["file"] == SPEC_NAME


def test_the_file_is_the_document_as_json_with_a_final_line_break(tmp_path):
    store = FileExportStore(tmp_path / "exports")
    document = {"info": {"scope": "finished"}, "images": [{"id": 1, "reference_boxes": []}], "numbers": [1.5, 2]}

    written = store.write("CariesXrays", document, SPEC_NOW)

    content = (folder_of(tmp_path) / written["file"]).read_bytes()
    assert content.endswith(b"\n") and written["bytes"] == len(content)
    assert json.loads(content) == document


def test_the_file_is_utf8_and_keeps_the_accents_as_they_are(tmp_path):
    store = FileExportStore(tmp_path / "exports")

    written = store.write("CariesXrays", {"categories": [{"name": "Cárie", "other": "Restauração ∅"}]}, SPEC_NOW)

    raw = (folder_of(tmp_path) / written["file"]).read_bytes()
    assert "Cárie".encode("utf-8") in raw and "Restauração ∅".encode("utf-8") in raw
    assert b"\\u" not in raw                                       # not escaped as \u00e1


def test_the_file_can_be_read_by_the_group_and_by_others_as_by_the_owner(tmp_path):
    # The server runs as one user and the person who reads the file as another (the host's): a private temporary
    # file (mode 600, as tempfile makes) must not give its mode to the export. What the umask of this process takes
    # away is seen on a file made with every right: the export is 644 less the same.
    store = FileExportStore(tmp_path / "exports")
    probe = tmp_path / "probe"
    os.close(os.open(probe, os.O_CREAT | os.O_WRONLY, 0o666))

    written = store.write("CariesXrays", {}, SPEC_NOW)

    mode = stat.S_IMODE((folder_of(tmp_path) / written["file"]).stat().st_mode)
    assert mode == stat.S_IMODE(probe.stat().st_mode) & 0o644


def test_a_name_that_is_taken_gets_2_3_and_so_on(tmp_path):
    store = FileExportStore(tmp_path / "exports")

    names = [store.write("CariesXrays", {"n": n}, SPEC_NOW)["file"] for n in range(4)]

    assert names == [SPEC_NAME, "CariesXrays-coco-20261012-153000Z-2.json", "CariesXrays-coco-20261012-153000Z-3.json",
                     "CariesXrays-coco-20261012-153000Z-4.json"]


def test_an_export_never_overwrites_and_leaves_no_temporary_file(tmp_path):
    store = FileExportStore(tmp_path / "exports")
    folder = folder_of(tmp_path)
    folder.mkdir(parents=True)
    (folder / SPEC_NAME).write_text("the export of an earlier run", encoding="utf-8")
    (folder / "CariesXrays-coco-20261012-153000Z-3.json").write_text("another one", encoding="utf-8")

    written = store.write("CariesXrays", {"new": True}, SPEC_NOW)

    # -2 is free, and is taken; neither of the files that were there has changed
    assert written["file"] == "CariesXrays-coco-20261012-153000Z-2.json"
    assert (folder / SPEC_NAME).read_text(encoding="utf-8") == "the export of an earlier run"
    assert (folder / "CariesXrays-coco-20261012-153000Z-3.json").read_text(encoding="utf-8") == "another one"
    assert json.loads((folder / written["file"]).read_text(encoding="utf-8")) == {"new": True}
    assert sorted(path.name for path in folder.iterdir()) == sorted([
        SPEC_NAME, "CariesXrays-coco-20261012-153000Z-2.json", "CariesXrays-coco-20261012-153000Z-3.json"])


def test_exports_made_at_the_same_moment_by_several_threads_get_a_file_each(tmp_path):
    # The route runs in a thread of a pool and the command in another process: two exports can pick a name in the
    # same second. The name is taken by creating the file (it fails if it exists), not by looking whether it does.
    store = FileExportStore(tmp_path / "exports")
    start = threading.Barrier(8)

    def export(number):
        start.wait()
        return store.write("CariesXrays", {"number": number}, SPEC_NOW)["file"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        names = list(pool.map(export, range(8)))

    assert len(set(names)) == 8
    folder = folder_of(tmp_path)
    assert sorted(path.name for path in folder.iterdir()) == sorted(names)
    contents = sorted(json.loads((folder / name).read_text(encoding="utf-8"))["number"] for name in names)
    assert contents == list(range(8))                    # each file is whole and is somebody's own


def test_projects_have_folders_of_their_own(tmp_path):
    store = FileExportStore(tmp_path / "exports")

    store.write("CariesXrays", {}, SPEC_NOW)
    store.write("dev", {}, SPEC_NOW)

    assert sorted(path.name for path in (tmp_path / "exports").iterdir()) == ["CariesXrays", "dev"]
    assert [item["file"] for item in store.list("dev")] == ["dev-coco-20261012-153000Z.json"]


@pytest.mark.parametrize("name", ["..", ".", "a/b", "a\\b", "", "x" * 65, "bad name", "ação", "a\x00b"])
def test_a_name_that_no_project_can_have_never_reaches_the_disk(tmp_path, name):
    store = FileExportStore(tmp_path / "exports")

    for call in (lambda: store.write(name, {}, SPEC_NOW), lambda: store.list(name),
                 lambda: store.path(name, SPEC_NAME)):
        with pytest.raises(UnknownProject):
            call()

    assert not (tmp_path / "exports").exists() and not (tmp_path / "x").exists()    # nothing was made


# --------------------------------------------------------------------------- FileExportStore: when the disk says no


def test_a_folder_that_cannot_be_written_is_export_failed_with_the_systems_words_and_leaves_nothing(
        tmp_path, unwritable):
    exports = tmp_path / "exports"
    exports.mkdir()
    unwritable(exports)
    store = FileExportStore(exports)

    with pytest.raises(ExportFailed) as caught:
        store.write("CariesXrays", {"a": 1}, SPEC_NOW)

    assert "Permission denied" in str(caught.value)
    assert str(tmp_path) not in str(caught.value)                    # never the path of this computer
    assert list(exports.iterdir()) == []                             # not even the folder of the project


def test_a_project_folder_that_cannot_be_written_leaves_no_file_in_it(tmp_path, unwritable):
    store = FileExportStore(tmp_path / "exports")
    store.write("CariesXrays", {"earlier": True}, SPEC_NOW)
    folder = folder_of(tmp_path)
    unwritable(folder)

    with pytest.raises(ExportFailed, match="Permission denied"):
        store.write("CariesXrays", {"a": 1}, SPEC_NOW + timedelta(seconds=5))

    assert [path.name for path in folder.iterdir()] == [SPEC_NAME]


def refuse_hard_links(patched) -> None:
    """Make ``os.link`` fail as it does on a file system without hard links (``patched`` is a ``monkeypatch``)."""
    def refused(*arguments, **keywords):
        raise OSError(errno.EPERM, os.strerror(errno.EPERM))

    patched.setattr(os, "link", refused)


@pytest.mark.parametrize("when", [
    "the name is made by a link",
    "the file is put over the name that was claimed",
    "the name is claimed",
])
def test_a_failure_half_way_removes_what_it_made_and_says_what_the_system_said(tmp_path, monkeypatch, when):
    # Three places where the disk can say no after the document was written under its temporary name. The last two are
    # the way for a file system without hard links (the name is claimed empty, then the file is renamed over it); the
    # last one fails only the claim: the temporary file is made as usual, and was written when the claim fails.
    store = FileExportStore(tmp_path / "exports")
    store.write("CariesXrays", {"earlier": True}, SPEC_NOW)
    folder = folder_of(tmp_path)
    written_when_claimed = []
    real_open = os.open

    def full_disk(*arguments, **keywords):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(folder / "somewhere"))

    def claim_fails(path, flags, *arguments, **keywords):
        if str(path).endswith(".tmp"):
            return real_open(path, flags, *arguments, **keywords)          # the temporary file is made as always
        written_when_claimed.extend(item.stat().st_size for item in folder.glob(".*.tmp"))
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))

    with monkeypatch.context() as patched:
        if when == "the name is made by a link":
            patched.setattr(os, "link", full_disk)
        else:
            refuse_hard_links(patched)
            if when == "the file is put over the name that was claimed":
                patched.setattr(os, "replace", full_disk)
            else:
                patched.setattr(os, "open", claim_fails)
        with pytest.raises(ExportFailed) as caught:
            store.write("CariesXrays", {"a": 1}, SPEC_NOW + timedelta(seconds=5))

    assert "No space left on device" in str(caught.value) and str(tmp_path) not in str(caught.value)
    assert [path.name for path in folder.iterdir()] == [SPEC_NAME]    # neither a temporary file nor a held name
    assert json.loads((folder / SPEC_NAME).read_text(encoding="utf-8")) == {"earlier": True}
    if when == "the name is claimed":
        assert len(written_when_claimed) == 1 and written_when_claimed[0] > 0         # written, and then the claim failed


def test_the_export_is_given_its_name_when_it_is_complete(tmp_path, monkeypatch):
    # Complete at birth (the README says it): when the name appears, the file behind it holds the whole document, and
    # the name was free a moment before. A reader that lists the folder cannot meet a name with half a file behind it.
    store = FileExportStore(tmp_path / "exports")
    document = {"images": [{"id": number} for number in range(300)]}
    complete = (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    seen = []
    real_link = os.link

    def watched_link(source, destination, *arguments, **keywords):
        seen.append((Path(source).read_bytes() == complete, not os.path.lexists(destination)))
        return real_link(source, destination, *arguments, **keywords)

    monkeypatch.setattr(os, "link", watched_link)

    store.write("CariesXrays", document, SPEC_NOW)

    assert seen == [(True, True)]


def test_exports_are_written_where_hard_links_are_refused_too(tmp_path, monkeypatch):
    refuse_hard_links(monkeypatch)
    store = FileExportStore(tmp_path / "exports")

    first = store.write("CariesXrays", {"n": 1}, SPEC_NOW)
    second = store.write("CariesXrays", {"n": 2}, SPEC_NOW)

    assert first["file"] == SPEC_NAME and second["file"] == "CariesXrays-coco-20261012-153000Z-2.json"
    assert [json.loads((folder_of(tmp_path) / item["file"]).read_text(encoding="utf-8"))
            for item in (first, second)] == [{"n": 1}, {"n": 2}]
    assert sorted(path.name for path in folder_of(tmp_path).iterdir()) == sorted([first["file"], second["file"]])


def test_a_document_that_is_not_json_is_refused_before_anything_is_made(tmp_path):
    store = FileExportStore(tmp_path / "exports")

    with pytest.raises(ValueError):
        store.write("CariesXrays", {"not a number": float("nan")}, SPEC_NOW)           # JSON has no NaN

    assert not (tmp_path / "exports").exists()


# --------------------------------------------------------------------------- FileExportStore: the listing and the path


def test_the_listing_is_newest_first_with_the_times_and_sizes_of_the_files(tmp_path):
    store = FileExportStore(tmp_path / "exports")
    store.write("CariesXrays", {"n": 1}, SPEC_NOW)
    store.write("CariesXrays", {"n": 2}, SPEC_NOW)                              # same second: -2
    store.write("CariesXrays", {"n": 10}, SPEC_NOW + timedelta(hours=2))
    for _ in range(9):
        store.write("CariesXrays", {"n": 99}, SPEC_NOW)                         # ... up to -11: 10 and 11 > 9

    listing = store.list("CariesXrays")

    assert [item["file"] for item in listing] == [
        "CariesXrays-coco-20261012-173000Z.json",
        *(f"CariesXrays-coco-20261012-153000Z-{number}.json" for number in range(11, 1, -1)),
        SPEC_NAME]
    assert listing[0] == {"file": "CariesXrays-coco-20261012-173000Z.json",
                          "created_at": "2026-10-12T17:30:00.000+00:00",
                          "bytes": (folder_of(tmp_path) / "CariesXrays-coco-20261012-173000Z.json").stat().st_size}
    assert listing[-1]["created_at"] == "2026-10-12T15:30:00.000+00:00"
    assert set(listing[0]) == {"file", "created_at", "bytes"}


def test_write_and_list_say_the_same_time_for_a_file(tmp_path):
    store = FileExportStore(tmp_path / "exports")

    written = store.write("CariesXrays", {}, SPEC_NOW)

    assert store.list("CariesXrays") == [written]


def test_the_listing_of_a_project_without_exports_is_empty(tmp_path):
    assert FileExportStore(tmp_path / "exports").list("CariesXrays") == []
    (tmp_path / "exports" / "CariesXrays").mkdir(parents=True)
    assert FileExportStore(tmp_path / "exports").list("CariesXrays") == []


def test_the_listing_has_only_the_exports_of_the_folder(tmp_path):
    store = FileExportStore(tmp_path / "exports")
    store.write("CariesXrays", {}, SPEC_NOW)
    folder = folder_of(tmp_path)
    (folder / "notes.txt").write_text("not an export", encoding="utf-8")
    (folder / ".CariesXrays-coco-20261012-153000Z.json.abc.tmp").write_text("{", encoding="utf-8")
    (folder / "CariesXrays-coco-20261012-153000Z.json.bak").write_text("{}", encoding="utf-8")
    (folder / "CariesXrays-coco-2026-10-12.json").write_text("{}", encoding="utf-8")
    (folder / "CariesXrays-coco-20261012-999999Z.json").write_text("{}", encoding="utf-8")       # no such time
    (folder / "CariesXrays-coco-20261012-160000Z.json").mkdir()                                  # a folder
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("{}", encoding="utf-8")
    (folder / "CariesXrays-coco-20261012-170000Z.json").symlink_to(elsewhere)                    # a link out

    assert [item["file"] for item in store.list("CariesXrays")] == [SPEC_NAME]


def test_the_path_of_an_export_is_its_file_in_the_folder_of_the_project(tmp_path):
    store = FileExportStore(tmp_path / "exports")
    written = store.write("CariesXrays", {"a": 1}, SPEC_NOW)

    path = store.path("CariesXrays", written["file"])

    assert path == folder_of(tmp_path) / SPEC_NAME
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}


@pytest.mark.parametrize("file", [
    "../x", "../CariesXrays/" + SPEC_NAME, "/etc/passwd", "x.json", "", SPEC_NAME + "\n", " " + SPEC_NAME,
    SPEC_NAME.upper(), SPEC_NAME.replace("coco", "xml"), SPEC_NAME + ".bak", ".tmp", "a\x00" + SPEC_NAME,
    "CariesXrays-coco-٢٠٢٦١٠١٢-١٥٣٠٠٠Z.json",                       # Arabic-Indic digits are digits to \\d, not here
    "x" * 65 + "-coco-20261012-153000Z.json",
    "CariesXrays-coco-20261012-153000Z-.json", "CariesXrays-coco-20261012-153000Z--2.json",
    "CariesXrays-coco-20261012-153000Z.json/..",
    "CariesXrays-coco-20261012-153000Z-3.json",                      # looks right, but there is no such file
    "other-coco-20261012-153000Z.json",                              # looks right, but it is not in this folder
])
def test_a_name_that_is_not_an_export_of_the_folder_is_unknown_export(tmp_path, file):
    store = FileExportStore(tmp_path / "exports")
    store.write("CariesXrays", {}, SPEC_NOW)

    with pytest.raises(UnknownExport) as caught:
        store.path("CariesXrays", file)

    assert (caught.value.project, caught.value.file) == ("CariesXrays", file)


def test_the_pattern_of_an_export_name_is_the_one_of_the_spec():
    for good in (SPEC_NAME, "a-coco-20261012-153000Z-2.json", "x_y-1-coco-20261012-153000Z-123.json",
                 "x" * 64 + "-coco-20261012-153000Z.json"):
        assert EXPORT_NAME.fullmatch(good), good
    for bad in ("coco-20261012-153000Z.json", "a-coco-20261012-153000.json", "a-coco-2026101-153000Z.json",
                "a-coco-20261012-153000Z.JSON", "a b-coco-20261012-153000Z.json", SPEC_NAME + "\n"):
        assert not EXPORT_NAME.fullmatch(bad), bad


# --------------------------------------------------------------------------- the reader and the use case, on PostgreSQL

# The pictures drawn in the scenes below. Offsets are (x, y) on the 300 x 200 images of the tiny project, which are
# shown as they are (scale 1), so they are the pixels of the images as well.
HOLLOW = np.ones((30, 30), dtype=bool)
HOLLOW[10:20, 10:20] = False                              # a square of 900 pixels with a hole of 100: 800 pixels
SOLID = np.ones((20, 40), dtype=bool)                     # 20 rows by 40 columns: 800 pixels

_uuids = itertools.count(1)


def placed(crop, offset, size=(300, 200)):
    """``crop`` on a blank image of ``size`` (width, height), its corner at ``offset`` (x, y): the mask expected."""
    width, height = size
    full = np.zeros((height, width), dtype=bool)
    x, y = offset
    full[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return full


def draw(services, key, crop, offset, *, project="tiny", label_id=1, unsure=False, annotator="pai",
         active_seconds=12.0, stroke_count=3):
    """Save ``crop`` as a drawing on the image ``key``, as the iPad does. Returns the view of the annotation."""
    return services.annotating.create(
        project, key, annotator, client_uuid=f"drawing-{next(_uuids)}", mask_png=png_of(crop), offset_xy=offset,
        label_id=label_id, unsure=unsure, active_seconds=active_seconds, stroke_count=stroke_count)


class Scene:
    """What ``scene`` made, for a test to look at: the views of the annotations by name, and the masks drawn."""

    def __init__(self, **annotations):
        self.__dict__.update(annotations)

    def ids(self, *names):
        return [getattr(self, name)["annotation_id"] for name in names]


@pytest.fixture
def scene(services, tiny):
    """The tiny project at the end of a morning's work. One label, "Cárie", and:

    * ``img_a`` is **done**: ``hollow`` (a square with a hole) is in its first box and ``solid`` in its second;
    * ``img_b`` is **in progress**: ``half`` is drawn, and the image is not finished;
    * ``img_c`` is **to do**, untouched.
    """
    services.labels.create(tiny, "Cárie", "pai")
    services.work.open(tiny, "img_a", "pai")
    hollow = draw(services, "img_a", HOLLOW, (60, 55))
    solid = draw(services, "img_a", SOLID, (155, 60))
    services.work.finish(tiny, "img_a", "pai")
    services.work.open(tiny, "img_b", "pai")
    half = draw(services, "img_b", SOLID, (10, 100), unsure=True)
    return Scene(hollow=hollow, solid=solid, half=half)


def export_document(services, project="tiny", **options):
    """Export through the use case and read the file back: ``(the answer, the document)``."""
    answer = services.exports.export(project, **options)
    path = services.exports.path(project, answer["file"])
    return answer, json.loads(path.read_text(encoding="utf-8"))


def test_pycocotools_loads_the_file_and_every_mask_is_exact(services, tiny, scene):
    answer = services.exports.export(tiny)
    path = services.exports.path(tiny, answer["file"])
    expected = {scene.hollow["annotation_id"]: placed(HOLLOW, (60, 55)),
                scene.solid["annotation_id"]: placed(SOLID, (155, 60))}

    loaded = COCO(str(path))                                    # the library the training study reads it with

    assert {ann["id"] for ann in loaded.dataset["annotations"]} == set(expected)
    for ann in loaded.dataset["annotations"]:
        decoded = coco_mask.decode(ann["segmentation"]).astype(bool)
        assert np.array_equal(decoded, expected[ann["id"]]), ann["id"]        # every pixel, the hole included
        assert ann["area"] == int(decoded.sum()) and ann["iscrowd"] == 0
        assert np.array_equal(loaded.annToMask(ann).astype(bool), decoded)    # and through the library's own door
    assert loaded.getCatIds() == [1] and loaded.imgs[next(iter(loaded.imgs))]["file_name"] == "img_a.png"


def test_only_finished_images_by_default_and_scope_is_finished(services, tiny, scene):
    answer, document = export_document(services)

    assert document["info"]["scope"] == "finished"
    assert [image["image_key"] for image in document["images"]] == ["img_a"]
    assert [annotation["id"] for annotation in document["annotations"]] == scene.ids("hollow", "solid")
    # img_b has a drawing and is not finished, so its drawing is not in the file: it would point at no image
    assert scene.half["annotation_id"] not in [annotation["id"] for annotation in document["annotations"]]
    assert (answer["images"], answer["annotations"]) == (1, 2)


def test_include_unfinished_adds_every_image_with_its_status_and_scope_all(services, tiny, scene):
    services.work.skip(tiny, "img_c", "pai")

    answer, document = export_document(services, include_unfinished=True)

    assert document["info"]["scope"] == "all"
    assert {image["image_key"]: image["status"] for image in document["images"]} == {
        "img_a": "done", "img_b": "in_progress", "img_c": "skipped"}
    assert [annotation["id"] for annotation in document["annotations"]] == scene.ids("hollow", "solid", "half")
    assert (answer["images"], answer["annotations"]) == (3, 3)


def test_an_image_that_was_never_opened_is_exported_as_to_do(services, tiny, scene):
    _, document = export_document(services, include_unfinished=True)

    todo, = [image for image in document["images"] if image["image_key"] == "img_c"]
    assert (todo["status"], todo["annotator"], todo["done_at"], todo["active_seconds"]) == ("todo", None, None, 0.0)


def test_deleted_annotations_are_left_out_and_the_current_version_is_used(services, tiny, scene):
    # img_b has no boxes, so it can be finished with whatever is on it. Its drawing is changed twice, and a second
    # one is drawn and deleted.
    drawn = scene.half
    redrawn = services.annotating.update(tiny, drawn["annotation_id"], "ana", base_version=drawn["version"],
                                         mask_png=png_of(HOLLOW), offset_xy=(100, 100), unsure=False,
                                         active_seconds=30.0)
    services.labels.create(tiny, "Restauração", "pai")
    relabelled = services.annotating.update(tiny, drawn["annotation_id"], "ana", base_version=redrawn["version"],
                                            label_id=2)
    gone = draw(services, "img_b", SOLID, (200, 10))
    services.annotating.delete(tiny, gone["annotation_id"], gone["version"], "ana")
    services.work.finish(tiny, "img_b", "ana")

    _, document = export_document(services)

    on_b = [annotation for annotation in document["annotations"] if annotation["image_id"] != 1]
    annotation, = on_b
    assert annotation["id"] == drawn["annotation_id"] and gone["annotation_id"] not in [a["id"] for a in on_b]
    assert annotation["attributes"]["version"] == relabelled["version"] == 3
    assert annotation["category_id"] == 2                                          # the label of the last version
    assert annotation["attributes"]["unsure"] is False                             # and its flag
    assert annotation["attributes"]["annotator"] == "pai"                          # who drew it (ana saved 2 and 3)
    assert annotation["attributes"]["active_seconds"] == 42.0                      # 12 from the first save, 30 more
    decoded = coco_mask.decode(annotation["segmentation"]).astype(bool)
    assert np.array_equal(decoded, placed(HOLLOW, (100, 100)))                     # the drawing of version 2, not 1


def test_categories_are_every_label_with_its_colour(services, tiny, scene):
    for name in ("Restauração", "Cálculo"):
        services.labels.create(tiny, name, "pai")                      # made, and never used

    _, document = export_document(services)

    assert document["categories"] == [
        {"id": 1, "name": "Cárie", "supercategory": "", "color": "#e6194b"},
        {"id": 2, "name": "Restauração", "supercategory": "", "color": "#3cb44b"},
        {"id": 3, "name": "Cálculo", "supercategory": "", "color": "#ffe119"}]


def test_a_renamed_label_is_exported_under_its_new_name_and_keeps_its_number(services, tiny, scene):
    services.labels.rename(tiny, 1, "Cárie oclusal")

    _, document = export_document(services)

    assert [(category["id"], category["name"]) for category in document["categories"]] == [(1, "Cárie oclusal")]
    assert {annotation["category_id"] for annotation in document["annotations"]} == {1}


def test_reference_boxes_say_linked_wrong_box_and_reason(services, tiny):
    services.labels.create(tiny, "Cárie", "pai")
    services.work.open(tiny, "img_a", "pai")
    linked = draw(services, "img_a", HOLLOW, (60, 55))                         # in the first box
    services.annotating.decide_box(tiny, "img_a_b01", "wrong_box", "artefact", "pai")
    services.work.finish(tiny, "img_a", "pai")
    # img_c: a box that was flagged and then cleared (and the image is not finished)
    services.annotating.decide_box(tiny, "img_c_b00", "wrong_box", "healthy", "pai")
    services.annotating.decide_box(tiny, "img_c_b00", "cleared", None, "pai")

    _, document = export_document(services, include_unfinished=True)

    by_key = {image["image_key"]: image for image in document["images"]}
    assert by_key["img_a"]["reference_boxes"] == [
        {"box_id": "img_a_b00", "bbox": [50, 50, 50, 50], "linked_annotations": [linked["annotation_id"]],
         "wrong_box": False, "reason": None},
        {"box_id": "img_a_b01", "bbox": [150, 50, 50, 50], "linked_annotations": [], "wrong_box": True,
         "reason": "artefact"}]
    assert by_key["img_c"]["reference_boxes"] == [
        {"box_id": "img_c_b00", "bbox": [10, 10, 30, 30], "linked_annotations": [], "wrong_box": False,
         "reason": None}]
    assert by_key["img_b"]["reference_boxes"] == []


def test_a_box_lists_only_the_annotations_that_link_to_it_and_are_not_deleted(services, tiny):
    services.labels.create(tiny, "Cárie", "pai")
    services.work.open(tiny, "img_a", "pai")
    first = draw(services, "img_a", HOLLOW, (60, 55))                          # linked to img_a_b00
    second = draw(services, "img_a", SOLID, (60, 60))                          # also linked to img_a_b00
    third = draw(services, "img_a", SOLID, (160, 60))                          # img_a_b01
    services.annotating.delete(tiny, second["annotation_id"], second["version"], "pai")
    services.annotating.set_links(tiny, third["annotation_id"], third["version"], ["img_a_b00", "img_a_b01"], "pai")

    _, document = export_document(services, include_unfinished=True)

    image, = [image for image in document["images"] if image["image_key"] == "img_a"]
    boxes = {box["box_id"]: box["linked_annotations"] for box in image["reference_boxes"]}
    assert boxes == {"img_a_b00": [first["annotation_id"], third["annotation_id"]],
                     "img_a_b01": [third["annotation_id"]]}                     # lowest number first
    linked = {annotation["id"]: annotation["attributes"]["linked_boxes"] for annotation in document["annotations"]}
    assert linked == {first["annotation_id"]: ["img_a_b00"], third["annotation_id"]: ["img_a_b00", "img_a_b01"]}


def test_attributes_carry_unsure_source_links_annotator_version_and_times(services, tiny, scene, db):
    outside = draw(services, "img_a", SOLID, (200, 150), unsure=True, annotator="ana", active_seconds=41.25)

    _, document = export_document(services, include_unfinished=True)

    attributes = {annotation["id"]: annotation["attributes"] for annotation in document["annotations"]}
    with db.connect() as connection:
        times = {row.annotation_id: row for row in connection.execute(
            text("SELECT annotation_id, created_at, updated_at FROM annotations"))}
    assert attributes[outside["annotation_id"]] == {
        "unsure": True, "source": "expert_added", "linked_boxes": [], "annotator": "ana", "version": 1,
        "active_seconds": 41.25, "created_at": format_time(times[outside["annotation_id"]].created_at),
        "updated_at": format_time(times[outside["annotation_id"]].updated_at)}
    assert attributes[scene.hollow["annotation_id"]]["source"] == "box"
    assert attributes[scene.hollow["annotation_id"]]["linked_boxes"] == ["img_a_b00"]
    assert attributes[scene.hollow["annotation_id"]]["unsure"] is False
    assert attributes[scene.half["annotation_id"]]["unsure"] is True
    for found in attributes.values():                                           # times are the JSON ones
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", found["created_at"])
        assert found["created_at"] <= found["updated_at"]


def test_a_project_without_boxes_has_no_reference_boxes_and_no_source(services, plain):
    services.labels.create(plain, "Cárie", "pai")
    services.work.open(plain, "img_a", "pai")
    draw(services, "img_a", SOLID, (20, 20), project=plain)
    services.work.finish(plain, "img_a", "pai")

    _, document = export_document(services, plain)

    assert document["info"]["project"] == "plain" and document["info"]["images_dir"] == "plain/images"
    assert [image["reference_boxes"] for image in document["images"]] == [[]]
    assert [annotation["attributes"]["source"] for annotation in document["annotations"]] == [None]
    assert document["images"][0]["queue_group"] == "unqueued"                   # no queue file: no group


def test_bboxes_are_x_y_width_height(services, tiny, scene):
    _, document = export_document(services)

    boxes = {annotation["id"]: annotation["bbox"] for annotation in document["annotations"]}
    assert boxes == {scene.hollow["annotation_id"]: [60, 55, 30, 30], scene.solid["annotation_id"]: [155, 60, 40, 20]}
    areas = {annotation["id"]: annotation["area"] for annotation in document["annotations"]}
    assert areas == {scene.hollow["annotation_id"]: 800, scene.solid["annotation_id"]: 800}      # the hole is not area
    image, = document["images"]
    assert [box["bbox"] for box in image["reference_boxes"]] == [[50, 50, 50, 50], [150, 50, 50, 50]]


def test_ids_are_the_database_ids_and_everything_is_sorted_by_id(services, tiny, db):
    # Labels in an order whose names sort the other way; annotations drawn on img_c (the image with the highest
    # number, and first in the queue) before img_a; so a file sorted by name, by queue or by order of drawing would
    # differ from one sorted by id.
    services.labels.create(tiny, "Zeta", "pai")
    services.labels.create(tiny, "Alfa", "pai")
    first = draw(services, "img_c", SOLID, (50, 50), label_id=2)
    second = draw(services, "img_a", SOLID, (60, 60), label_id=1)
    third = draw(services, "img_b", SOLID, (70, 70), label_id=2)

    _, document = export_document(services, include_unfinished=True)

    with db.connect() as connection:
        image_ids = dict(connection.execute(text("SELECT image_key, image_id FROM images")).all())
    assert [category["id"] for category in document["categories"]] == [1, 2]
    assert [category["name"] for category in document["categories"]] == ["Zeta", "Alfa"]
    assert [(image["image_key"], image["id"]) for image in document["images"]] == sorted(image_ids.items())
    assert [image["id"] for image in document["images"]] == sorted(image["id"] for image in document["images"])
    assert [annotation["id"] for annotation in document["annotations"]] == sorted(
        [first["annotation_id"], second["annotation_id"], third["annotation_id"]])
    assert [annotation["image_id"] for annotation in document["annotations"]] == [
        image_ids["img_c"], image_ids["img_a"], image_ids["img_b"]]                   # by annotation, not by image
    # and the ids are the same in the next export
    _, again = export_document(services, include_unfinished=True)
    assert [image["id"] for image in again["images"]] == [image["id"] for image in document["images"]]


def test_the_info_names_the_project_and_where_its_images_are(services, tiny, scene):
    answer, document = export_document(services)

    info = document["info"]
    assert (info["description"], info["version"], info["project"], info["images_dir"]) == (
        "tiny expert annotations", "1", "tiny", "tiny/images")
    assert document["licenses"] == []
    # date_created is the moment of the export, and the file is named after the same second
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", info["date_created"])
    stamp = datetime.fromisoformat(info["date_created"]).strftime("%Y%m%d-%H%M%S")
    assert answer["file"] == f"tiny-coco-{stamp}Z.json"


def test_a_project_without_work_exports_an_empty_file_that_pycocotools_still_loads(services, tiny):
    answer, document = export_document(services)

    assert (answer["images"], answer["annotations"]) == (0, 0)
    assert (document["images"], document["annotations"], document["categories"]) == ([], [], [])
    loaded = COCO(str(services.exports.path(tiny, answer["file"])))
    assert loaded.getImgIds() == [] and loaded.getAnnIds() == []


def test_an_archived_project_can_be_exported(services, tiny, scene):
    services.projects.update(tiny, archived=True)

    answer, document = export_document(services)

    assert answer["images"] == 1 and document["info"]["project"] == "tiny"


def test_a_project_that_is_not_there_cannot_be_exported_nor_its_files_asked_for(services, tiny, test_settings):
    for call in (lambda: services.exports.export("nope"), lambda: services.exports.list("nope"),
                 lambda: services.exports.path("nope", "nope-coco-20261012-153000Z.json")):
        with pytest.raises(UnknownProject):
            call()
    assert not test_settings.exports_dir.exists()                  # nothing was made for it


def test_the_names_of_projects_are_looked_up_exactly(services, tiny):
    with pytest.raises(UnknownProject):
        services.exports.export("TINY")                         # names are unique ignoring case, looked up exactly


def test_the_listing_and_the_paths_are_those_of_the_exports_that_were_made(services, tiny, scene):
    first = services.exports.export(tiny)
    second = services.exports.export(tiny, include_unfinished=True)

    listing = services.exports.list(tiny)

    assert sorted(item["file"] for item in listing) == sorted([first["file"], second["file"]])
    assert {item["file"]: item["bytes"] for item in listing} == {first["file"]: first["bytes"],
                                                                 second["file"]: second["bytes"]}
    first_bytes = services.exports.path(tiny, first["file"]).read_bytes()
    assert first_bytes != services.exports.path(tiny, second["file"]).read_bytes()          # another scope


def test_two_exports_in_the_same_second_get_different_names(db, test_settings, tiny, scene):
    exports = Exports(SqlExportReader(db), FileExportStore(test_settings.exports_dir), FixedClock(SPEC_NOW), build_coco)

    first, second, third = (exports.export(tiny) for _ in range(3))

    assert [first["file"], second["file"], third["file"]] == [
        "tiny-coco-20261012-153000Z.json", "tiny-coco-20261012-153000Z-2.json", "tiny-coco-20261012-153000Z-3.json"]
    folder = test_settings.exports_dir / "tiny"
    assert sorted(path.name for path in folder.iterdir()) == sorted(
        [first["file"], second["file"], third["file"]])                   # three files, no temporary one
    # Nothing changed between the three, and the clock is fixed, so the three are the same bytes under three names.
    assert len({(folder / name).read_bytes() for name in (first["file"], second["file"], third["file"])}) == 1


def test_the_export_keeps_accents_in_utf8(services, tiny, scene):
    services.labels.rename(tiny, 1, "Cárie proximal")

    answer = services.exports.export(tiny)

    raw = services.exports.path(tiny, answer["file"]).read_bytes()
    assert "Cárie proximal".encode("utf-8") in raw and b"\\u00e1" not in raw
    assert "Cárie proximal" in raw.decode("utf-8")


# --------------------------------------------------------------------------- one moment, while saves go on


def test_the_reader_works_in_one_repeatable_read_read_only_transaction(db):
    with in_one_moment(db) as connection:
        assert connection.execute(text("SHOW transaction_isolation")).scalar_one() == "repeatable read"
        assert connection.execute(text("SHOW transaction_read_only")).scalar_one() == "on"
        with pytest.raises(Exception, match="read-only transaction"):
            connection.execute(text("CREATE TEMP TABLE not_allowed (x int)"))


def test_the_connection_goes_back_to_the_pool_as_it_was(db, tiny):
    # A pool lends the same connection again. If the export left it read-only or at REPEATABLE READ, the next
    # save of an annotation would fail, or would not wait for the lock as it should. One connection only here, so
    # that it is certainly the one the export used, whether it read or failed.
    one = create_engine(db.url.render_as_string(hide_password=False), pool_size=1, max_overflow=0, pool_pre_ping=True)

    def is_back_to_normal():
        with one.connect() as connection:
            assert connection.execute(text("SHOW transaction_isolation")).scalar_one() == "read committed"
            assert connection.execute(text("SHOW transaction_read_only")).scalar_one() == "off"
            connection.execute(text("CREATE TEMP TABLE IF NOT EXISTS allowed (x int)"))      # a write is allowed

    try:
        SqlExportReader(one).read(tiny, include_unfinished=False)
        is_back_to_normal()
        with pytest.raises(UnknownProject):                    # a read that ends in an error gives it back too
            SqlExportReader(one).read("nope", include_unfinished=False)
        is_back_to_normal()
    finally:
        one.dispose()


def run_while_the_export_reads(db, do):
    """Context manager: ``do()`` is called once, right after the first statement the engine sends, which the
    export's reader sends first. Whatever ``do`` itself runs on the engine is left alone (it is the same engine)."""
    started = []

    def after_the_first_statement(connection, cursor, statement, parameters, context, executemany):
        if started:                                         # what ``do`` runs sends statements too: not again
            return
        started.append(statement)
        do()

    class Watch:
        def __enter__(self):
            event.listen(db, "after_cursor_execute", after_the_first_statement)
            return started

        def __exit__(self, *error):
            event.remove(db, "after_cursor_execute", after_the_first_statement)

    return Watch()


def test_an_export_reads_one_moment_while_saves_go_on(services, tiny, scene, db):
    # The reader's transaction begins with its first statement. Right after it, another unit of work saves a new
    # annotation on a finished image and commits. The reader goes on reading after that, and must not see it: the
    # file shows one moment. A second export, started later, does.
    saved = []

    def save_a_drawing():
        saved.append(draw(services, "img_a", SOLID, (200, 150), annotator="ana"))

    with run_while_the_export_reads(db, save_a_drawing):
        _, during = export_document(services)
    _, after = export_document(services)

    new, = saved
    assert [annotation["id"] for annotation in during["annotations"]] == scene.ids("hollow", "solid")
    assert [annotation["id"] for annotation in after["annotations"]] == scene.ids("hollow", "solid") + [
        new["annotation_id"]]


def test_the_snapshot_is_one_moment_for_the_images_too(services, tiny, scene, db):
    # The same idea for the scope: img_b is finished right after the first statement. The images, the boxes and the
    # annotations are all read at the first moment, so img_b is in none of them (it was not finished then).
    finished = []

    with run_while_the_export_reads(db, lambda: finished.append(services.work.finish(tiny, "img_b", "pai"))):
        _, during = export_document(services)
    _, after = export_document(services)

    assert finished
    assert [image["image_key"] for image in during["images"]] == ["img_a"]
    assert [annotation["id"] for annotation in during["annotations"]] == scene.ids("hollow", "solid")
    assert [image["image_key"] for image in after["images"]] == ["img_a", "img_b"]
    assert [annotation["id"] for annotation in after["annotations"]] == scene.ids("hollow", "solid", "half")


# --------------------------------------------------------------------------- what the reader gives


def test_the_reader_gives_a_frozen_snapshot_of_the_scope_asked_for(db, services, tiny, scene):
    reader = SqlExportReader(db)

    finished = reader.read(tiny, include_unfinished=False)
    everything = reader.read(tiny, include_unfinished=True)

    assert (finished.project.name, finished.include_unfinished) == ("tiny", False)
    assert everything.include_unfinished is True
    assert [image.key for image in finished.images] == ["img_a"]
    assert [image.key for image in everything.images] == ["img_a", "img_b", "img_c"]
    assert [label.name for label in finished.labels] == ["Cárie"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        finished.images = ()                                   # frozen


def test_the_reader_gives_each_annotation_its_current_png_and_box(db, services, tiny, scene):
    snapshot = SqlExportReader(db).read(tiny, include_unfinished=False)

    hollow, solid = snapshot.annotations
    assert (hollow.annotation_id, hollow.bbox, solid.bbox) == (
        scene.hollow["annotation_id"], BBox(60, 55, 90, 85), BBox(155, 60, 195, 80))
    assert isinstance(hollow.png, bytes) and hollow.png.startswith(b"\x89PNG")
    assert hollow.linked_boxes == ("img_a_b00",) and solid.linked_boxes == ("img_a_b01",)
    box_a, box_b = snapshot.images[0].boxes
    assert (box_a.box, box_a.decision, box_a.linked_annotations) == (
        ReferenceBox("img_a_b00", BBox(50, 50, 100, 100)), None, (hollow.annotation_id,))
    assert box_b.linked_annotations == (solid.annotation_id,)


def test_the_reader_says_whether_a_project_exists_by_its_exact_name(db, services, tiny):
    reader = SqlExportReader(db)

    assert reader.exists("tiny") is True
    assert [reader.exists(name) for name in ("TINY", "nope", "", "..", "ti\u0000ny")] == [False] * 5


def test_the_reader_raises_unknown_project_for_a_name_that_is_no_project(db, services, tiny):
    for name in ("nope", "TINY", ".."):
        with pytest.raises(UnknownProject):
            SqlExportReader(db).read(name, include_unfinished=False)


# --------------------------------------------------------------------------- when the folder cannot be written


def test_an_unwritable_exports_folder_is_export_failed_and_leaves_nothing(services, tiny, scene, test_settings,
                                                                           unwritable):
    exports = test_settings.exports_dir
    exports.mkdir()
    unwritable(exports)

    with pytest.raises(ExportFailed) as caught:
        services.exports.export(tiny)

    assert "Permission denied" in str(caught.value) and str(exports) not in str(caught.value)
    assert list(exports.iterdir()) == []
    with pytest.raises(ExportFailed):
        services.exports.export(tiny, include_unfinished=True)         # and it fails the same way again
    assert list(exports.iterdir()) == []

"""Tests for annotator.images: the image registry, the work queue and the display images.

The tiny project has three images, ``img_a.png`` and ``img_b.png`` (grey) and ``img_c.jpg``
(colour), all 300 x 200. Its queue puts img_c first, then img_a, then img_b. The ``plain``
project has no queue file. A test that needs other pictures (big ones, other colour modes)
builds a small project of its own with ``make_project``.

Times are checked with a fake clock (``clock``) that moves one second forward at every reading.
Two real readings made one after the other can fall in the same millisecond, and then a test of
"which came first" could not tell them apart.

The tests are grouped by what they check: registering the files, the queue, the status of an
image, the time spent on it, the size of the display image, the display image itself, ids that
do not exist, and transactions.
"""

import itertools
import json
import threading
import time
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from annotator import images
from annotator.db import open_db, utc_now
from annotator.images import (
    IMAGE_EXTENSIONS,
    UnknownImageError,
    _queue_plan,
    add_active_seconds,
    display_image,
    display_scale,
    display_size,
    image_size,
    image_status,
    queue,
    review_list,
    save_png_atomic,
    set_status,
    sync_images,
)
from annotator.project import ProjectError, create_project


def row(conn, image_id):
    """One row of the images table, as a dict."""
    return dict(conn.execute("SELECT * FROM images WHERE image_id = ?", (image_id,)).fetchone())


def placement(conn):
    """Where ``sync_images`` put each image in the queue: ``{image_id: (group, rank)}``."""
    return {r["image_id"]: (r["queue_group"], r["queue_rank"])
            for r in conn.execute("SELECT image_id, queue_group, queue_rank FROM images")}


def without_queue_position(image_row):
    """A row of the images table (a dict) without the two columns that give its queue position."""
    return {column: value for column, value in image_row.items()
            if column not in ("queue_group", "queue_rank")}


def count_images(conn):
    """How many images are registered."""
    return conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]


def read_png(path):
    """The mode, size and pixels of a PNG file. The file is closed again before this returns."""
    with Image.open(path) as picture:
        return picture.mode, picture.size, np.asarray(picture)


def make_project(tmp_path, pictures):
    """A project named ``custom`` over a new folder that holds the given pictures.

    ``pictures`` maps a file name to a PIL image; the extension decides the file format. The
    images are not registered yet (see ``register``).
    """
    folder = tmp_path / "custom_images"
    folder.mkdir()
    for file_name, picture in pictures.items():
        picture.save(folder / file_name)
    return create_project(tmp_path / "projects", "custom", images=folder)


def register(cfg):
    """Register the images of a project, using a connection of its own."""
    with closing(open_db(cfg)) as connection:
        sync_images(connection, cfg)


@pytest.fixture
def clock(monkeypatch):
    """A fake clock for ``annotator.images``: every reading is one second after the one before."""
    start = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)
    readings = itertools.count()
    monkeypatch.setattr(
        images, "utc_now",
        lambda: (start + timedelta(seconds=next(readings))).isoformat(timespec="milliseconds"))


# --------------------------------------------------------------------------- registering


def test_image_extensions():
    assert IMAGE_EXTENSIONS == (".png", ".jpg", ".jpeg")


def test_sync_registers_every_image_file(tiny_project, conn):
    assert sync_images(conn, tiny_project) == 3
    rows = conn.execute("SELECT * FROM images ORDER BY image_id").fetchall()
    assert [(r["image_id"], r["file_name"]) for r in rows] == [
        ("img_a", "img_a.png"), ("img_b", "img_b.png"), ("img_c", "img_c.jpg")]
    # A new row is work nobody has started: no author, no times, no progress.
    for r in rows:
        assert (r["status"], r["annotator"], r["opened_at"], r["done_at"], r["skipped_at"],
                r["active_seconds"]) == ("todo", None, None, None, None, 0)


def test_sync_looks_only_at_image_files(tiny_project, conn):
    folder = tiny_project.images_dir
    # sync_images reads names, not pictures, so empty files will do.
    for name in ("PHOTO.JPG", "extra.jpeg", "notes.txt", "scan.tif",
                 ".hidden.png", "._img_a.png", ".DS_Store"):
        (folder / name).write_bytes(b"")
    (folder / "folder.png").mkdir()                    # a folder with an image's name
    (folder / "sub").mkdir()
    (folder / "sub" / "inner.png").write_bytes(b"")    # folders are not searched
    assert sync_images(conn, tiny_project) == 5
    assert sorted(placement(conn)) == ["PHOTO", "extra", "img_a", "img_b", "img_c"]


def test_the_id_is_the_file_name_without_its_last_extension(tmp_path):
    cfg = make_project(tmp_path, {
        "scan.v2.png": Image.new("L", (40, 30)),              # a dot inside the name
        "Radiografia 01.jpeg": Image.new("RGB", (60, 30)),    # a space
        "UPPER.JPG": Image.new("L", (50, 30)),                # a capital extension
    })
    with closing(open_db(cfg)) as connection:
        assert sync_images(connection, cfg) == 3
        assert set(placement(connection)) == {"scan.v2", "Radiografia 01", "UPPER"}
    assert image_size(cfg, "scan.v2") == (40, 30)
    assert image_size(cfg, "UPPER") == (50, 30)
    assert display_image(cfg, "Radiografia 01")[0].name == "Radiografia 01.png"


def test_sync_adds_only_new_files_and_keeps_the_work_done(tiny_project, conn):
    assert sync_images(conn, tiny_project) == 3
    assert sync_images(conn, tiny_project) == 0        # nothing new
    set_status(conn, "img_a", "in_progress", "pai")
    add_active_seconds(conn, "img_a", 30)
    before = row(conn, "img_a")

    Image.new("L", (30, 20)).save(tiny_project.images_dir / "img_d.png")
    assert sync_images(conn, tiny_project) == 1
    assert row(conn, "img_a") == before                # what was done on img_a is still there
    assert row(conn, "img_d")["status"] == "todo"
    assert count_images(conn) == 4


def test_a_queue_file_edited_later_re_orders_the_registered_images(tiny_project, conn, clock):
    sync_images(conn, tiny_project)
    set_status(conn, "img_a", "in_progress", "pai")
    add_active_seconds(conn, "img_a", 30)
    set_status(conn, "img_c", "done", "filho")
    assert queue(conn) == ["img_a", "img_b"]
    before = {image_id: row(conn, image_id) for image_id in ("img_a", "img_b", "img_c")}
    assert before["img_a"]["opened_at"] and before["img_a"]["active_seconds"] == 30
    assert before["img_c"]["done_at"]                  # there is some work to be kept safe
    done_before = review_list(conn)

    # The priority list is made again: img_b first, then img_a, and img_c is not in it any more.
    tiny_project.queue_file.write_text(
        json.dumps({"test_expert_priority": ["img_b", "img_a"]}), encoding="utf-8")
    assert sync_images(conn, tiny_project) == 0        # no image is new, but the queue is updated
    assert queue(conn) == ["img_b", "img_a"]           # it follows the new file
    assert placement(conn) == {"img_b": ("test_expert_priority", 0),
                               "img_a": ("test_expert_priority", 1),
                               "img_c": ("unqueued", 2)}

    # The work done is as it was: status, who, every time, the time spent, even the file name.
    for image_id, old in before.items():
        assert without_queue_position(row(conn, image_id)) == without_queue_position(old)
    assert review_list(conn) == done_before


def test_a_changed_queue_order_re_orders_the_registered_images(tiny_project, conn):
    sync_images(conn, tiny_project)
    assert queue(conn) == ["img_c", "img_a", "img_b"]
    # project.yaml was edited: the train group is to be worked on first now.
    edited = replace(tiny_project, queue_order=["train", "test", "test_expert_priority"])
    assert sync_images(conn, edited) == 0
    assert placement(conn) == {"img_b": ("train", 0), "img_c": ("test", 1), "img_a": ("test", 2)}
    assert queue(conn) == ["img_b", "img_c", "img_a"]


def test_registered_images_whose_file_has_gone_keep_their_place_in_the_order(tiny_project, conn):
    sync_images(conn, tiny_project)
    (tiny_project.images_dir / "img_b.png").unlink()   # img_b stays registered, without its file
    Image.new("L", (30, 20)).save(tiny_project.images_dir / "img_0.png")   # and one is new
    tiny_project.queue_file.write_text(json.dumps({"test": ["img_a"]}), encoding="utf-8")
    assert sync_images(conn, tiny_project) == 1
    # The order is worked out over all the registered images and the files together: img_b and
    # img_c are not queued any more, and they share the end of the order with the new image,
    # sorted by id. No two images have the same rank.
    assert placement(conn) == {"img_a": ("test", 0), "img_0": ("unqueued", 1),
                               "img_b": ("unqueued", 2), "img_c": ("unqueued", 3)}
    assert queue(conn) == ["img_a", "img_0", "img_b", "img_c"]


def test_two_files_with_the_same_name_apart_from_the_extension_are_refused(tiny_project, conn):
    (tiny_project.images_dir / "img_a.jpg").write_bytes(b"")  # img_a.png is there already
    with pytest.raises(ProjectError, match=r"img_a\.jpg.*img_a\.png"):
        sync_images(conn, tiny_project)
    assert count_images(conn) == 0      # not even the images without a clash were registered
    assert not conn.in_transaction


def test_a_project_with_no_images(tmp_path):
    cfg = make_project(tmp_path, {})
    with closing(open_db(cfg)) as empty:
        assert sync_images(empty, cfg) == 0
        assert queue(empty) == []
        assert review_list(empty) == []


def test_queue_group_and_rank_come_from_the_queue_file(tiny_project, conn):
    sync_images(conn, tiny_project)
    # img_c is listed in test_expert_priority and again in test: the first group wins.
    assert placement(conn) == {"img_c": ("test_expert_priority", 0),
                               "img_a": ("test", 1),
                               "img_b": ("train", 2)}


def test_the_order_is_the_groups_joined_without_repeats(tiny_project, conn):
    cfg = replace(tiny_project, queue_order=["first", "second"])
    cfg.queue_file.write_text(json.dumps({
        "first": ["gone", "img_b"],      # "gone" has no file, but still takes the position 0
        "second": ["img_b", "img_a"],    # img_b is listed again: the first group keeps it
        "ignored": ["img_c"],            # a group missing from queue_order does not count
    }), encoding="utf-8")
    sync_images(conn, cfg)
    assert placement(conn) == {"img_b": ("first", 1), "img_a": ("second", 2),
                               "img_c": ("unqueued", 3)}
    assert queue(conn) == ["img_b", "img_a", "img_c"]


def test_images_missing_from_the_queue_file_come_last_sorted_by_id(tiny_project, conn):
    for name in ("img_z.png", "img_0.png"):   # neither is in splits.json; img_0 sorts before img_a
        Image.new("L", (30, 20)).save(tiny_project.images_dir / name)
    sync_images(conn, tiny_project)
    assert queue(conn) == ["img_c", "img_a", "img_b", "img_0", "img_z"]
    assert placement(conn)["img_0"] == ("unqueued", 3)
    assert placement(conn)["img_z"] == ("unqueued", 4)


def test_ids_in_no_group_are_sorted_whatever_order_they_come_in():
    # sync_images hands over the ids of a set, in no particular order. Here they come backwards.
    plan = _queue_plan(["first"], {"first": ["b"]}, ["z", "y", "m", "b", "a"])
    assert plan == {"b": ("first", 0), "a": ("unqueued", 1), "m": ("unqueued", 2),
                    "y": ("unqueued", 3), "z": ("unqueued", 4)}


@pytest.mark.parametrize("content, complaint", [
    ("{not json", "cannot be read"),
    ('["img_a", "img_b"]', "JSON object"),
    ('{"test_expert_priority": "img_c"}', "list of image ids"),
    ('{"test": ["img_a", 7]}', "list of image ids"),
])
def test_a_queue_file_that_cannot_be_used_is_a_project_error(tiny_project, conn, content,
                                                             complaint):
    tiny_project.queue_file.write_text(content, encoding="utf-8")
    with pytest.raises(ProjectError, match=complaint) as error:
        sync_images(conn, tiny_project)
    assert tiny_project.queue_file.name in str(error.value)
    assert count_images(conn) == 0
    assert not conn.in_transaction


# --------------------------------------------------------------------------- the queue


def test_queue_follows_project_order(tiny_project, conn):
    sync_images(conn, tiny_project)
    assert queue(conn) == ["img_c", "img_a", "img_b"]


def test_unqueued_images_sorted_last(plain_project, monkeypatch):
    # A folder lists its files in whatever order the disk likes. They are listed backwards
    # here, to show that the queue is sorted by id and does not depend on that order.
    real_iterdir = Path.iterdir
    with closing(open_db(plain_project)) as plain:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "iterdir", lambda folder: reversed(list(real_iterdir(folder))))
            assert sync_images(plain, plain_project) == 3
        assert queue(plain) == ["img_a", "img_b", "img_c"]
        assert placement(plain) == {"img_a": ("unqueued", 0), "img_b": ("unqueued", 1),
                                    "img_c": ("unqueued", 2)}


def test_skip_moves_to_end_and_done_is_excluded(tiny_project, conn, clock):
    sync_images(conn, tiny_project)
    set_status(conn, "img_c", "skipped", "pai")
    assert queue(conn) == ["img_a", "img_b", "img_c"]       # the first image went to the end
    set_status(conn, "img_a", "done", "pai")
    assert queue(conn) == ["img_b", "img_c"]                # a done image leaves the queue


def test_skipped_images_come_back_in_the_order_they_were_skipped(tiny_project, conn, clock):
    sync_images(conn, tiny_project)
    set_status(conn, "img_a", "skipped", "pai")
    set_status(conn, "img_c", "skipped", "pai")
    # img_c is ahead of img_a in the queue, but img_a was skipped first, so it comes first.
    assert queue(conn) == ["img_b", "img_a", "img_c"]
    set_status(conn, "img_a", "skipped", "pai")             # skipped again: to the end again
    assert queue(conn) == ["img_b", "img_c", "img_a"]


def test_a_skipped_image_without_a_time_still_goes_to_the_end(tiny_project, conn):
    # set_status always stamps skipped_at, but a row changed by hand might not have it. Being
    # skipped, not having a time, is what puts an image behind the others.
    sync_images(conn, tiny_project)
    conn.execute("UPDATE images SET status = 'skipped' WHERE image_id = 'img_c'")
    conn.commit()
    assert queue(conn) == ["img_a", "img_b", "img_c"]


def test_an_image_in_progress_keeps_its_place_and_a_reopened_one_returns_to_it(
        tiny_project, conn, clock):
    sync_images(conn, tiny_project)
    set_status(conn, "img_a", "in_progress", "pai")
    assert queue(conn) == ["img_c", "img_a", "img_b"]
    set_status(conn, "img_c", "skipped", "pai")
    assert queue(conn) == ["img_a", "img_b", "img_c"]
    set_status(conn, "img_c", "in_progress", "pai")         # opened again: no longer skipped
    assert queue(conn) == ["img_c", "img_a", "img_b"]


def test_review_list_is_newest_first(tiny_project, conn, clock):
    sync_images(conn, tiny_project)
    assert review_list(conn) == []
    set_status(conn, "img_a", "done", "pai")
    set_status(conn, "img_c", "done", "pai")
    set_status(conn, "img_b", "in_progress", "pai")         # not done: not listed
    listed = review_list(conn)
    assert [item["image_id"] for item in listed] == ["img_c", "img_a"]
    assert listed[0] == {"image_id": "img_c", "done_at": row(conn, "img_c")["done_at"]}
    assert listed[0]["done_at"] > listed[1]["done_at"]


# --------------------------------------------------------------------------- status


def test_set_status_records_who_and_when(tiny_project, conn, clock):
    sync_images(conn, tiny_project)

    set_status(conn, "img_a", "in_progress", "pai")
    opened = row(conn, "img_a")
    assert (opened["status"], opened["annotator"]) == ("in_progress", "pai")
    assert opened["opened_at"] and opened["done_at"] is None and opened["skipped_at"] is None

    set_status(conn, "img_a", "skipped", "filho")
    skipped = row(conn, "img_a")
    assert (skipped["status"], skipped["annotator"]) == ("skipped", "filho")
    assert skipped["skipped_at"] > opened["opened_at"]
    assert skipped["opened_at"] == opened["opened_at"]

    set_status(conn, "img_a", "in_progress", "pai")         # opened again
    reopened = row(conn, "img_a")
    assert reopened["opened_at"] == opened["opened_at"]     # the first opening is what counts
    assert reopened["skipped_at"] == skipped["skipped_at"]  # the record of the skip stays

    set_status(conn, "img_a", "done", "pai")
    done = row(conn, "img_a")
    assert (done["status"], done["annotator"]) == ("done", "pai")
    assert done["done_at"] > reopened["opened_at"]
    assert (done["opened_at"], done["skipped_at"]) == (opened["opened_at"], skipped["skipped_at"])

    set_status(conn, "img_a", "in_progress", "filho")       # opened again, to review it
    reviewed = row(conn, "img_a")
    assert (reviewed["status"], reviewed["annotator"]) == ("in_progress", "filho")
    assert reviewed["done_at"] == done["done_at"]           # a time is stamped, never cleared

    other = row(conn, "img_b")                              # the other images were not touched
    assert (other["status"], other["annotator"], other["opened_at"]) == ("todo", None, None)


def test_an_image_skipped_before_it_was_ever_opened_gets_opened_at_later(tiny_project, conn,
                                                                         clock):
    sync_images(conn, tiny_project)
    set_status(conn, "img_a", "skipped", "pai")
    assert row(conn, "img_a")["opened_at"] is None
    set_status(conn, "img_a", "in_progress", "pai")
    assert row(conn, "img_a")["opened_at"] is not None


def test_the_times_are_written_in_the_database_format(tiny_project, conn):
    sync_images(conn, tiny_project)
    before = utc_now()
    for status in ("in_progress", "skipped", "done"):
        set_status(conn, "img_a", status, "pai")
    after = utc_now()
    written = row(conn, "img_a")
    for column in ("opened_at", "skipped_at", "done_at"):
        # Text comparison is time comparison because every time has the same form.
        assert before <= written[column] <= after
        assert datetime.fromisoformat(written[column]).utcoffset() == timedelta(0)


def test_set_status_refuses_an_unknown_status(tiny_project, conn):
    sync_images(conn, tiny_project)
    with pytest.raises(ValueError, match="finished"):
        set_status(conn, "img_a", "finished", "pai")
    assert row(conn, "img_a")["status"] == "todo"
    assert not conn.in_transaction


def test_image_status_says_where_the_image_stands(tiny_project, conn):
    sync_images(conn, tiny_project)
    assert image_status(conn, "img_a") == "todo"
    for status in ("in_progress", "skipped", "done"):
        set_status(conn, "img_a", status, "pai")
        assert image_status(conn, "img_a") == status
    assert image_status(conn, "img_b") == "todo"             # the other images were not touched
    assert not conn.in_transaction                           # reading takes no lock


# --------------------------------------------------------------------------- time spent


def test_active_seconds_clamped(tiny_project, conn):
    sync_images(conn, tiny_project)
    add_active_seconds(conn, "img_a", 500)
    assert row(conn, "img_a")["active_seconds"] == 120      # one call counts at most 120 s
    add_active_seconds(conn, "img_a", -5)
    assert row(conn, "img_a")["active_seconds"] == 120      # and never counts backwards
    assert row(conn, "img_b")["active_seconds"] == 0


def test_active_seconds_add_up_across_calls(tiny_project, conn):
    sync_images(conn, tiny_project)
    for seconds in (0.5, 0.25, 100, 100):    # the limit is on each call, not on the total
        add_active_seconds(conn, "img_a", seconds)
    assert row(conn, "img_a")["active_seconds"] == 200.75


@pytest.mark.parametrize("seconds, counted", [
    (0, 0), (119.5, 119.5), (120, 120), (120.5, 120),
    (float("inf"), 120), (float("-inf"), 0),
    (float("nan"), 0),      # JSON can carry NaN; it must not poison the total
])
def test_active_seconds_odd_values(tiny_project, conn, seconds, counted):
    sync_images(conn, tiny_project)
    add_active_seconds(conn, "img_a", seconds)
    assert row(conn, "img_a")["active_seconds"] == counted


# --------------------------------------------------------------------------- display size


def test_display_scale_caps():
    assert display_scale(300, 200) == 1.0
    assert display_scale(5000, 4000) == pytest.approx(0.8192)
    assert display_scale(5472, 3648) == pytest.approx(
        min(4096 / 5472, (16e6 / (5472 * 3648)) ** 0.5))


@pytest.mark.parametrize("width, height, scale", [
    (4096, 100, 1.0),                  # the long side is exactly at its limit
    (4097, 100, 4096 / 4097),          # one pixel over
    (100, 4097, 4096 / 4097),          # the limit is the same for the height
    (4000, 4000, 1.0),                 # exactly 16 million pixels
    (4001, 4001, 4000 / 4001),         # one pixel more on each side
    (3910, 4099, (16e6 / (3910 * 4099)) ** 0.5),   # nearly square: the pixel limit is stricter
])
def test_display_scale_at_the_limits(width, height, scale):
    assert display_scale(width, height) == pytest.approx(scale)
    assert isinstance(display_scale(width, height), float)


@pytest.mark.parametrize("size, expected", [
    ((300, 200), (300, 200)),          # small pictures keep their size
    ((4096, 100), (4096, 100)),        # the long side is exactly at its limit
    ((4000, 4000), (4000, 4000)),      # exactly 16 million pixels
    ((5000, 4000), (4096, 3276)),      # 4000 * 0.8192 = 3276.8 is rounded down
    ((5472, 3648), (4096, 2730)),      # a 20-megapixel camera picture
    ((4237, 100), (4096, 96)),         # in floating point 4237 * (4096 / 4237) is 4095.99999...
    ((3910, 4099), (3906, 4095)),      # rounding to the nearest would give 16,003,072 pixels
    ((1, 10000), (1, 4096)),           # an image is never less than one pixel wide or high
    ((10000, 1), (4096, 1)),
])
def test_display_size_is_rounded_down(size, expected):
    assert display_size(*size) == expected


def test_the_display_size_never_exceeds_the_limits():
    # Rounding to the nearest pixel would go over 16,000,000 pixels for some nearly square
    # sizes, so this looks at the sizes around the 4000 x 4000 square, where that happens.
    for width in range(3800, 4400, 13):
        for height in range(3800, 4400, 13):
            shown_width, shown_height = display_size(width, height)
            assert max(shown_width, shown_height) <= 4096, (width, height)
            assert shown_width * shown_height <= 16_000_000, (width, height)


# --------------------------------------------------------------------------- display images


def test_image_size_is_the_original_size(tiny_project, conn):
    sync_images(conn, tiny_project)
    assert image_size(tiny_project, "img_a") == (300, 200)
    assert image_size(tiny_project, "img_c") == (300, 200)     # found although it is a .jpg


def test_display_image_cached_with_expected_size(tiny_project, conn):
    sync_images(conn, tiny_project)
    path, scale = display_image(tiny_project, "img_a")
    assert path == tiny_project.state_dir / "cache" / "display" / "img_a.png"
    assert scale == 1.0
    mode, size, pixels = read_png(path)
    assert (mode, size) == ("L", (300, 200))      # nothing to shrink: size and pixels are kept
    with Image.open(tiny_project.images_dir / "img_a.png") as source:
        assert np.array_equal(pixels, np.asarray(source))

    # It is cached: the second call returns the file it finds, and does not make it again.
    # The stand-in content shows that nothing was rewritten.
    path.write_bytes(b"cached")
    assert display_image(tiny_project, "img_a") == (path, 1.0)
    assert path.read_bytes() == b"cached"

    # And it is made again when it is missing.
    path.unlink()
    assert display_image(tiny_project, "img_a") == (path, 1.0)
    assert read_png(path)[:2] == ("L", (300, 200))
    assert [item.name for item in path.parent.iterdir()] == ["img_a.png"]   # no leftovers


def test_a_failed_write_leaves_no_half_written_file(tiny_project, conn, monkeypatch):
    sync_images(conn, tiny_project)

    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(images.os, "replace", fail)    # the last step: renaming into place
    with pytest.raises(OSError, match="disk full"):
        display_image(tiny_project, "img_a")
    # Neither the picture nor the temporary file it was written to.
    assert list((tiny_project.state_dir / "cache" / "display").iterdir()) == []


def test_save_png_atomic_makes_the_folders_and_replaces_in_one_step(tmp_path):
    # The writer behind the display images is also the one that annotator.masks uses.
    target = tmp_path / "new" / "folder" / "picture.png"      # the folders do not exist yet
    save_png_atomic(target, Image.new("L", (6, 4), 200))
    assert read_png(target)[:2] == ("L", (6, 4))
    assert [item.name for item in target.parent.iterdir()] == ["picture.png"]   # no leftovers

    save_png_atomic(target, Image.new("1", (3, 2), 1))        # a file that is there is replaced
    assert read_png(target)[:2] == ("1", (3, 2))
    assert [item.name for item in target.parent.iterdir()] == ["picture.png"]


def test_a_jpeg_is_shown_as_a_png_with_the_same_pixels(tiny_project, conn):
    sync_images(conn, tiny_project)
    path, scale = display_image(tiny_project, "img_c")
    assert (path.name, scale) == ("img_c.png", 1.0)
    mode, size, pixels = read_png(path)
    assert (mode, size) == ("RGB", (300, 200))
    with Image.open(tiny_project.images_dir / "img_c.jpg") as source:
        assert np.array_equal(pixels, np.asarray(source.convert("RGB")))


def test_display_image_mode(tmp_path):
    grey = (np.arange(30 * 40) % 251).astype(np.uint8).reshape(30, 40)
    grey_rgb = np.stack([grey, grey, grey], axis=-1)
    colour = np.stack([grey, 255 - grey, grey // 2], axis=-1)
    opaque = np.full((30, 40, 1), 255, dtype=np.uint8)

    pictures = {"l": grey, "rgb_grey": grey_rgb, "rgb_colour": colour,
                "rgba_grey": np.concatenate([grey_rgb, opaque], axis=-1),
                "rgba_colour": np.concatenate([colour, opaque], axis=-1)}
    expected = {
        "l": ("L", grey),
        "rgb_grey": ("L", grey),                   # R = G = B everywhere: one channel is enough
        "rgb_colour": ("RGB", colour),
        "rgba_grey": ("RGB", grey_rgb),            # only L and RGB sources can become L; no alpha
        "rgba_colour": ("RGB", colour),            # no transparency in the display image
    }
    # A grey RGB picture with a single value off by one, in each of the three channels in turn,
    # is not grey: the colour stays.
    for channel, name in enumerate("rgb"):
        almost_grey = grey_rgb.copy()
        almost_grey[5, 7, channel] += 1
        pictures[f"almost_grey_{name}"] = almost_grey
        expected[f"almost_grey_{name}"] = ("RGB", almost_grey)

    cfg = make_project(tmp_path, {f"{image_id}.png": Image.fromarray(pixels)
                                  for image_id, pixels in pictures.items()})
    register(cfg)
    for image_id, (mode, pixels) in expected.items():
        shown_mode, size, shown = read_png(display_image(cfg, image_id)[0])
        assert (shown_mode, size) == (mode, (40, 30)), image_id
        assert np.array_equal(shown, pixels), image_id


def test_a_picture_with_more_than_8_bits_is_refused_not_shown_wrong(tmp_path):
    # Pillow would turn such a picture into an almost white one without a word.
    sixteen_bit = (np.arange(30 * 40, dtype=np.uint16) * 50).reshape(30, 40)
    cfg = make_project(tmp_path, {"deep.png": Image.fromarray(sixteen_bit)})
    register(cfg)
    with pytest.raises(ProjectError, match="8-bit"):
        display_image(cfg, "deep")
    assert not (cfg.state_dir / "cache" / "display" / "deep.png").exists()


def test_big_pictures_are_shrunk_to_the_display_limits(tmp_path):
    big = np.full((4000, 5000), 50, dtype=np.uint8)
    big[:, 2500:] = 200                               # dark left half, light right half
    big[3000:, ::2] = 64                              # the bottom quarter: a fine pattern,
    big[3000:, 1::2] = 192                            # columns that alternate 64 and 192
    cfg = make_project(tmp_path, {"big.png": Image.fromarray(big)})
    register(cfg)

    path, scale = display_image(cfg, "big")
    assert scale == pytest.approx(0.8192)
    mode, size, pixels = read_png(path)
    assert (mode, size) == ("L", (4096, 3276))        # 4000 * 0.8192 = 3276.8, rounded down
    assert image_size(cfg, "big") == (5000, 4000)     # the size of the original is not changed
    assert pixels[100, 100] == 50 and pixels[100, 4000] == 200
    assert pixels[1000, 2040] == 50 and pixels[1000, 2056] == 200   # the edge is where it was

    # Shrinking averages neighbouring pixels, so the fine pattern fades to an even grey (spread
    # of about 14 around 128). A shrink that only picked some of the pixels would keep the full
    # contrast of 64 and show stripes that are not in the picture.
    assert pixels[2600:3200, 100:3900].std() < 32


def test_exif_orientation_is_ignored(tmp_path):
    # A JPEG can carry a tag that says "turn me by 90 degrees", and browsers obey it. Masks are
    # drawn on the pixels as stored, so the tag must not be applied to the display image.
    cfg = make_project(tmp_path, {})
    exif = Image.Exif()
    exif[0x0112] = 6                                  # the "orientation" tag: rotate by 90
    Image.new("RGB", (60, 30), (200, 100, 50)).save(cfg.images_dir / "turned.jpg", exif=exif)
    register(cfg)
    assert image_size(cfg, "turned") == (60, 30)
    assert read_png(display_image(cfg, "turned")[0])[1] == (60, 30)


def test_the_file_is_found_through_the_file_name_in_the_images_table(tmp_path):
    cfg = make_project(tmp_path, {"small.png": Image.new("L", (40, 30)),
                                  "wide.png": Image.new("L", (60, 30))})
    with closing(open_db(cfg)) as conn:
        sync_images(conn, cfg)
        conn.execute("UPDATE images SET file_name = 'wide.png' WHERE image_id = 'small'")
        conn.commit()
    # The id is only a key. The file is the one the table names, never one built from the id.
    assert image_size(cfg, "small") == (60, 30)
    assert read_png(display_image(cfg, "small")[0])[1] == (60, 30)


# --------------------------------------------------------------------------- unknown images


def test_files_are_not_images_of_the_project_until_they_are_registered(tiny_project):
    with pytest.raises(UnknownImageError):
        image_size(tiny_project, "img_a")           # the file is there, but sync_images was not run
    with pytest.raises(UnknownImageError):
        display_image(tiny_project, "img_a")


def test_a_registered_image_whose_file_has_gone_is_a_file_error(tiny_project, conn):
    sync_images(conn, tiny_project)
    (tiny_project.images_dir / "img_a.png").unlink()
    with pytest.raises(FileNotFoundError, match="img_a.png"):
        image_size(tiny_project, "img_a")
    with pytest.raises(FileNotFoundError, match="img_a.png"):
        display_image(tiny_project, "img_a")


@pytest.mark.parametrize("call", [
    lambda cfg, conn, image_id: set_status(conn, image_id, "done", "pai"),
    lambda cfg, conn, image_id: add_active_seconds(conn, image_id, 5),
    lambda cfg, conn, image_id: image_size(cfg, image_id),
    lambda cfg, conn, image_id: display_image(cfg, image_id),
    lambda cfg, conn, image_id: image_status(conn, image_id),
], ids=["set_status", "add_active_seconds", "image_size", "display_image", "image_status"])
@pytest.mark.parametrize("image_id", [
    "img_zz",                  # no such image
    "img_a.png",               # a file name is not an id
    "../../etc/passwd",        # an id is never turned into a path
    "",
])
def test_an_unknown_image_id_is_refused(tiny_project, conn, call, image_id):
    sync_images(conn, tiny_project)
    with pytest.raises(UnknownImageError, match="no image") as error:
        call(tiny_project, conn, image_id)
    assert isinstance(error.value, KeyError)
    assert error.value.image_id == image_id
    # The message says which id, as plain text (a bare KeyError would put it all in quotes).
    assert repr(image_id) in str(error.value)
    assert not str(error.value).startswith(("'", '"'))
    assert not conn.in_transaction                  # a refused call leaves nothing open
    assert count_images(conn) == 3
    assert {r["status"] for r in conn.execute("SELECT status FROM images")} == {"todo"}


# --------------------------------------------------------------------------- transactions


def test_changes_are_committed(tiny_project, conn):
    # A request opens its own connection, so what one connection wrote has to be committed
    # for the next request to see it.
    sync_images(conn, tiny_project)
    set_status(conn, "img_a", "done", "pai")
    add_active_seconds(conn, "img_a", 10)
    with closing(open_db(tiny_project)) as second:
        assert count_images(second) == 3
        assert row(second, "img_a")["status"] == "done"
        assert row(second, "img_a")["active_seconds"] == 10


def test_image_functions_take_part_in_a_transaction_the_caller_has_open(tiny_project, conn):
    sync_images(conn, tiny_project)
    conn.execute("INSERT INTO labels(name, norm_name, color, created_at) "
                 "VALUES ('Cárie', 'carie', '#e6194b', 't')")
    assert conn.in_transaction                  # the caller has written a row and not committed

    set_status(conn, "img_a", "done", "pai")
    add_active_seconds(conn, "img_a", 10)
    assert conn.in_transaction                  # nothing was committed behind the caller's back

    conn.rollback()                             # what happens to the caller's work is up to it
    assert row(conn, "img_a")["status"] == "todo"
    assert row(conn, "img_a")["active_seconds"] == 0
    assert conn.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 0


def test_a_sync_waits_for_a_writer_before_it_looks_at_the_registered_images(tiny_project, conn):
    # sync_images works out the order over the registered images, so it has to look at them
    # and then write, with nobody writing in between. Request 1 (the test, on `conn`) holds the
    # write lock and has registered an image that is not in the folder, with a place in the
    # order that clashes with another image's; it has not committed. Request 2, in another
    # thread and on its own connection, runs sync_images. If it looked at the registered images
    # before waiting for the lock it would not know that image, and would leave it where it
    # is. It must wait first, then see the image, and give it its place among the others.
    sync_images(conn, tiny_project)
    ready, go = threading.Event(), threading.Event()
    outcome = {}

    def request_2():
        second = open_db(tiny_project)  # a connection can only be used by the thread that made it
        try:
            ready.set()
            go.wait(5)
            outcome["added"] = sync_images(second, tiny_project)
        except Exception as error:  # recorded here, checked by the test below
            outcome["error"] = error
        finally:
            second.close()

    thread = threading.Thread(target=request_2, daemon=True)
    thread.start()
    assert ready.wait(5)

    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO images(image_id, file_name, queue_group, queue_rank) "
                 "VALUES ('img_x', 'img_x.png', 'train', 2)")
    go.set()
    time.sleep(0.3)  # long enough for request 2 to run into the lock
    conn.commit()

    thread.join(10)
    assert not thread.is_alive()
    assert "error" not in outcome, outcome
    assert outcome["added"] == 0
    # img_c, img_a and img_b are queued (0, 1, 2); the image of request 1 is not, and follows.
    assert placement(conn) == {"img_c": ("test_expert_priority", 0), "img_a": ("test", 1),
                               "img_b": ("train", 2), "img_x": ("unqueued", 3)}


def test_a_refused_operation_leaves_no_lock_behind(tiny_project, conn):
    sync_images(conn, tiny_project)
    with pytest.raises(UnknownImageError):
        set_status(conn, "img_zz", "done", "pai")
    with closing(open_db(tiny_project)) as second:
        second.execute("PRAGMA busy_timeout = 0")   # fail now instead of waiting for the lock
        set_status(second, "img_a", "in_progress", "filho")
    assert row(conn, "img_a")["status"] == "in_progress"

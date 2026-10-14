"""Tests for annotator.application.work: the images of a project, and how the expert moves through them.

``ImageWork`` answers the questions of the home screen and of the image screen, and moves an image from one
status to the next::

    projects()                   the active projects with their progress, or with their error
    queue(p), review(p)          the images left to do, in order, and the finished ones
    image(p, i)                  what the image screen needs: size, status, boxes and annotations
    original_size(p, i)          the size of the original, from the database (plan decision 3)
    display_png(p, i)            the picture the iPad draws on
    open, skip, finish           the status of the image, for an annotator
    heartbeat(p, i, seconds)     the time the expert has spent on it

The rules of the status (what ``open`` does to a done image, when ``finish`` is refused, how long a heartbeat
counts) are the ``ImageTask``'s and are tested in ``test_domain_image_task.py``. What is tested here is what the
use case adds: it finds the project, takes the lock for a change, saves and commits, and answers with v1's
shapes. The tests that v1 had on the registry and the queue (``test_images.py``) and on the routes of the images
(``test_api.py``) are ported where they are about this layer: the queue and the review list (v1's ``queue`` and
``review_list``), a heartbeat's limit, the answers of ``open``, ``skip`` and ``done``, and an image that is not
there. The display image itself, and the files, are tested with the adapter, in
``test_infrastructure_display_images.py``; here the display images are the fake of ``fakes.py``.
"""

import math

import pytest

from annotator.application.errors import ImageFileMissing, UnreadableImage, UnsupportedImage
from annotator.application.projects import ProjectRequest
from annotator.domain.errors import UnknownImage, UnresolvedBoxes

from application_support import (  # noqa: F401  (annotating, carie, labels, projects, use_cases, work: fixtures)
    UseCases,
    WatchedUnits,
    add_picture_project,
    annotating,
    carie,
    draw,
    labels,
    projects,
    use_cases,
    work,
)
from domain_support import NOW
from fakes import FakeStore, clock, data, display, store  # noqa: F401  (pytest fixtures)

pytestmark = pytest.mark.usefixtures("projects")

PROGRESS_AT_THE_START = {"images_total": 3, "images_done": 0, "boxes_total": 3, "boxes_resolved": 0}


def json_time(seconds):
    """The moment ``seconds`` after 09:00:00 UTC, as the JSON answers write it (seconds may have a fraction)."""
    whole, fraction = divmod(round(seconds * 1000), 1000)
    return f"2026-10-11T09:00:{whole:02d}.{fraction:03d}+00:00"


def resolve_the_boxes_of_img_a(annotating, carie):
    """Draw in the box img_a_b00 and flag img_a_b01 as wrong: img_a can be finished now."""
    draw(annotating, carie["label_id"], 50, 50, 100, 100)
    annotating.decide_box("tiny", "img_a_b01", "wrong_box", "artefact", "pai")


# --------------------------------------------------------------------------- the list of projects


def test_projects_lists_active_projects_with_progress_and_broken_ones_with_their_error(work, use_cases, data):
    use_cases.setup.create(ProjectRequest("Zeta", "tiny/images"))
    use_cases.setup.create(ProjectRequest("old", "tiny/images"))
    use_cases.setup.update("old", archived=True)                          # hidden from the expert
    data.problems["plain/images"] = "'plain/images' cannot be read: Permission denied"     # now plain cannot be used

    listed = work.projects()

    # By the codes of the characters, as the repository sorts them: the capital Z comes first.
    assert listed == [
        {"name": "Zeta", "images_total": 3, "images_done": 0, "boxes_total": 0, "boxes_resolved": 0},
        {"name": "plain", "error": "'plain/images' cannot be read: Permission denied"},
        {"name": "tiny", **PROGRESS_AT_THE_START},
    ]
    assert list(listed[2]) == ["name", "images_total", "images_done", "boxes_total", "boxes_resolved"]
    assert list(listed[1]) == ["name", "error"]


def test_the_list_shows_a_project_that_works_again_once_its_folder_is_back(work, data):
    data.problems["tiny/images"] = "'tiny/images' is not a folder in the data folder"
    assert work.projects()[1] == {"name": "tiny", "error": "'tiny/images' is not a folder in the data folder"}
    del data.problems["tiny/images"]
    assert work.projects()[1] == {"name": "tiny", **PROGRESS_AT_THE_START}


def test_the_list_counts_the_work_done(work, annotating, carie):
    resolve_the_boxes_of_img_a(annotating, carie)
    work.finish("tiny", "img_a", "pai")
    work.finish("tiny", "img_b", "pai")
    tiny = next(entry for entry in work.projects() if entry["name"] == "tiny")
    assert tiny == {"name": "tiny", "images_total": 3, "images_done": 2, "boxes_total": 3, "boxes_resolved": 2}


def test_a_store_without_projects_has_an_empty_list(data, clock, display):
    assert UseCases(FakeStore(), data, clock, display).work.projects() == []


def test_an_archived_project_is_not_in_the_list_and_is_back_when_unarchived(work, use_cases):
    use_cases.setup.update("plain", archived=True)
    assert [entry["name"] for entry in work.projects()] == ["tiny"]
    use_cases.setup.update("plain", archived=False)
    assert [entry["name"] for entry in work.projects()] == ["plain", "tiny"]


# --------------------------------------------------------------------------- the queue and the review list


def test_queue_has_the_images_left_in_order_and_the_progress(work):
    answer = work.queue("tiny")
    assert list(answer) == ["next", "progress"]
    assert answer == {"next": ["img_c", "img_a", "img_b"], "progress": PROGRESS_AT_THE_START}
    assert work.queue("plain") == {"next": ["img_a", "img_b", "img_c"],      # no queue file: by id
                                   "progress": {"images_total": 3, "images_done": 0, "boxes_total": 0,
                                                "boxes_resolved": 0}}


def test_an_image_that_is_open_keeps_its_place_and_a_skipped_one_goes_to_the_end(work, clock):
    work.open("tiny", "img_c", "pai")
    assert work.queue("tiny")["next"] == ["img_c", "img_a", "img_b"]
    clock.advance(1)
    work.skip("tiny", "img_c", "pai")
    assert work.queue("tiny")["next"] == ["img_a", "img_b", "img_c"]
    clock.advance(1)
    work.skip("tiny", "img_a", "pai")                           # behind everything else, skipped images included
    assert work.queue("tiny")["next"] == ["img_b", "img_c", "img_a"]
    work.open("tiny", "img_c", "pai")                          # opened again: back in its place by rank
    assert work.queue("tiny")["next"] == ["img_c", "img_b", "img_a"]


def test_a_finished_image_leaves_the_queue_and_counts_in_the_progress(work):
    work.finish("tiny", "img_b", "pai")
    answer = work.queue("tiny")
    assert answer["next"] == ["img_c", "img_a"]
    assert answer["progress"]["images_done"] == 1


def test_review_lists_the_finished_images_newest_first(work, annotating, clock):
    assert work.review("tiny") == []
    work.finish("tiny", "img_b", "pai")
    clock.advance(1)
    annotating.decide_box("tiny", "img_c_b00", "wrong_box", None, "pai")
    work.finish("tiny", "img_c", "pai")

    assert work.review("tiny") == [{"image_id": "img_c", "done_at": json_time(1)},
                                   {"image_id": "img_b", "done_at": json_time(0)}]


def test_the_review_times_are_utc_with_milliseconds(work, clock):
    clock.advance(2.25)
    work.finish("tiny", "img_b", "pai")
    (finished,) = work.review("tiny")
    assert finished["done_at"] == "2026-10-11T09:00:02.250+00:00"
    assert list(finished) == ["image_id", "done_at"]


# --------------------------------------------------------------------------- the image screen


def test_image_has_what_the_image_screen_needs(work, annotating, carie):
    resolve_the_boxes_of_img_a(annotating, carie)

    assert work.image("tiny", "img_a") == {
        "image_id": "img_a", "width": 300, "height": 200, "display_scale": 1.0, "status": "todo",
        "boxes": [
            {"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100, "decision": None,
             "linked_annotations": [1], "resolved": True},
            {"box_id": "img_a_b01", "xmin": 150, "ymin": 50, "xmax": 200, "ymax": 100, "decision": "wrong_box",
             "linked_annotations": [], "resolved": True}],
        "annotations": [
            {"annotation_id": 1, "image_id": "img_a", "label_id": 1, "label_name": "Cárie", "color": "#e6194b",
             "unsure": False, "deleted": False, "source": "box", "linked_boxes": ["img_a_b00"],
             "bbox": [50, 50, 100, 100], "area": 2500, "version": 1}],
    }


def test_an_image_screen_reflects_the_status_the_annotator_gave_it(work):
    work.open("tiny", "img_a", "pai")
    assert work.image("tiny", "img_a")["status"] == "in_progress"
    work.skip("tiny", "img_a", "pai")
    assert work.image("tiny", "img_a")["status"] == "skipped"


def test_an_image_without_boxes_has_none_to_show(work):
    view = work.image("tiny", "img_b")                      # the project has boxes, this image has none
    assert (view["boxes"], view["annotations"]) == ([], [])
    assert work.image("plain", "img_a")["boxes"] == []      # a project without boxes at all


def test_only_the_annotations_that_are_not_deleted_are_shown_in_order(work, annotating, carie):
    first = draw(annotating, carie["label_id"], 50, 50, 100, 100)
    gone = draw(annotating, carie["label_id"], 150, 50, 200, 100)
    draw(annotating, carie["label_id"], 10, 10, 20, 20)
    annotating.delete("tiny", gone["annotation_id"], gone["version"], "pai")

    shown = work.image("tiny", "img_a")["annotations"]

    assert [annotation["annotation_id"] for annotation in shown] == [first["annotation_id"], 3]
    assert not any(annotation["deleted"] for annotation in shown)


def test_the_image_of_a_big_picture_shows_the_size_of_the_original_and_the_scale_of_the_display_image(
        work, use_cases, data):
    add_picture_project(use_cases, data, "camera", 5472, 3648)
    view = work.image("camera", "pic")
    assert (view["width"], view["height"]) == (5472, 3648)
    assert view["display_scale"] == pytest.approx(4096 / 5472)


@pytest.mark.parametrize("key", ["img_zz", "img_a.png", "../../etc/passwd", ""])
def test_an_image_that_is_not_registered_is_unknown_whatever_it_looks_like(work, key):
    # An id is only ever looked up: the file name of a real image, or something that looks like a path, is no id.
    with pytest.raises(UnknownImage) as error:
        work.image("tiny", key)
    assert error.value.key == key


# --------------------------------------------------------------------------- the size of the original


def test_original_size_is_the_size_stored_when_the_image_was_registered(work, use_cases, data):
    assert work.original_size("tiny", "img_a") == (300, 200)
    assert work.original_size("tiny", "img_c") == (300, 200)           # found although it is a .jpg
    add_picture_project(use_cases, data, "camera", 5472, 3648)
    assert work.original_size("camera", "pic") == (5472, 3648)


def test_the_size_and_the_image_screen_do_not_open_the_file(work, data, display):
    # Plan decision 3: sizes come from the database. Only the display picture needs the file.
    data.images["tiny/images"] = [image for image in data.images["tiny/images"]
                                  if image.key != "img_a"]                  # img_a.png has gone from the folder

    assert work.original_size("tiny", "img_a") == (300, 200)
    assert work.image("tiny", "img_a")["width"] == 300
    assert display.calls == []


def test_the_size_of_an_image_that_is_not_registered_is_unknown(work):
    with pytest.raises(UnknownImage):
        work.original_size("tiny", "img_zz")


# --------------------------------------------------------------------------- the display picture


def test_display_png_asks_the_display_images_for_the_picture_of_the_image(work, display, store):
    path = work.display_png("tiny", "img_b")

    task = store.task("tiny", "img_b")
    assert path == display.cache / str(store.project("tiny").project_id) / f"{task.image_id}-{display.FINGERPRINT}.png"
    assert display.calls == [("tiny", "img_b")]


@pytest.mark.parametrize("error", [ImageFileMissing("tiny/images/img_a.png"), UnreadableImage(), UnsupportedImage()],
                         ids=lambda error: type(error).__name__)
def test_the_errors_of_the_picture_reach_the_caller_as_they_are(work, display, error):
    display.problems[("tiny", "img_a")] = error
    with pytest.raises(type(error)) as raised:
        work.display_png("tiny", "img_a")
    assert raised.value is error


def test_the_picture_is_made_while_no_unit_of_work_is_open(store, data, clock, display):
    # Making a display picture can take half a second; a database transaction must not wait for it.
    units = WatchedUnits(store)
    units.watch(display, "display_png")

    UseCases(store, data, clock, display, units=units).work.display_png("tiny", "img_a")

    assert units.calls == [("display_png", 0)]


def test_a_picture_of_an_image_that_is_not_registered_is_not_asked_for(work, display):
    with pytest.raises(UnknownImage):
        work.display_png("tiny", "img_zz")
    assert display.calls == []


# --------------------------------------------------------------------------- open, skip, finish


def test_open_starts_the_image_for_the_annotator_and_answers_with_its_status(work, store, clock):
    clock.advance(5)

    assert work.open("tiny", "img_a", "pai") == {"image_id": "img_a", "status": "in_progress"}

    task = store.task("tiny", "img_a")
    assert (task.status, task.annotator, task.opened_at) == ("in_progress", "pai", clock.now())
    assert store.task("tiny", "img_b").status == "todo"                   # the others were not touched


def test_opening_a_done_image_to_review_it_leaves_it_done_as_it_was(work, store, clock):
    work.finish("tiny", "img_b", "pai")
    done_at = store.task("tiny", "img_b").done_at
    clock.advance(60)

    assert work.open("tiny", "img_b", "filho") == {"image_id": "img_b", "status": "done"}

    task = store.task("tiny", "img_b")
    assert (task.status, task.annotator, task.done_at) == ("done", "pai", done_at)       # who and when are kept


def test_opening_an_image_that_is_in_progress_leaves_who_and_when_alone(work, store, clock):
    work.open("tiny", "img_a", "pai")
    opened_at = store.task("tiny", "img_a").opened_at
    clock.advance(60)

    assert work.open("tiny", "img_a", "filho")["status"] == "in_progress"

    task = store.task("tiny", "img_a")
    assert (task.annotator, task.opened_at) == ("pai", opened_at)


def test_opening_a_skipped_image_puts_it_in_progress_again(work, store, clock):
    work.skip("tiny", "img_a", "pai")
    clock.advance(60)
    assert work.open("tiny", "img_a", "filho") == {"image_id": "img_a", "status": "in_progress"}
    task = store.task("tiny", "img_a")
    assert (task.annotator, task.opened_at, task.skipped_at) == ("filho", clock.now(), NOW)   # skipped_at is kept


def test_skip_answers_with_the_status_and_records_who_and_when(work, store, clock):
    clock.advance(7)
    assert work.skip("tiny", "img_c", "pai") == {"image_id": "img_c", "status": "skipped"}
    task = store.task("tiny", "img_c")
    assert (task.status, task.annotator, task.skipped_at) == ("skipped", "pai", clock.now())


def test_skipping_stamps_the_time_every_time(work, store, clock):
    work.skip("tiny", "img_c", "pai")
    clock.advance(30)
    work.skip("tiny", "img_c", "pai")
    assert store.task("tiny", "img_c").skipped_at == clock.now()


def test_finish_marks_the_image_done_when_no_box_is_left_open(work, store, clock):
    clock.advance(9)
    assert work.finish("tiny", "img_b", "pai") == {"image_id": "img_b", "status": "done"}   # img_b has no boxes
    task = store.task("tiny", "img_b")
    assert (task.status, task.annotator, task.done_at) == ("done", "pai", clock.now())


def test_finish_is_refused_while_a_box_is_open_and_says_which_ones(work, store):
    before = store.copy()

    with pytest.raises(UnresolvedBoxes) as refused:
        work.finish("tiny", "img_a", "pai")

    assert refused.value.box_ids == ["img_a_b00", "img_a_b01"]
    assert store.same_as(before)                                             # the status did not move


def test_finish_accepts_boxes_settled_by_a_drawing_or_by_a_wrong_box_verdict(work, annotating, carie):
    draw(annotating, carie["label_id"], 50, 50, 100, 100)                    # settles img_a_b00
    with pytest.raises(UnresolvedBoxes) as refused:
        work.finish("tiny", "img_a", "pai")
    assert refused.value.box_ids == ["img_a_b01"]

    annotating.decide_box("tiny", "img_a_b01", "wrong_box", None, "pai")      # settles img_a_b01
    assert work.finish("tiny", "img_a", "pai")["status"] == "done"


def test_finishing_again_stamps_the_time_again(work, store, clock):
    work.finish("tiny", "img_b", "pai")
    clock.advance(30)
    work.finish("tiny", "img_b", "pai")
    assert store.task("tiny", "img_b").done_at == clock.now()


@pytest.mark.parametrize("change", [
    lambda work, key: work.open("tiny", key, "pai"),
    lambda work, key: work.skip("tiny", key, "pai"),
    lambda work, key: work.finish("tiny", key, "pai"),
    lambda work, key: work.heartbeat("tiny", key, 5.0),
], ids=["open", "skip", "finish", "heartbeat"])
def test_an_image_that_is_not_registered_cannot_be_changed(work, store, change):
    before = store.copy()
    with pytest.raises(UnknownImage):
        change(work, "img_zz")
    assert store.same_as(before)


def test_the_work_on_an_image_is_not_the_work_on_the_image_of_the_same_name_in_another_project(work, store):
    work.finish("plain", "img_b", "pai")
    assert work.review("tiny") == [] and [entry["image_id"] for entry in work.review("plain")] == ["img_b"]
    assert work.queue("tiny")["next"] == ["img_c", "img_a", "img_b"]
    assert work.queue("plain")["next"] == ["img_a", "img_c"]


# --------------------------------------------------------------------------- the time spent


def test_heartbeat_adds_the_seconds_and_answers_with_the_image(work, store):
    assert work.heartbeat("tiny", "img_a", 10) == {"image_id": "img_a"}
    assert store.task("tiny", "img_a").active_seconds == 10.0
    assert store.task("tiny", "img_b").active_seconds == 0.0


def test_active_seconds_clamped(work, store):
    work.heartbeat("tiny", "img_a", 500)
    assert store.task("tiny", "img_a").active_seconds == 120           # one report counts at most 120 s
    work.heartbeat("tiny", "img_a", -5)
    assert store.task("tiny", "img_a").active_seconds == 120           # and never counts backwards


def test_active_seconds_add_up_across_calls(work, store):
    for seconds in (0.5, 0.25, 100, 100):                               # the limit is on each call, not on the total
        work.heartbeat("tiny", "img_a", seconds)
    assert store.task("tiny", "img_a").active_seconds == 200.75


@pytest.mark.parametrize("seconds, counted", [
    (0, 0), (119.5, 119.5), (120, 120), (120.5, 120), (math.inf, 120), (-math.inf, 0),
    (math.nan, 0),                                              # JSON can carry NaN; it must not poison the total
])
def test_active_seconds_odd_values(work, store, seconds, counted):
    work.heartbeat("tiny", "img_a", seconds)
    assert store.task("tiny", "img_a").active_seconds == counted


def test_a_heartbeat_does_not_change_the_status_or_who_has_the_image(work, store):
    work.open("tiny", "img_a", "pai")
    before = store.task("tiny", "img_a")
    work.heartbeat("tiny", "img_a", 30)
    after = store.task("tiny", "img_a")
    assert (after.status, after.annotator, after.opened_at) == (before.status, before.annotator, before.opened_at)

"""Tests for annotator.application.views: the plain dictionaries the use cases hand to the screens.

A view is made of values that JSON can carry (text, numbers, lists, dictionaries, ``None``): no
``datetime``, no domain object. The interface layer sends it as it is, so the shape of each view is
part of the API, and these tests spell the shapes out. The first one is the time format, which
every screen shares: ``2026-10-11T14:03:22.123+00:00``, UTC, with milliseconds.

There are two sets of views. The views of project set-up (the report of a check, the answer of a refresh)
are the admin's. The views of the expert's work are v1's own shapes, which the iPad client reads and which
did not change (spec 7.1): a label, an annotation, a box and an image, with the same keys in the same order
as v1's ``labels._as_dict``, ``annotations._as_dict``, ``boxes.box_status`` and the answer of
``GET /api/projects/{p}/images/{i}``.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from annotator.application.views import (
    annotation_view,
    box_view,
    format_time,
    image_view,
    label_view,
    refresh_view,
    report_view,
)
from annotator.domain.labels import LabelCatalog

from domain_support import NOW, at, draw, repository, tiny_task  # noqa: F401  (repository is a pytest fixture)


def test_times_are_utc_with_milliseconds():
    moment = datetime(2026, 10, 11, 14, 3, 22, 123000, tzinfo=timezone.utc)
    assert format_time(moment) == "2026-10-11T14:03:22.123+00:00"


def test_milliseconds_are_always_there_and_never_rounded_up():
    assert format_time(datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)) == "2026-10-11T09:00:00.000+00:00"
    # A moment is cut to the millisecond, not rounded: 22.123999 s is 22.123 s, not 22.124.
    assert format_time(datetime(2026, 10, 11, 14, 3, 22, 123999, tzinfo=timezone.utc)) == (
        "2026-10-11T14:03:22.123+00:00")


def test_a_time_in_another_zone_is_written_in_utc():
    # 11:03 in Sao Paulo (UTC-3) is 14:03 in UTC: the same moment, written the way the API always does.
    sao_paulo = timezone(timedelta(hours=-3))
    assert format_time(datetime(2026, 10, 11, 11, 3, 22, tzinfo=sao_paulo)) == "2026-10-11T14:03:22.000+00:00"


def test_no_time_stays_none():
    assert format_time(None) is None


def test_the_report_view_has_the_keys_of_the_check_report_in_order():
    report = report_view(
        name="tiny", images=3, boxes=3, groups=[{"name": "test", "images": 1}], queue_order=["test"],
        problems=["a problem"], warnings=["a warning"])
    assert list(report) == ["name", "images", "boxes", "groups", "queue_order", "problems", "warnings"]
    assert report == {"name": "tiny", "images": 3, "boxes": 3, "groups": [{"name": "test", "images": 1}],
                      "queue_order": ["test"], "problems": ["a problem"], "warnings": ["a warning"]}
    json.dumps(report)                                  # a view is made of what JSON can carry


def test_the_refresh_view_always_has_the_three_counts_and_the_problems():
    # The shape is stable (ruling R11): "problems" is there even when no file was skipped, as an empty list.
    clean = refresh_view(added=2, missing=1, requeued=5, problems=[])
    assert list(clean) == ["added", "missing", "requeued", "problems"]
    assert clean == {"added": 2, "missing": 1, "requeued": 5, "problems": []}
    assert refresh_view(added=0, missing=0, requeued=0, problems=["x.png: not a picture"]) == {
        "added": 0, "missing": 0, "requeued": 0, "problems": ["x.png: not a picture"]}


@pytest.mark.parametrize("view", [
    report_view(name="n", images=0, boxes=0, groups=[], queue_order=[], problems=[], warnings=[]),
    refresh_view(added=1, missing=0, requeued=0, problems=["p"]),
    refresh_view(added=1, missing=0, requeued=0, problems=[]),
])
def test_every_view_is_json(view):
    assert json.loads(json.dumps(view)) == view


# --------------------------------------------------------------------------- the expert's views

ANNOTATION_KEYS = ["annotation_id", "image_id", "label_id", "label_name", "color", "unsure", "deleted", "source",
                   "linked_boxes", "bbox", "area", "version"]
BOX_KEYS = ["box_id", "xmin", "ymin", "xmax", "ymax", "decision", "linked_annotations", "resolved"]
IMAGE_KEYS = ["image_id", "width", "height", "display_scale", "status", "boxes", "annotations"]


@pytest.fixture
def catalog():
    """The labels "Cárie" (number 1) and "Restauração" (number 2) of a project."""
    catalog = LabelCatalog(project_id=1, labels=[], labels_created=0)
    catalog.create("Cárie", "pai", NOW)
    catalog.create("Restauração", "pai", NOW)
    return catalog


def test_a_label_view_has_v1s_keys(catalog):
    view = label_view(catalog.get(1), 3)
    assert list(view) == ["label_id", "name", "color", "n_uses"]
    assert view == {"label_id": 1, "name": "Cárie", "color": "#e6194b", "n_uses": 3}
    assert label_view(catalog.get(2), 0) == {"label_id": 2, "name": "Restauração", "color": "#3cb44b", "n_uses": 0}


def test_an_annotation_view_has_v1s_keys(repository, catalog):
    task = tiny_task("img_a")
    annotation = draw(task, 50, 50, 100, 100, label_id=2, unsure=True)
    repository.save(task)                                          # the number is given when it is saved

    view = annotation_view(annotation, "img_a", catalog)

    assert list(view) == ANNOTATION_KEYS
    assert view == {"annotation_id": 1, "image_id": "img_a", "label_id": 2, "label_name": "Restauração",
                    "color": "#3cb44b", "unsure": True, "deleted": False, "source": "box",
                    "linked_boxes": ["img_a_b00"], "bbox": [50, 50, 100, 100], "area": 2500, "version": 1}
    assert type(view["linked_boxes"]) is list and type(view["bbox"]) is list     # lists, as JSON writes them


def test_an_annotation_view_shows_the_name_and_colour_the_label_has_now(repository, catalog):
    task = tiny_task("img_a")
    annotation = draw(task, 50, 50, 100, 100, label_id=1)
    repository.save(task)

    catalog.rename(1, "Cárie oclusal")                             # the annotation points to the number, not the name

    view = annotation_view(annotation, "img_a", catalog)
    assert (view["label_id"], view["label_name"]) == (1, "Cárie oclusal")


def test_an_annotation_view_says_where_the_annotation_comes_from_and_whether_it_was_deleted(repository, catalog):
    boxed = tiny_task("img_a")
    in_a_box = draw(boxed, 50, 50, 100, 100)
    outside = draw(boxed, 200, 150, 220, 170)                      # over no box: something the boxes missed
    repository.save(boxed)
    boxed.delete_annotation(outside.annotation_id, 1, "pai", at(1))
    plain = tiny_task("img_a", has_boxes=False)
    in_plain = draw(plain, 50, 50, 100, 100)
    repository.save(plain)

    assert annotation_view(in_a_box, "img_a", catalog)["source"] == "box"
    deleted = annotation_view(outside, "img_a", catalog)
    assert (deleted["source"], deleted["linked_boxes"], deleted["deleted"], deleted["version"]) == (
        "expert_added", [], True, 2)
    assert annotation_view(in_plain, "img_a", catalog)["source"] is None        # a project without boxes


def test_a_box_view_has_v1s_keys(repository):
    task = tiny_task("img_a")
    drawn = draw(task, 50, 50, 100, 100)                          # in the box img_a_b00
    task.decide_box("img_a_b01", "wrong_box", "artefact", "pai", at(1))
    repository.save(task)

    first, second = (box_view(state) for state in task.box_states())

    assert list(first) == BOX_KEYS
    assert first == {"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100, "decision": None,
                     "linked_annotations": [drawn.annotation_id], "resolved": True}
    assert second == {"box_id": "img_a_b01", "xmin": 150, "ymin": 50, "xmax": 200, "ymax": 100,
                      "decision": "wrong_box", "linked_annotations": [], "resolved": True}
    assert type(first["linked_annotations"]) is list


def test_a_box_that_nothing_settles_is_not_resolved():
    (first, second) = (box_view(state) for state in tiny_task("img_a").box_states())
    assert (first["decision"], first["linked_annotations"], first["resolved"]) == (None, [], False)
    assert second["resolved"] is False


def test_image_view_has_v1s_keys(repository, catalog):
    task = tiny_task("img_a")
    draw(task, 50, 50, 100, 100)
    repository.save(task)

    view = image_view(task, catalog)

    assert list(view) == IMAGE_KEYS
    assert (view["image_id"], view["width"], view["height"], view["display_scale"], view["status"]) == (
        "img_a", 300, 200, 1.0, "todo")
    assert [box["box_id"] for box in view["boxes"]] == ["img_a_b00", "img_a_b01"]
    assert [annotation["annotation_id"] for annotation in view["annotations"]] == [1]
    assert list(view["boxes"][0]) == BOX_KEYS and list(view["annotations"][0]) == ANNOTATION_KEYS


def test_an_image_view_lists_the_annotations_that_are_not_deleted_by_number(repository, catalog):
    task = tiny_task("img_a")
    draw(task, 50, 50, 100, 100)
    gone = draw(task, 150, 50, 200, 100)
    draw(task, 10, 10, 20, 20)
    repository.save(task)
    task.delete_annotation(gone.annotation_id, 1, "pai", at(1))

    view = image_view(task, catalog)

    assert [annotation["annotation_id"] for annotation in view["annotations"]] == [1, 3]       # v1: deleted left out
    assert all(annotation["deleted"] is False for annotation in view["annotations"])


def test_an_image_without_boxes_has_an_empty_list_of_boxes(catalog):
    view = image_view(tiny_task("img_b"), catalog)
    assert view["boxes"] == [] and view["annotations"] == []
    assert image_view(tiny_task("img_a", has_boxes=False), catalog)["boxes"] == []     # a project without boxes


def test_the_view_of_an_image_that_is_shrunk_shows_the_scale_of_its_display_image(catalog):
    task = tiny_task("img_a")
    task.width, task.height = 5472, 3648                           # a 20-megapixel picture: shown at 4096 across
    assert image_view(task, catalog)["display_scale"] == pytest.approx(4096 / 5472)


def test_the_views_of_the_experts_work_are_json(repository, catalog):
    task = tiny_task("img_a")
    annotation = draw(task, 50, 50, 100, 100)
    task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))
    repository.save(task)
    for view in (label_view(catalog.get(1), 2), annotation_view(annotation, "img_a", catalog),
                 box_view(task.box_states()[0]), image_view(task, catalog)):
        assert json.loads(json.dumps(view)) == view

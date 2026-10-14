"""Tests for annotator.infrastructure.queries: what the screens read, straight from the database.

The queries answer the screens' questions (how far a project has got, which image comes next,
which labels to offer first, the picture of a mask, the admin's list of projects) with one SELECT
each, and change nothing. Each test makes its data the way the program does, through the
repositories (``persistence_support.py``), and then asks the question. The last test reads the
plans PostgreSQL makes for the counts (``EXPLAIN``), to keep them at one pass over each table.

Most tests are v1's, with the same names and assertions:

* progress, from ``test_boxes.py``::

      progress_counts
      progress_counts_a_box_once_however_it_was_resolved
      progress_counts_done_images_and_not_the_others
      progress_in_a_project_without_boxes

* the review list, from ``test_images.py``: ``review_list_is_newest_first``, where ``done_at`` is now
  in the JSON time format (``2026-10-11T09:00:02.000+00:00``) and no longer the text SQLite kept;
* the label picker's order::

      list_labels_most_recently_used_first_then_newest            test_labels.py
      unused_labels_are_listed_newest_first                       test_labels.py
      a_soft_deleted_annotation_still_counts_as_a_use             test_labels.py
      saving_an_annotation_moves_its_label_to_the_top_of_the_picker   test_annotations.py

* ``the_mask_of_a_deleted_annotation_is_still_there``, from ``test_api.py``.

What changed: v1 wrote rows by hand or called ``set_status``, which skipped every rule; here an
image is finished with ``finish``, so its boxes are resolved first, and a moment is ``at(seconds)``
after 09:00:00 UTC instead of a reading of a fake clock. v1's
``progress_looks_only_at_the_registered_images`` is not ported: a box is now stored with its image,
so there is no box of an unregistered image to leave out.

New here: v1 had one project per server, and this database has many, so a box id is unique only in
its project. ``boxes_with_the_same_ids_in_another_project_are_not_counted`` makes two projects from
one dataset and checks that what is done to a box in one of them never counts for the box with the
same id in the other.
"""

from contextlib import contextmanager

import numpy as np
import pytest
from sqlalchemy import event

import annotator.infrastructure.queries as sql_queries
from annotator.application import views
from annotator.domain.errors import UnknownAnnotation
from annotator.domain.geometry import BBox
from annotator.domain.masks import Mask
from annotator.domain.queue import QueueEntry, work_queue
from annotator.infrastructure.png_codec import decode_mask_png
from annotator.infrastructure.queries import SqlQueries

from domain_support import FILES, at, draw
from persistence_support import (  # noqa: F401  (queries and unit_of_work are pytest fixtures)
    TINY_QUEUE_ORDER,
    add_labels,
    count_statements,
    engine_in_time_zone,
    queries,
    seed_plain,
    seed_tiny,
    unit_of_work,
)


def json_time(seconds):
    """The moment ``at(seconds)`` as the JSON answers write it: UTC, with milliseconds."""
    return at(seconds).isoformat(timespec="milliseconds")


@pytest.fixture
def tiny(unit_of_work):
    """The tiny project, committed: three images, three boxes, no labels yet."""
    with unit_of_work() as uow:
        project = seed_tiny(uow)
        uow.commit()
    return project


@pytest.fixture
def carie(tiny, unit_of_work):
    """The tiny project's one label, "Cárie" (number 1, which ``draw`` uses), committed."""
    with unit_of_work() as uow:
        (label,) = add_labels(uow, tiny, "Cárie")
        uow.commit()
    return label


@pytest.fixture
def plain(unit_of_work):
    """The plain project, committed: the same three images, no boxes and no queue file."""
    with unit_of_work() as uow:
        project = seed_plain(uow)
        uow.commit()
    return project


@pytest.fixture
def twin(tiny, unit_of_work):
    """The project "twin", committed after tiny: made from a copy of tiny's dataset, so its boxes have tiny's ids."""
    with unit_of_work() as uow:
        project = seed_tiny(uow, "twin")
        uow.commit()
    return project


@pytest.fixture
def changing(unit_of_work):
    """``with changing(project, key) as task:``, the image's task; saved and committed after the block."""

    @contextmanager
    def change(project, key):
        with unit_of_work() as uow:
            task = uow.images.get(project.project_id, key, has_boxes=project.has_boxes)
            yield task
            uow.images.save(task)
            uow.commit()

    return change


def resolve_and_finish(task, now):
    """Flag every box of the image as wrong, then finish it: a quick way to a done image."""
    for box in task.boxes:
        task.decide_box(box.box_id, "wrong_box", None, "pai", now)
    task.finish("pai", now)


# --------------------------------------------------------------------------- progress


def test_progress_counts(queries, tiny, carie, changing):
    assert queries.progress(tiny.project_id) == {
        "images_total": 3, "images_done": 0, "boxes_total": 3, "boxes_resolved": 0}

    with changing(tiny, "img_a") as task:
        draw(task, 60, 60, 80, 80)                                    # links img_a_b00
    assert queries.progress(tiny.project_id)["boxes_resolved"] == 1

    with changing(tiny, "img_a") as task:
        task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))
        task.finish("pai", at(2))
    assert queries.progress(tiny.project_id) == {
        "images_total": 3, "images_done": 1, "boxes_total": 3, "boxes_resolved": 2}

    with changing(tiny, "img_a") as task:
        task.decide_box("img_a_b01", "cleared", None, "pai", at(3))
    assert queries.progress(tiny.project_id)["boxes_resolved"] == 1   # back to one


def test_progress_counts_a_box_once_however_it_was_resolved(queries, tiny, carie, changing):
    with changing(tiny, "img_a") as task:
        draw(task, 60, 60, 80, 80)                                    # an annotation ...
        draw(task, 65, 65, 85, 85)                                    # ... and another ...
        task.decide_box("img_a_b00", "wrong_box", None, "pai", at(1))  # ... and a flag
    assert queries.progress(tiny.project_id)["boxes_resolved"] == 1


def test_progress_does_not_count_a_box_whose_annotation_was_deleted(queries, tiny, carie, changing):
    with changing(tiny, "img_a") as task:
        annotation = draw(task, 60, 60, 80, 80)
    with changing(tiny, "img_a") as task:
        task.delete_annotation(annotation.annotation_id, 1, "pai", at(1))
    assert queries.progress(tiny.project_id)["boxes_resolved"] == 0


def test_progress_counts_done_images_and_not_the_others(queries, tiny, changing):
    with changing(tiny, "img_a") as task:
        resolve_and_finish(task, at(1))
    with changing(tiny, "img_b") as task:
        task.skip("pai", at(2))
    with changing(tiny, "img_c") as task:
        task.open("pai", at(3))
    assert queries.progress(tiny.project_id)["images_done"] == 1


def test_progress_in_a_project_without_boxes(queries, tiny, plain):
    # (The tiny project beside it has boxes, and none of them is counted here.)
    assert queries.progress(plain.project_id) == {
        "images_total": 3, "images_done": 0, "boxes_total": 0, "boxes_resolved": 0}


# --------------------------------------------------------------------------- the queue and the review list


def test_work_queue_is_one_select_in_the_domain_order(db, queries, unit_of_work, tiny, changing):
    # The queue puts img_c first, then img_a, then img_b. img_a is skipped, then img_c is too: both
    # go behind img_b, the one skipped longest ago first.
    with changing(tiny, "img_a") as task:
        task.skip("pai", at(1))
    with changing(tiny, "img_c") as task:
        task.skip("pai", at(2))

    with count_statements(db) as statements:
        queue = queries.work_queue(tiny.project_id)

    assert queue == ["img_b", "img_a", "img_c"]
    assert len(statements) == 1 and statements[0].lstrip().upper().startswith("SELECT"), statements
    # The order is the domain's rule, applied to what is stored.
    with unit_of_work() as uow:
        tasks = [uow.images.get(tiny.project_id, key, has_boxes=True) for key in FILES]
    assert queue == work_queue(QueueEntry(t.key, t.status, t.queue_rank, t.skipped_at) for t in tasks)

    with changing(tiny, "img_b") as task:                            # done: out of the queue
        resolve_and_finish(task, at(3))
    with changing(tiny, "img_c") as task:                            # opened again: back in its place
        task.open("pai", at(4))
    assert queries.work_queue(tiny.project_id) == ["img_c", "img_a"]


def test_review_list_is_newest_first(queries, tiny, changing):
    assert queries.review_list(tiny.project_id) == []
    with changing(tiny, "img_a") as task:
        resolve_and_finish(task, at(1))
    with changing(tiny, "img_c") as task:
        resolve_and_finish(task, at(2))
    with changing(tiny, "img_b") as task:
        task.open("pai", at(3))                                      # not done: not listed

    assert queries.review_list(tiny.project_id) == [
        {"image_id": "img_c", "done_at": json_time(2)},              # "2026-10-11T09:00:02.000+00:00"
        {"image_id": "img_a", "done_at": json_time(1)}]


def test_json_times_are_utc_whatever_the_time_zone_of_the_connection(database_url, tiny, changing):
    with changing(tiny, "img_b") as task:                           # no boxes: it can be finished
        task.finish("pai", at(2.5))
    with engine_in_time_zone(database_url, "America/Sao_Paulo") as elsewhere:
        answers = SqlQueries(elsewhere)
        assert answers.review_list(tiny.project_id) == [
            {"image_id": "img_b", "done_at": "2026-10-11T09:00:02.500+00:00"}]
        (summary,) = answers.project_summaries()
    assert (summary["created_at"], summary["last_activity"]) == (
        "2026-10-11T09:00:00.000+00:00", "2026-10-11T09:00:02.500+00:00")


def test_the_queries_write_their_times_with_the_one_function_of_the_views():
    # The JSON time format is written in one place, application.views.format_time, and the queries use it.
    # A private copy in the queries could drift from the one the fakes and the use cases use, and the
    # screens would then see two formats.
    assert sql_queries.format_time is views.format_time
    assert not hasattr(sql_queries, "_json_time")


# --------------------------------------------------------------------------- the label picker


def test_list_labels_most_recently_used_first_then_newest(queries, unit_of_work, tiny, changing):
    with unit_of_work() as uow:
        alfa, bravo, charlie, _ = add_labels(uow, tiny, "alfa", "bravo", "charlie", "delta")
        uow.commit()
    hour = 3600
    with changing(tiny, "img_b") as task:
        draw(task, 10, 10, 20, 20, label_id=charlie.label_id, now=at(hour))       # 10:00
        draw(task, 30, 10, 40, 20, label_id=alfa.label_id, now=at(0))             # 09:00
        draw(task, 50, 10, 60, 20, label_id=alfa.label_id, now=at(-hour))         # 08:00: older, changes nothing
        draw(task, 70, 10, 80, 20, label_id=bravo.label_id, now=at(0))            # the same moment as alfa

    listed = queries.label_listing(tiny.project_id)
    # charlie was used last; alfa and bravo tie, and bravo was created later; delta is unused.
    assert [label["name"] for label in listed] == ["charlie", "bravo", "alfa", "delta"]
    assert [label["n_uses"] for label in listed] == [1, 1, 2, 0]
    assert listed[0] == {"label_id": charlie.label_id, "name": "charlie", "color": charlie.color, "n_uses": 1}


def test_unused_labels_are_listed_newest_first(queries, unit_of_work, tiny):
    with unit_of_work() as uow:
        add_labels(uow, tiny, "alfa", "bravo", "charlie")
        uow.commit()
    assert [label["name"] for label in queries.label_listing(tiny.project_id)] == ["charlie", "bravo", "alfa"]


def test_a_soft_deleted_annotation_still_counts_as_a_use(queries, unit_of_work, tiny, changing):
    # n_uses == 0 is exactly "the label can be deleted", and a soft-deleted annotation keeps its
    # label, so it is counted.
    with unit_of_work() as uow:
        (caries,) = add_labels(uow, tiny, "caries")
        uow.commit()
    with changing(tiny, "img_b") as task:
        annotation = draw(task, 10, 10, 20, 20, label_id=caries.label_id)
    with changing(tiny, "img_b") as task:
        task.delete_annotation(annotation.annotation_id, 1, "pai", at(1))
    assert queries.label_listing(tiny.project_id)[0]["n_uses"] == 1


def test_saving_an_annotation_moves_its_label_to_the_top_of_the_picker(queries, unit_of_work, tiny, changing):
    with unit_of_work() as uow:
        carie, other = add_labels(uow, tiny, "Cárie", "Restauração")
        uow.commit()
    with changing(tiny, "img_a") as task:
        first = draw(task, 60, 60, 80, 80, label_id=carie.label_id, now=at(0))
        draw(task, 110, 60, 140, 90, label_id=other.label_id, now=at(1))
    assert [label["name"] for label in queries.label_listing(tiny.project_id)] == ["Restauração", "Cárie"]

    with changing(tiny, "img_a") as task:
        task.update_annotation(first.annotation_id, 1, "pai", at(2), unsure=True)
    assert [label["name"] for label in queries.label_listing(tiny.project_id)] == ["Cárie", "Restauração"]


# --------------------------------------------------------------------------- masks


def test_mask_png_is_the_current_version(queries, tiny, carie, changing):
    with changing(tiny, "img_a") as task:
        first = draw(task, 60, 60, 80, 80)
    png, bbox = queries.mask_png(tiny.project_id, first.annotation_id)
    assert bbox == BBox(60, 60, 80, 80)
    assert np.array_equal(decode_mask_png(png), np.ones((20, 20), dtype=bool))

    ring = np.ones((10, 10), dtype=bool)
    ring[3:7, 3:7] = False
    with changing(tiny, "img_a") as task:
        task.update_annotation(first.annotation_id, 1, "pai", at(1), mask=Mask(ring, BBox(62, 62, 72, 72)))
    png, bbox = queries.mask_png(tiny.project_id, first.annotation_id)
    assert bbox == BBox(62, 62, 72, 72) and np.array_equal(decode_mask_png(png), ring)

    with changing(tiny, "img_a") as task:                           # a change that keeps the drawing
        task.update_annotation(first.annotation_id, 2, "pai", at(2), unsure=True)
    assert queries.mask_png(tiny.project_id, first.annotation_id) == (png, bbox)


def test_the_mask_of_a_deleted_annotation_is_still_there(queries, tiny, carie, changing):
    with changing(tiny, "img_a") as task:
        annotation = draw(task, 60, 60, 80, 80)
    with changing(tiny, "img_a") as task:
        task.delete_annotation(annotation.annotation_id, 1, "pai", at(1))

    png, bbox = queries.mask_png(tiny.project_id, annotation.annotation_id)
    assert bbox == BBox(60, 60, 80, 80)
    assert np.array_equal(decode_mask_png(png), np.ones((20, 20), dtype=bool))


def test_mask_png_of_an_unknown_annotation(queries, tiny, carie, plain, changing):
    with changing(tiny, "img_a") as task:
        annotation = draw(task, 60, 60, 80, 80)

    with pytest.raises(UnknownAnnotation):
        queries.mask_png(tiny.project_id, 999)
    with pytest.raises(UnknownAnnotation):                          # it is tiny's, not plain's
        queries.mask_png(plain.project_id, annotation.annotation_id)


# --------------------------------------------------------------------------- the admin's list of projects


def test_project_summaries_count_and_say_when_a_project_can_be_deleted(queries, unit_of_work, changing):
    with unit_of_work() as uow:
        tiny, plain = seed_tiny(uow), seed_plain(uow)
        add_labels(uow, tiny, "Cárie")
        (plain_label,) = add_labels(uow, plain, "Cárie")
        uow.commit()

    def summary(name):
        return next(item for item in queries.project_summaries() if item["name"] == name)

    # Nothing done yet: either can be deleted, and nobody has worked on them.
    assert [(s["name"], s["can_delete"], s["last_activity"]) for s in queries.project_summaries()] == [
        ("plain", True, None), ("tiny", True, None)]

    with changing(tiny, "img_c") as task:                                     # a verdict is work
        task.decide_box("img_c_b00", "wrong_box", None, "pai", at(1))
    assert (summary("tiny")["can_delete"], summary("tiny")["annotations"]) == (False, 0)
    assert summary("tiny")["last_activity"] == json_time(1)

    with changing(plain, "img_a") as task:                                    # so is a deleted annotation
        gone = draw(task, 10, 10, 20, 20, label_id=plain_label.label_id, now=at(2))
    with changing(plain, "img_a") as task:
        task.delete_annotation(gone.annotation_id, 1, "pai", at(3))
    assert (summary("plain")["can_delete"], summary("plain")["annotations"]) == (False, 0)

    with changing(tiny, "img_a") as task:
        task.open("pai", at(4))
        draw(task, 60, 60, 80, 80, now=at(5))                                 # resolves img_a_b00
    with changing(tiny, "img_c") as task:
        task.finish("pai", at(6))                                             # its box is flagged
    with unit_of_work() as uow:
        uow.images.set_file_missing(tiny.project_id, ["img_b"])
        archived = uow.lock_project("plain")
        archived.archive()
        uow.projects.save(archived)
        uow.commit()

    assert queries.project_summaries() == [
        {"name": "plain", "archived": True, "created_at": json_time(0),
         "images_dir": "plain/images", "boxes_file": None, "queue_file": None,
         "queue_order": [], "groups": [],
         "images_total": 3, "images_done": 0, "images_missing": 0, "boxes_total": 0, "boxes_resolved": 0,
         "annotations": 0, "last_activity": json_time(3), "can_delete": False},
        {"name": "tiny", "archived": False, "created_at": json_time(0),
         "images_dir": "tiny/images", "boxes_file": "tiny/boxes.json", "queue_file": "tiny/splits.json",
         "queue_order": list(TINY_QUEUE_ORDER), "groups": ["test", "test_expert_priority", "train"],
         "images_total": 3, "images_done": 1, "images_missing": 1, "boxes_total": 3, "boxes_resolved": 2,
         "annotations": 1, "last_activity": json_time(6), "can_delete": False},
    ]


# --------------------------------------------------------------------------- a box id is unique in its project only


def test_boxes_with_the_same_ids_in_another_project_are_not_counted(queries, tiny, carie, twin, changing):
    # tiny and twin both have img_a_b00, img_a_b01 and img_c_b00. Both counts (progress and the admin's list) are read
    # from _boxes(), which must match a link and a verdict to their box by the project *and* the id: in the join of
    # the live links, in the join of the latest verdicts, and in the DISTINCT ON that picks each box's latest verdict.
    # Without the project in any one of the three, what is done to a box in one project shows in the other.
    with changing(tiny, "img_a") as task:
        draw(task, 60, 60, 80, 80)                                          # tiny: img_a_b00 linked
        task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))        # tiny: img_a_b01 flagged
    with changing(tiny, "img_c") as task:
        task.decide_box("img_c_b00", "wrong_box", None, "pai", at(2))
        task.decide_box("img_c_b00", "cleared", None, "pai", at(3))          # tiny: img_c_b00 back to open

    assert queries.progress(tiny.project_id)["boxes_resolved"] == 2
    assert queries.progress(twin.project_id)["boxes_resolved"] == 0           # twin has seen none of it
    by_name = {summary["name"]: summary for summary in queries.project_summaries()}
    assert (by_name["tiny"]["boxes_resolved"], by_name["twin"]["boxes_resolved"]) == (2, 0)

    # And the other way round: a flag in the twin does not resolve tiny's box that is still open...
    with changing(twin, "img_c") as task:
        task.decide_box("img_c_b00", "wrong_box", None, "pai", at(4))
    assert queries.progress(tiny.project_id)["boxes_resolved"] == 2
    assert queries.progress(twin.project_id)["boxes_resolved"] == 1
    # ...and a later verdict in the twin does not undo tiny's flag on the box with the same id.
    with changing(twin, "img_a") as task:
        task.decide_box("img_a_b01", "cleared", None, "pai", at(5))
    assert queries.progress(tiny.project_id)["boxes_resolved"] == 2
    by_name = {summary["name"]: summary for summary in queries.project_summaries()}
    assert (by_name["tiny"]["boxes_resolved"], by_name["twin"]["boxes_resolved"]) == (2, 1)


# --------------------------------------------------------------------------- how the counts are read


def plans_of(engine, ask):
    """The plans PostgreSQL makes for the statements that ``ask()`` sends: an EXPLAIN of each one.

    The statements are caught as they are sent, with their parameters, and explained afterwards
    (plain ``EXPLAIN``, which plans a statement without running it). Each plan is a tree of nodes, as
    ``EXPLAIN (FORMAT JSON)`` gives it: a dict with ``"Node Type"``, ``"Plans"`` (its children) and
    more.
    """
    sent = []

    def note(connection, cursor, statement, parameters, context, executemany):
        sent.append((statement, parameters))

    event.listen(engine, "before_cursor_execute", note)
    try:
        ask()
    finally:
        event.remove(engine, "before_cursor_execute", note)
    with engine.connect() as connection:
        explained = [connection.exec_driver_sql("EXPLAIN (FORMAT JSON) " + statement, parameters).scalar_one()
                     for statement, parameters in sent]
    return [plan[0]["Plan"] for plan in explained]


def nodes(plan):
    """Every node of a plan, the top one first."""
    yield plan
    for child in plan.get("Plans", []):
        yield from nodes(child)


def test_progress_and_summaries_read_the_verdicts_once_not_once_per_box(db, queries, tiny, carie, changing):
    # "Is the latest verdict on this box wrong_box?" asked box by box is a subquery that PostgreSQL
    # runs once for every box (a SubPlan), each time reading the verdicts again: the time then grows
    # with boxes times verdicts, as the expert works, and on the page that every image transition
    # loads. Joined, every table is read in one pass. A plan has no SubPlan when nothing in it runs
    # once per row; the verdicts are read once by progress, and twice by the summaries (the latest
    # verdicts, and the count and the time of all of them).
    with changing(tiny, "img_a") as task:
        draw(task, 60, 60, 80, 80)                                            # a box with a link,
        task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))         # one flagged,
    with changing(tiny, "img_c") as task:
        task.decide_box("img_c_b00", "wrong_box", None, "pai", at(2))         # one flagged, then not
        task.decide_box("img_c_b00", "cleared", None, "pai", at(3))

    found = {}
    for name, ask in (("progress", lambda: queries.progress(tiny.project_id)),
                      ("project_summaries", queries.project_summaries)):
        (plan,) = plans_of(db, ask)
        run_per_row = [node["Subplan Name"] for node in nodes(plan)
                       if node.get("Parent Relationship") == "SubPlan"]
        reads_of_the_verdicts = sum(node.get("Relation Name") == "box_decisions" for node in nodes(plan))
        found[name] = (run_per_row, reads_of_the_verdicts)

    assert found == {"progress": ([], 1), "project_summaries": ([], 2)}

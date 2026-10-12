"""Tests for annotator.infrastructure.repositories: the aggregates, saved in PostgreSQL and loaded back.

A repository is the door between an aggregate and its tables: ``get`` builds the domain object from
rows, ``save`` writes what changed. These tests put objects through that door and check that they
come back the same, and that the rows written are the ones the schema promises (one mask per
drawing, a history row per version, verdicts only added). They need the test database: each test
starts from empty tables (the ``db`` fixture, through ``unit_of_work``).

The data is made the way the program makes it, with the domain's methods and the repositories, from
the tiny project of ``persistence_support.py``: three 300 x 200 images and three boxes,
``img_a_b00`` (50, 50, 100, 100) and ``img_a_b01`` (150, 50, 200, 100) on img_a and ``img_c_b00``
(10, 10, 40, 40) on img_c. The ``plain`` project has the same images and no boxes.

v1 had no repositories, so most tests are new. ``test_lookups`` carries v1's
``a_soft_deleted_annotation_still_counts_as_a_use`` for ``count_label_uses``.

The tests are grouped by what they check: round trips of the three aggregates, masks and decisions,
lookups and the walls between projects, the bulk writes, and the adapters against their ports.
"""

import inspect
from datetime import timedelta

import numpy as np
import pytest
from sqlalchemy import func, select

from annotator.application.ports import (
    ImageTaskRepository,
    LabelCatalogRepository,
    NewBox,
    NewImage,
    ProjectRepository,
    Queries,
    RegisteredImage,
    UnitOfWork,
)
from annotator.domain.boxes import BoxDecision
from annotator.domain.errors import (
    ProjectExists,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownProject,
)
from annotator.domain.geometry import BBox
from annotator.domain.labels import LabelCatalog
from annotator.domain.masks import Mask
from annotator.domain.projects import Project
from annotator.domain.queue import QueuePosition
from annotator.infrastructure.orm import AnnotationVersionRow, BoxDecisionRow, MaskRow
from annotator.infrastructure.png_codec import decode_mask_png
from annotator.infrastructure.queries import SqlQueries
from annotator.infrastructure.repositories import (
    SqlImageTaskRepository,
    SqlLabelCatalogRepository,
    SqlProjectRepository,
)
from annotator.infrastructure.unit_of_work import SqlUnitOfWork, unit_of_work_factory

from domain_support import BOXES, CARIE, NOW, RESTAURACAO, at, draw, draw_mask, rectangle, work_of
from persistence_support import (  # noqa: F401  (unit_of_work is a pytest fixture)
    SPLITS,
    TINY_QUEUE_ORDER,
    add_labels,
    count_statements,
    engine_in_time_zone,
    seed_plain,
    seed_tiny,
    unit_of_work,
)


def ring(size):
    """A square drawing of ``size`` pixels with a hole in it: a mask that is not a plain rectangle."""
    pixels = np.ones((size, size), dtype=bool)
    pixels[3:-3, 3:-3] = False
    return pixels


def rows(engine, statement):
    """Every row a SELECT gives, read on a connection of its own: what is committed."""
    with engine.connect() as connection:
        return connection.execute(statement).all()


def version_masks(engine, annotation_id):
    """``[(version, mask_id), ...]`` of an annotation's history, oldest first."""
    return [tuple(row) for row in rows(engine, select(AnnotationVersionRow.version, AnnotationVersionRow.mask_id)
                                       .where(AnnotationVersionRow.annotation_id == annotation_id)
                                       .order_by(AnnotationVersionRow.version))]


def mask_count(engine):
    """How many rows the ``masks`` table has."""
    return rows(engine, select(func.count()).select_from(MaskRow))[0][0]


# --------------------------------------------------------------------------- round trips


def test_a_project_round_trips(unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        uow.commit()
    assert isinstance(tiny.project_id, int)          # add numbers the very object it is given

    with unit_of_work() as uow:
        loaded = uow.projects.get("tiny")
        assert loaded == tiny                        # every field, the moment of creation included
        assert loaded.queue_order == TINY_QUEUE_ORDER and loaded.queue_groups == SPLITS
        # add also made the project's (empty) label catalogue.
        assert uow.labels.get(tiny.project_id) == LabelCatalog(tiny.project_id, [], 0)

        loaded.change_queue_order(["train", "test"])
        loaded.replace_queue_groups({"train": ["img_b"], "test": ["img_a", "img_c"]})
        loaded.archive()
        uow.projects.save(loaded)
        uow.projects.add(Project.new("alpha", "alpha/images", None, None, (), {}, at(1)))
        uow.projects.add(Project.new("Zeta", "zeta/images", None, None, (), {}, at(2)))
        uow.commit()

    with unit_of_work() as uow:
        assert uow.projects.get("tiny") == loaded
        # By name, comparing the characters' codes as Python's sorted does (v1's order): capitals first.
        assert [p.name for p in uow.projects.list(include_archived=True)] == ["Zeta", "alpha", "tiny"]
        assert [p.name for p in uow.projects.list(include_archived=False)] == ["Zeta", "alpha"]
        uow.projects.delete(loaded)
        uow.commit()

    with unit_of_work() as uow:
        with pytest.raises(UnknownProject):
            uow.projects.get("tiny")
        assert [p.name for p in uow.projects.list(include_archived=True)] == ["Zeta", "alpha"]
        # Everything the project owned went with it.
        assert uow.images.registered(tiny.project_id) == {}
        with pytest.raises(LookupError):
            uow.labels.get(tiny.project_id)


def test_project_names_that_differ_only_in_case_clash(unit_of_work):
    with unit_of_work() as uow:
        uow.projects.add(Project.new("tiny", "tiny/images", None, None, (), {}, NOW))
        uow.commit()

    with unit_of_work() as uow:
        with pytest.raises(ProjectExists) as refused:
            uow.projects.add(Project.new("TINY", "other/images", None, None, (), {}, NOW))
        assert refused.value.name == "TINY"
        # The refused insert leaves the unit of work usable: it goes on, and its commit counts.
        uow.projects.add(Project.new("other", "other/images", None, None, (), {}, NOW))
        uow.commit()

    with unit_of_work() as uow:
        assert [p.name for p in uow.projects.list(include_archived=True)] == ["other", "tiny"]
        # Unique ignoring case, but looked up by the exact name (plan decision 2).
        with pytest.raises(UnknownProject):
            uow.projects.get("TINY")


def test_a_label_catalog_round_trips(unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        catalog = uow.labels.get(tiny.project_id)
        carie = catalog.create("Cárie", "pai", at(1))
        restauracao = catalog.create("Restauração", "filho", at(2))
        uow.labels.save(catalog)
        uow.commit()

    with unit_of_work() as uow:
        catalog = uow.labels.get(tiny.project_id)
        assert catalog == LabelCatalog(tiny.project_id, [carie, restauracao], 2)
        catalog.rename(carie.label_id, "Cárie oclusal")
        catalog.delete(restauracao.label_id, uses=0)
        uow.labels.save(catalog)
        uow.commit()

    with unit_of_work() as uow:
        catalog = uow.labels.get(tiny.project_id)
        (only,) = catalog.labels
        assert (only.label_id, only.name, only.norm_name, only.renamed_from) == (
            1, "Cárie oclusal", "carie oclusal", ["Cárie"])
        assert (only.color, only.created_by, only.created_at) == (carie.color, "pai", at(1))
        assert catalog.labels_created == 2
        # A new unit of work, and the next label still gets the next number: numbers aren't reused.
        assert catalog.create("Fratura", "pai", at(3)).label_id == 3
        uow.labels.save(catalog)
        uow.commit()

    with unit_of_work() as uow:
        assert [label.label_id for label in uow.labels.get(tiny.project_id).labels] == [1, 3]


def test_an_image_task_round_trips(db, unit_of_work):
    drawing = Mask(ring(10), BBox(60, 60, 70, 70))           # 10 x 10, inside img_a_b00
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        add_labels(uow, tiny, "Cárie")
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        assert (task.status, task.annotations, task.boxes) == ("todo", [], BOXES["img_a"])
        task.open("pai", at(1))
        task.add_time(30)
        annotation = draw_mask(task, drawing, client_uuid="a1", now=at(2))
        uow.images.save(task)
        uow.commit()
    # What saving promises (FakeRepository says the same): numbers given, the notes cleared.
    assert isinstance(annotation.annotation_id, int) and isinstance(annotation.mask_id, int)
    assert annotation.pending_versions == [] and task.pending_decisions == []

    with unit_of_work() as uow:
        loaded = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
    assert work_of(loaded) == work_of(task) == ("in_progress", "pai", at(1), None, None)
    assert (loaded.key, loaded.file_name, loaded.width, loaded.height) == ("img_a", "img_a.png", 300, 200)
    assert (loaded.queue_group, loaded.queue_rank, loaded.file_missing) == ("test", 1, False)
    assert loaded.active_seconds == 30.0 and loaded.boxes == BOXES["img_a"]

    (stored,) = loaded.annotations
    assert stored == annotation                              # every field
    assert (stored.version, stored.linked_boxes, stored.source) == (1, ("img_a_b00",), "box")
    assert (stored.bbox, stored.area) == (drawing.bbox, drawing.area) == (BBox(60, 60, 70, 70), 84)

    (history,) = rows(db, select(AnnotationVersionRow))
    assert (history.annotation_id, history.version, history.label_id, history.unsure, history.deleted,
            history.mask_id, history.linked_boxes, history.annotator, history.saved_at,
            history.active_seconds, history.stroke_count) == (
        stored.annotation_id, 1, CARIE, False, False, stored.mask_id, ["img_a_b00"], "pai", at(2), 12.0, 3)
    (mask,) = rows(db, select(MaskRow))
    assert (mask.mask_id, mask.project_id, mask.x0, mask.y0, mask.x1, mask.y1, mask.area) == (
        stored.mask_id, tiny.project_id, 60, 60, 70, 70, 84)
    assert np.array_equal(decode_mask_png(mask.png), drawing.pixels)


def test_times_come_back_in_utc_whatever_the_time_zone_of_the_connection(database_url, unit_of_work):
    # The domain works in UTC. A server set up with another time zone gives every time back in that
    # zone: the same moment, written another way, which a JSON answer would then show as "-03:00".
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        add_labels(uow, tiny, "Cárie", now=at(1))
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        task.open("pai", at(2))
        draw(task, 60, 60, 80, 80, now=at(3))
        task.decide_box("img_a_b01", "wrong_box", None, "pai", at(4))
        uow.images.save(task)
        uow.commit()

    with engine_in_time_zone(database_url, "America/Sao_Paulo") as elsewhere:
        with unit_of_work_factory(elsewhere)() as uow:
            project = uow.projects.get("tiny")
            (label,) = uow.labels.get(project.project_id).labels
            task = uow.images.get(project.project_id, "img_a", has_boxes=True)
    (annotation,) = task.annotations
    moments = [project.created_at, label.created_at, task.opened_at, annotation.created_at,
               annotation.updated_at, task.latest_decisions["img_a_b01"].decided_at]
    assert moments == [at(0), at(1), at(2), at(3), at(3), at(4)]             # the same moments ...
    assert [moment.utcoffset() for moment in moments] == [timedelta(0)] * 6    # ... told in UTC


# --------------------------------------------------------------------------- masks and decisions


def test_a_change_that_keeps_the_drawing_reuses_the_mask_row(db, unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        add_labels(uow, tiny, "Cárie", "Restauração")
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        first = draw(task, 60, 60, 80, 80)
        uow.images.save(task)
        uow.commit()

    with unit_of_work() as uow:
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        changed = task.update_annotation(first.annotation_id, 1, "pai", at(1), label_id=RESTAURACAO)
        uow.images.save(task)
        uow.commit()

    assert changed.mask_id == first.mask_id
    assert version_masks(db, first.annotation_id) == [(1, first.mask_id), (2, first.mask_id)]
    assert mask_count(db) == 1


def test_a_redraw_adds_a_mask_row_and_keeps_the_old_one(db, unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        add_labels(uow, tiny, "Cárie")
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        first = draw(task, 60, 60, 80, 80)
        uow.images.save(task)
        uow.commit()
    old_mask = first.mask_id

    with unit_of_work() as uow:
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        redrawn = task.update_annotation(first.annotation_id, 1, "pai", at(1), mask=rectangle(62, 62, 77, 77))
        uow.images.save(task)
        uow.commit()

    assert redrawn.mask_id not in (None, old_mask)
    assert version_masks(db, first.annotation_id) == [(1, old_mask), (2, redrawn.mask_id)]
    masks = {row.mask_id: row for row in rows(db, select(MaskRow))}
    assert set(masks) == {old_mask, redrawn.mask_id}
    assert np.array_equal(decode_mask_png(masks[old_mask].png), np.ones((20, 20), dtype=bool))
    assert np.array_equal(decode_mask_png(masks[redrawn.mask_id].png), np.ones((15, 15), dtype=bool))

    with unit_of_work() as uow:
        (loaded,) = uow.images.get(tiny.project_id, "img_a", has_boxes=True).annotations
    assert (loaded.mask_id, loaded.bbox, loaded.area, loaded.version) == (
        redrawn.mask_id, BBox(62, 62, 77, 77), 225, 2)


def test_versions_saved_together_each_point_at_the_mask_of_their_moment(db, unit_of_work):
    # One save can carry several versions of an annotation. A version that does not draw points at
    # the mask that is current at its place in the line: the stored one before a redraw, the new
    # one after it. (By then the annotation itself no longer says what the stored one was.)
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        add_labels(uow, tiny, "Cárie", "Restauração")
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        first = draw(task, 60, 60, 80, 80)
        uow.images.save(task)
        uow.commit()
    stored = first.mask_id

    with unit_of_work() as uow:
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        task.update_annotation(first.annotation_id, 1, "pai", at(1), label_id=RESTAURACAO)   # v2: keeps
        task.update_annotation(first.annotation_id, 2, "pai", at(2), mask=rectangle(62, 62, 77, 77))  # v3
        task.update_annotation(first.annotation_id, 3, "pai", at(3), unsure=True)            # v4: keeps
        second = draw(task, 150, 60, 170, 80, client_uuid="second")                          # a new one too
        uow.images.save(task)
        uow.commit()

    history = version_masks(db, first.annotation_id)
    redrawn = history[2][1]                                    # the mask that version 3 drew
    assert redrawn != stored
    assert history == [(1, stored), (2, stored), (3, redrawn), (4, redrawn)]
    with unit_of_work() as uow:
        loaded = {a.client_uuid: a for a in uow.images.get(tiny.project_id, "img_a", has_boxes=True).annotations}
    assert (loaded["drawing-1"].mask_id, loaded["drawing-1"].version) == (redrawn, 4)
    assert loaded["second"] == second and second.linked_boxes == ("img_a_b01",)
    assert mask_count(db) == 3


def test_decisions_are_appended_and_the_latest_counts_after_reload(db, unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        task.decide_box("img_a_b01", "wrong_box", "artefact", "pai", at(1))
        uow.images.save(task)
        uow.commit()
    assert task.pending_decisions == []

    with unit_of_work() as uow:
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        assert task.latest_decisions == {
            "img_a_b01": BoxDecision("img_a_b01", "wrong_box", "artefact", "pai", at(1))}
        task.decide_box("img_a_b01", "cleared", None, "filho", at(2))         # two verdicts on one box
        task.decide_box("img_a_b01", "wrong_box", "restoration", "pai", at(3))  # in one save
        task.decide_box("img_a_b00", "wrong_box", None, "pai", at(4))
        uow.images.save(task)
        uow.commit()

    with unit_of_work() as uow:
        loaded = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        other_image = uow.images.get(tiny.project_id, "img_c", has_boxes=True)
    assert loaded.latest_decisions == {
        "img_a_b01": BoxDecision("img_a_b01", "wrong_box", "restoration", "pai", at(3)),
        "img_a_b00": BoxDecision("img_a_b00", "wrong_box", None, "pai", at(4))}
    assert loaded.unresolved_boxes() == [] and other_image.latest_decisions == {}
    # Every verdict is a row of its own, in the order given; nothing was changed or removed.
    history = rows(db, select(BoxDecisionRow).order_by(BoxDecisionRow.decision_id))
    assert [(r.box_id, r.decision, r.reason, r.annotator, r.decided_at) for r in history] == [
        ("img_a_b01", "wrong_box", "artefact", "pai", at(1)),
        ("img_a_b01", "cleared", None, "filho", at(2)),
        ("img_a_b01", "wrong_box", "restoration", "pai", at(3)),
        ("img_a_b00", "wrong_box", None, "pai", at(4))]


# --------------------------------------------------------------------------- lookups, and the walls between projects


def test_lookups(unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        add_labels(uow, tiny, "Cárie", "Restauração")
        assert uow.images.project_has_work(tiny.project_id) is False
        task = uow.images.get(tiny.project_id, "img_c", has_boxes=True)
        kept = draw(task, 15, 15, 35, 35, client_uuid="kept")
        gone = draw(task, 100, 100, 120, 120, client_uuid="gone")
        uow.images.save(task)
        task.delete_annotation(gone.annotation_id, 1, "pai", at(1))
        uow.images.save(task)
        uow.commit()

    with unit_of_work() as uow:
        images, project_id = uow.images, tiny.project_id
        assert images.image_of_annotation(project_id, kept.annotation_id) == "img_c"
        assert images.image_of_annotation(project_id, gone.annotation_id) == "img_c"   # deleted: still there
        with pytest.raises(UnknownAnnotation):
            images.image_of_annotation(project_id, 999)
        assert images.image_of_box(project_id, "img_a_b01") == "img_a"
        with pytest.raises(UnknownBox):
            images.image_of_box(project_id, "img_b_b00")
        assert images.find_by_client_uuid(project_id, "kept") == ("img_c", kept.annotation_id)
        assert images.find_by_client_uuid(project_id, "gone") == ("img_c", gone.annotation_id)
        assert images.find_by_client_uuid(project_id, "never-saved") is None
        # v1: a_soft_deleted_annotation_still_counts_as_a_use. n_uses == 0 is exactly "the label
        # can be deleted", and a deleted annotation keeps its label, so it counts.
        assert images.count_label_uses(project_id, CARIE) == 2
        assert images.count_label_uses(project_id, RESTAURACAO) == 0
        assert images.project_has_work(project_id) is True


def test_a_box_decision_or_a_deleted_annotation_is_work(unit_of_work):
    # A project can be deleted only while it has neither annotations (deleted ones too) nor verdicts.
    with unit_of_work() as uow:
        tiny, plain = seed_tiny(uow), seed_plain(uow)
        (carie,) = add_labels(uow, plain, "Cárie")
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))
        uow.images.save(task)
        assert uow.images.project_has_work(tiny.project_id) is True           # a verdict only
        assert uow.images.project_has_work(plain.project_id) is False

        task = uow.images.get(plain.project_id, "img_b", has_boxes=False)
        annotation = draw(task, 10, 10, 20, 20, label_id=carie.label_id)
        uow.images.save(task)
        task.delete_annotation(annotation.annotation_id, 1, "pai", at(2))
        uow.images.save(task)
        assert uow.images.project_has_work(plain.project_id) is True          # a deleted annotation


def test_one_projects_ids_are_unknown_in_another(unit_of_work):
    # The schema keeps a row inside its project only where a key is two columns wide, so every
    # lookup says which project it means. Here the same numbers are asked for in the wrong one.
    with unit_of_work() as uow:
        tiny, plain = seed_tiny(uow), seed_plain(uow)
        add_labels(uow, tiny, "Cárie")
        add_labels(uow, plain, "Cárie")
        task = uow.images.get(tiny.project_id, "img_a", has_boxes=True)
        annotation = draw(task, 60, 60, 80, 80, client_uuid="a1")
        task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))
        uow.images.save(task)
        uow.commit()

    with unit_of_work() as uow:
        images, other = uow.images, plain.project_id
        with pytest.raises(UnknownAnnotation):
            images.image_of_annotation(other, annotation.annotation_id)
        with pytest.raises(UnknownBox):
            images.image_of_box(other, "img_a_b00")
        assert images.find_by_client_uuid(other, "a1") is None
        assert images.count_label_uses(other, CARIE) == 0
        assert images.project_has_work(other) is False
        same_key = images.get(other, "img_a", has_boxes=False)
        assert same_key.image_id != task.image_id
        assert (same_key.annotations, same_key.latest_decisions, same_key.boxes) == ([], {}, ())
        with pytest.raises(UnknownImage):
            images.get(other, "img_zz", has_boxes=False)
        # And the work is where it was put.
        assert images.image_of_annotation(tiny.project_id, annotation.annotation_id) == "img_a"


def test_registered_images_say_where_they_stand_and_whether_their_file_is_missing(unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        images, project_id = uow.images, tiny.project_id

        registered = images.registered(project_id)
        assert registered == {
            "img_c": RegisteredImage("img_c", "img_c.jpg", QueuePosition("test_expert_priority", 0), False),
            "img_a": RegisteredImage("img_a", "img_a.png", QueuePosition("test", 1), False),
            "img_b": RegisteredImage("img_b", "img_b.png", QueuePosition("train", 2), False)}
        assert list(registered) == ["img_c", "img_a", "img_b"]            # in the order of the queue

        def missing():
            return sorted(key for key, image in images.registered(project_id).items() if image.file_missing)

        # The set given is the whole answer: those are flagged, every other image is not.
        images.set_file_missing(project_id, ["img_b", "img_c"])
        assert missing() == ["img_b", "img_c"]
        images.set_file_missing(project_id, ["img_c"])                     # img_b's file came back
        assert missing() == ["img_c"]
        assert images.get(project_id, "img_c", has_boxes=True).file_missing is True
        images.set_file_missing(project_id, [])
        assert missing() == []
        # However many keys are named. (A statement can carry at most 65,535 values, so the keys go
        # as one list; and a folder that has gone away takes every file of the project with it.)
        images.set_file_missing(project_id, ["img_a", *(f"gone-{n:05d}" for n in range(70_000))])
        assert missing() == ["img_a"]

        with pytest.raises(UnknownImage):
            images.add_boxes(project_id, [NewBox("img_zz_b00", "img_zz", BBox(1, 1, 5, 5), 3)])


# --------------------------------------------------------------------------- the bulk writes


def big_project(uow, n=2000):
    """A project with no images yet, and ``n`` images to add to it, all unqueued."""
    project = uow.projects.add(Project.new("big", "big/images", None, None, (), {}, NOW))
    images = [NewImage(f"{i:06d}", f"{i:06d}.png", 640, 480, QueuePosition("unqueued", i)) for i in range(n)]
    return project, images


def test_adding_2000_images_takes_a_handful_of_statements(db, unit_of_work):
    # Creating a project of a few thousand images must not send a few thousand statements: the rows
    # go to the server together (one executemany), and the number of round trips stays small.
    with unit_of_work() as uow:
        project, images = big_project(uow)

        with count_statements(db) as statements:
            uow.images.add_images(project.project_id, images)

        assert len(statements) <= 5, statements
        registered = uow.images.registered(project.project_id)
        assert len(registered) == 2000
        assert registered["001999"] == RegisteredImage("001999", "001999.png", QueuePosition("unqueued", 1999), False)


def test_saving_queue_positions_is_bulk(db, unit_of_work):
    with unit_of_work() as uow:
        project, images = big_project(uow)
        uow.images.add_images(project.project_id, images)
        # The queue turned upside down: the last image first.
        positions = {image.key: QueuePosition("test", 1999 - image.position.rank) for image in images}

        with count_statements(db) as statements:
            uow.projects.save_queue_positions(project.project_id, positions)

        assert len(statements) <= 5, statements
        registered = uow.images.registered(project.project_id)
        assert {key: image.position for key, image in registered.items()} == positions
        assert list(registered)[:2] == ["001999", "001998"]


# --------------------------------------------------------------------------- the adapters and their ports


@pytest.mark.parametrize("port, adapter", [
    (ProjectRepository, SqlProjectRepository),
    (LabelCatalogRepository, SqlLabelCatalogRepository),
    (ImageTaskRepository, SqlImageTaskRepository),
    (UnitOfWork, SqlUnitOfWork),
    (Queries, SqlQueries),
], ids=lambda kind: kind.__name__)
def test_each_sql_class_has_every_method_of_its_port(port, adapter):
    # A Protocol is not checked while the program runs: a method missing from an adapter, or a
    # parameter with another name, would show up only when a use case calls it. So compare them.
    methods = {name: member for name, member in vars(port).items()
               if inspect.isfunction(member) and (not name.startswith("_") or name in ("__enter__", "__exit__"))}
    assert methods, f"{port.__name__} has no methods: is it the right class?"
    for name, method in methods.items():
        assert hasattr(adapter, name), f"{adapter.__name__} has no {name}"
        expected = [(p.name, p.kind) for p in inspect.signature(method).parameters.values()]
        found = [(p.name, p.kind) for p in inspect.signature(getattr(adapter, name)).parameters.values()]
        assert found == expected, f"{adapter.__name__}.{name}"

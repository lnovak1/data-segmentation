"""Tests for annotator.domain.images: the ImageTask aggregate, its annotations and their history.

These are v1's tests with the same names and the same assertions, rewritten for the new objects.
They come from four places: ``test_annotations.py`` (creating, versions, links, deleting),
``test_images.py`` (status and time), ``test_api.py`` (what opening, finishing and reviewing an
image promise) and, in ``test_domain_boxes.py``, the rules about boxes. What changed with the
objects, and why:

* v1 called functions with a connection and a project (``create_annotation(conn, cfg, ...)``) and
  got a ``dict`` back. The tests now call a method of an in-memory ``ImageTask`` and get the
  ``Annotation`` it holds (``annotation.version``, not ``annotation["version"]``). There is no
  database, no file and no clock: the moment is the ``now`` argument (``at(seconds)``).
* ``update_annotation`` returns the very annotation the task holds, changed. v1's
  ``{**first, "version": 2}`` compared the dict taken *before* a change with the one after;
  ``snapshot(annotation)`` makes that copy before the change.
* A new annotation has no number until the repository saves it, so a test that asks for one by
  number calls ``repository.save(task)`` first (``FakeRepository``, in ``domain_support.py``,
  says what that stands for; the tiny project's ``tiny_task`` and the other helpers are there too,
  shared with ``test_domain_boxes.py``).
* The mask *files* (``1_v1.png``, ``1_v2.png``) are gone. A version that draws carries
  ``new_mask`` (the repository will store it) and sets ``mask_id`` to ``None`` until then; a
  version that does not draw has ``new_mask is None`` and the annotation keeps its ``mask_id``.
  The history table's rows are ``AnnotationVersion`` objects (``repository.history(annotation)``).
* The drawing arrives as a ``Mask`` (``rectangle(x0, y0, x1, y1)``) and not as a PNG with an
  offset: turning a PNG into a mask is ``Mask.place`` and the codec, tested elsewhere.
* ``linked_boxes`` is a tuple, ``("img_a_b00",)``, where v1's was a list. The label's name and
  colour belong to the catalogue: the annotation has only ``label_id``.
* ``UnknownAnnotationError`` was a ``KeyError``; ``UnknownAnnotation`` is a ``LookupError``
  (Task 2).
* ``VersionConflictError`` is ``VersionConflict``, ``UnknownBoxError`` is ``UnknownBox``.

Not ported, because they were about a database, a file, a picture or the web layer and not about
a rule of one image (they move to where those now live): placing a drawing in the image and the
PNG tests (``Mask.place``, the codec); the repeated ``client_uuid`` and the unknown label or
image (use cases, which look across aggregates); listing and getting annotations, label names,
colours and the picker's order (queries); times written as text, transactions, locks, threads and
failed saves (the unit of work); and one project not seeing another's annotations.

The tiny project has three 300 x 200 images and three boxes (the max edges are not included):
``img_a_b00`` (50, 50, 100, 100) and ``img_a_b01`` (150, 50, 200, 100) on img_a, none on img_b,
and ``img_c_b00`` (10, 10, 40, 40) on img_c. ``tiny_task(has_boxes=False)`` is the same image in
the ``plain`` project, which has no boxes at all.

The tests are grouped by what they check: the objects themselves, creating, versions and masks,
effort, deleting, links, other ids and times, the status and time of an image, opening and
finishing, and the review of a finished image.
"""

import dataclasses

import numpy as np
import pytest

from annotator.domain.boxes import BoxDecision
from annotator.domain.errors import (
    UnknownAnnotation,
    UnknownBox,
    UnresolvedBoxes,
    VersionConflict,
)
from annotator.domain.geometry import BBox
from annotator.domain.images import (
    MAX_SECONDS_PER_CALL,
    STATUSES,
    Annotation,
    AnnotationVersion,
    ImageTask,
)
from annotator.domain.masks import Mask

from domain_support import (
    BOXES,
    CARIE,
    NOW,
    RESTAURACAO,
    at,
    draw,
    draw_mask,
    in_the_queue,
    rectangle,
    repository,  # noqa: F401  (a pytest fixture: the tests ask for it by its name)
    tiny_task,
    work_of,
)


def snapshot(annotation):
    """The annotation's fields as a dict, taken now, to compare with after a change.

    v1 handed out a new dict per call, and its tests compared ``{**first, "version": 2}`` with
    the dict after the change. The annotation is one live object here, so the copy is made before
    the change. ``pending_versions`` is left out: it is the history, looked at on its own.
    """
    return {field.name: getattr(annotation, field.name)
            for field in dataclasses.fields(annotation) if field.name != "pending_versions"}


# --------------------------------------------------------------------------- the objects


def test_the_constants_are_the_agreed_ones():
    assert STATUSES == ("todo", "in_progress", "done", "skipped")
    assert MAX_SECONDS_PER_CALL == 120


def test_an_image_task_knows_how_far_its_image_is_shrunk_to_be_shown():
    assert tiny_task().display_scale == 1.0
    large = dataclasses.replace(tiny_task(), width=5472, height=3648)
    assert large.display_scale == pytest.approx(4096 / 5472)


def test_a_task_made_without_the_optional_lists_gets_lists_of_its_own():
    optional = ("latest_decisions", "pending_decisions", "annotations")
    fields = {field.name: getattr(tiny_task(), field.name)
              for field in dataclasses.fields(ImageTask) if field.name not in optional}
    first, second = ImageTask(**fields), ImageTask(**fields)
    first.pending_decisions.append(BoxDecision("img_a_b00", "wrong_box", None, "pai", NOW))
    first.latest_decisions["img_a_b00"] = first.pending_decisions[0]
    assert second.pending_decisions == [] and second.latest_decisions == {}
    assert first.annotations is not second.annotations


def test_an_annotation_made_without_pending_versions_gets_a_list_of_its_own():
    fields = snapshot(draw(tiny_task(), 60, 60, 80, 80))
    first, second = Annotation(**fields), Annotation(**fields)
    assert first.pending_versions == [] and second.pending_versions == []
    assert first.pending_versions is not second.pending_versions


def test_the_boxes_are_kept_as_a_tuple_whatever_they_came_in():
    task = dataclasses.replace(tiny_task(), boxes=list(BOXES["img_a"]))
    assert task.boxes == BOXES["img_a"] and isinstance(task.boxes, tuple)


def test_a_version_is_a_value_that_cannot_be_changed():
    [version] = draw(tiny_task(), 60, 60, 80, 80).pending_versions
    assert isinstance(version, AnnotationVersion)
    with pytest.raises(dataclasses.FrozenInstanceError):
        version.label_id = RESTAURACAO                                  # type: ignore[misc]


@pytest.mark.parametrize("change, message", [
    ({"status": "finished"}, "unknown status 'finished'"),
    ({"status": None}, "unknown status None"),
    ({"boxes": BOXES["img_a"] + BOXES["img_a"][:1]}, "'img_a_b00' twice"),
    ({"has_boxes": False}, "no boxes"),
    ({"latest_decisions": {"img_c_b00": BoxDecision("img_c_b00", "wrong_box", None, "pai", NOW)}},
     "not a box of this image"),
    ({"latest_decisions": {"img_a_b00": BoxDecision("img_a_b01", "wrong_box", None, "pai", NOW)}},
     "is about the box 'img_a_b01'"),
])
def test_a_task_that_makes_no_sense_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(tiny_task(), **change)


def test_two_stored_annotations_cannot_have_the_same_number(repository):
    task = tiny_task()
    draw(task, 60, 60, 80, 80)
    draw(task, 110, 60, 140, 90)
    repository.save(task)
    task.annotations[1].annotation_id = task.annotations[0].annotation_id
    with pytest.raises(ValueError, match="two annotations"):
        dataclasses.replace(task)
    # An annotation that is not stored yet has no number, and any number of them can wait.
    task.annotations[1].annotation_id = None
    task.annotations[0].annotation_id = None
    assert len(dataclasses.replace(task).annotations) == 2


# --------------------------------------------------------------------------- creating


def test_create_links_box_and_writes_v1():
    task = tiny_task()
    annotation = draw(task, 60, 60, 80, 80)

    # v1 answered with a dict. The annotation is an object now, and it has no number until the
    # repository saves it; the label's name and colour belong to the catalogue.
    assert annotation.annotation_id is None
    assert (annotation.label_id, annotation.unsure, annotation.deleted, annotation.source,
            annotation.linked_boxes, annotation.bbox, annotation.area, annotation.version) == (
        CARIE, False, False, "box", ("img_a_b00",), BBox(60, 60, 80, 80), 400, 1)
    assert task.annotations == [annotation]
    # v1 wrote the file 1_v1.png. The first version carries the mask for the repository to store.
    [first] = annotation.pending_versions
    assert first.version == 1 and first.new_mask is not None
    assert (first.new_mask.bbox, first.new_mask.area) == (BBox(60, 60, 80, 80), 400)
    assert annotation.mask_id is None              # the repository gives it when it stores the mask
    assert task.unresolved_boxes() == ["img_a_b01"]     # b00 is resolved now


def test_create_stores_the_row_and_its_first_version():
    task = tiny_task()
    mask = rectangle(60, 60, 80, 80)
    annotation = draw_mask(task, mask, client_uuid="abc", unsure=True, annotator="filho",
                           active_seconds=12.5, stroke_count=3, now=at(7))

    assert (annotation.client_uuid, annotation.label_id, annotation.annotator, annotation.source,
            annotation.unsure, annotation.deleted, annotation.links_manual) == (
        "abc", CARIE, "filho", "box", True, False, False)
    assert (annotation.bbox, annotation.area) == (BBox(60, 60, 80, 80), 400)
    assert (annotation.active_seconds, annotation.stroke_count, annotation.version) == (12.5, 3, 1)
    assert annotation.linked_boxes == ("img_a_b00",)

    [first] = annotation.pending_versions
    assert (first.version, first.label_id, first.unsure, first.deleted, first.linked_boxes,
            first.annotator, first.active_seconds, first.stroke_count) == (
        1, CARIE, True, False, ("img_a_b00",), "filho", 12.5, 3)
    assert first.new_mask is mask             # the drawing itself, for the repository to keep
    assert annotation.mask_id is None and annotation.annotation_id is None
    assert first.saved_at == annotation.created_at == annotation.updated_at == at(7)


def test_outside_boxes_is_expert_added():
    # Between the two boxes of img_a (x = 50..99 and x = 150..199).
    task = tiny_task()
    annotation = draw(task, 110, 60, 140, 90)
    assert annotation.source == "expert_added" and annotation.linked_boxes == ()
    # Drawing something the boxes missed does not settle any box.
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]


def test_an_image_without_boxes_in_a_project_with_boxes_is_expert_added():
    annotation = draw(tiny_task("img_b"), 60, 60, 80, 80)
    assert annotation.source == "expert_added" and annotation.linked_boxes == ()


def test_project_without_boxes_has_no_source():
    # "box or expert_added" means nothing where there are no boxes.
    annotation = draw(tiny_task(has_boxes=False), 60, 60, 80, 80)
    assert annotation.source is None and annotation.linked_boxes == ()


def test_majority_box_wins():
    # One drawing in two parts, 70 pixels inside img_a_b00 (x = 50..99) and 30 inside img_a_b01
    # (x = 150..199); it is linked to the one that holds most of it.
    task = tiny_task()
    pixels = np.zeros((10, 103), dtype=bool)
    pixels[:, 0:7] = True                       # x = 60..66 : 70 pixels
    pixels[:, 100:103] = True                   # x = 160..162 : 30 pixels
    annotation = draw_mask(task, Mask(pixels, BBox(60, 60, 163, 70)))
    assert annotation.area == 100
    assert annotation.linked_boxes == ("img_a_b00",) and annotation.source == "box"
    assert task.unresolved_boxes() == ["img_a_b01"]

    pixels = np.zeros((10, 107), dtype=bool)
    pixels[:, 0:3] = True                       # x = 60..62 : 30 pixels
    pixels[:, 100:107] = True                   # x = 160..166 : 70 pixels
    other = draw_mask(task, Mask(pixels, BBox(60, 60, 167, 70)))
    assert other.linked_boxes == ("img_a_b01",)


@pytest.mark.parametrize("given, stored", [(True, True), (False, False), (1, True), (0, False)])
def test_the_unsure_flag_is_stored_as_a_plain_boolean(repository, given, stored):
    # v1 wrote int(bool(unsure)); the flag never leaves the aggregate as a 1 or a 0.
    task = tiny_task()
    annotation = draw(task, 60, 60, 80, 80, unsure=given)
    assert annotation.unsure is stored and annotation.pending_versions[0].unsure is stored
    repository.save(task)
    task.update_annotation(1, 1, "pai", at(1), unsure=not given)
    assert annotation.unsure is (not stored) and annotation.pending_versions[0].unsure is not stored
    task.update_annotation(1, 2, "pai", at(2), unsure=given)
    assert annotation.unsure is stored


@pytest.mark.parametrize("client_uuid", ["", "   ", None])
def test_a_blank_client_uuid_is_refused(client_uuid):
    # v1's create_annotation refused it: an empty id would make every such save "the same
    # drawing" as the one before.
    task = tiny_task()
    with pytest.raises(ValueError, match="client_uuid"):
        task.add_annotation(client_uuid=client_uuid, mask=rectangle(60, 60, 80, 80),
                            label_id=CARIE, unsure=False, annotator="pai", now=NOW,
                            active_seconds=1.0, stroke_count=1)
    assert task.annotations == []


# --------------------------------------------------------------------------- versions


def test_label_change_bumps_version_and_keeps_history(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    repository.save(task)
    before = snapshot(first)

    second = task.update_annotation(first.annotation_id, 1, "filho", at(1), label_id=RESTAURACAO)

    assert second is first                   # the task's own annotation, changed (v1: a new dict)
    assert snapshot(second) == {**before, "label_id": RESTAURACAO, "version": 2,
                                "updated_at": at(1)}
    versions = repository.history(first)
    assert [(v.version, v.label_id, v.annotator) for v in versions] == [
        (1, CARIE, "pai"), (2, RESTAURACAO, "filho")]
    assert versions[0].new_mask is not None                  # the drawing of version 1 is kept
    # The annotation is the author's; the versions say who saved each one.
    assert first.annotator == "pai"


def test_a_version_that_does_not_change_the_mask_reuses_the_mask_file(repository):
    # v1: "the file of a version is the one of the version before". There is no file now: a version
    # that does not draw has no new_mask, and the annotation keeps its mask_id.
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    repository.save(task)
    assert first.mask_id == 1                  # the repository stored the drawing as mask number 1

    task.update_annotation(1, 1, "pai", at(1), label_id=RESTAURACAO)           # v2
    task.update_annotation(1, 2, "pai", at(2), unsure=True)                    # v3
    assert [version.new_mask for version in first.pending_versions] == [None, None]
    assert first.mask_id == 1
    repository.save(task)
    assert first.mask_id == 1                               # the repository had no mask to store

    # A new drawing is attached to the version that drew it, not to the last one.
    task.update_annotation(1, 3, "pai", at(3), mask=rectangle(60, 60, 70, 70))          # v4
    [fourth] = first.pending_versions
    assert fourth.version == 4 and fourth.new_mask is not None
    assert first.mask_id is None                      # until the repository stores the new mask
    repository.save(task)
    assert first.mask_id == 2


def test_a_new_mask_is_a_new_file_and_the_old_one_is_kept(repository):
    task = tiny_task()
    old = rectangle(60, 60, 80, 80)
    first = draw_mask(task, old)
    repository.save(task)
    before, old_pixels = snapshot(first), old.pixels.copy()
    assert before["mask_id"] == 1

    new = rectangle(65, 70, 95, 80)                                    # 30 x 10
    second = task.update_annotation(1, 1, "pai", at(1), mask=new)

    assert snapshot(second) == {**before, "version": 2, "bbox": BBox(65, 70, 95, 80),
                                "area": 300, "mask_id": None, "updated_at": at(1)}
    v1, v2 = repository.history(first)
    assert v1.new_mask is old and v2.new_mask is new     # both drawings are kept, one per version
    # Version 1 is exactly as it was.
    assert (old.bbox, old.area) == (BBox(60, 60, 80, 80), 400)
    assert np.array_equal(old.pixels, old_pixels)
    assert (v2.new_mask.bbox, v2.new_mask.area) == (BBox(65, 70, 95, 80), 300)


def test_the_unsure_flag_is_part_of_the_history(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    repository.save(task)
    before = snapshot(first)

    flagged = task.update_annotation(1, 1, "pai", at(1), unsure=True)
    assert snapshot(flagged) == {**before, "unsure": True, "version": 2, "updated_at": at(1)}
    cleared = task.update_annotation(1, 2, "pai", at(2), unsure=False)
    assert snapshot(cleared) == {**before, "version": 3, "updated_at": at(2)}
    assert [version.unsure for version in repository.history(first)] == [False, True, False]


def test_stale_version_conflicts(repository):
    # A second tab, or a second device, saves from a version that is out of date.
    task = tiny_task()
    draw(task, 60, 60, 80, 80)
    repository.save(task)
    second = task.update_annotation(1, 1, "pai", at(1), unsure=True)
    state, history = snapshot(second), repository.history(second)

    with pytest.raises(VersionConflict) as error:
        task.update_annotation(1, 1, "pai", at(2), mask=rectangle(65, 65, 75, 75))
    assert error.value.current_version == 2
    assert "version 2" in str(error.value)
    with pytest.raises(VersionConflict) as error:
        task.delete_annotation(1, 1, "pai", at(2))
    assert error.value.current_version == 2
    with pytest.raises(VersionConflict):
        task.set_links(1, 1, [], "pai", at(2))
    with pytest.raises(VersionConflict):                      # a version from the future
        task.update_annotation(1, 7, "pai", at(2), unsure=False)

    # Nothing was changed by the refused saves: not the annotation, nor its history.
    assert snapshot(second) == state
    assert repository.history(second) == history and len(history) == 2


# --------------------------------------------------------------------------- effort


def test_time_and_strokes_add_up_over_the_versions(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80, active_seconds=12.0, stroke_count=3)
    repository.save(task)
    task.update_annotation(1, 1, "pai", at(1), mask=rectangle(60, 60, 70, 70),
                           active_seconds=8.5, stroke_count=2)
    task.update_annotation(1, 2, "pai", at(2), label_id=RESTAURACAO, active_seconds=4.0)

    # The annotation holds the total, and each version the share that went into it.
    assert (first.active_seconds, first.stroke_count) == (24.5, 5)
    assert [(v.active_seconds, v.stroke_count) for v in repository.history(first)] == [
        (12.0, 3), (8.5, 2), (4.0, 0)]


@pytest.mark.parametrize("seconds", [-5.0, float("nan"), float("inf")])
def test_time_that_makes_no_sense_counts_as_zero(repository, seconds):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80, active_seconds=10.0, stroke_count=3)
    repository.save(task)
    task.update_annotation(1, 1, "pai", at(1), unsure=True, active_seconds=seconds,
                           stroke_count=-4)
    assert (first.active_seconds, first.stroke_count) == (10.0, 3)
    # And the version itself says that nothing went into it.
    assert [(v.active_seconds, v.stroke_count) for v in repository.history(first)] == [
        (10.0, 3), (0.0, 0)]


@pytest.mark.parametrize("seconds", [-5.0, float("nan"), float("inf")])
def test_time_that_makes_no_sense_counts_as_zero_when_creating_too(seconds):
    annotation = draw(tiny_task(), 60, 60, 80, 80, active_seconds=seconds, stroke_count=-4)
    assert (annotation.active_seconds, annotation.stroke_count) == (0.0, 0)
    [first] = annotation.pending_versions
    assert (first.active_seconds, first.stroke_count) == (0.0, 0)


def test_the_time_of_a_save_is_counted_as_it_comes_without_the_cap_of_the_heartbeats():
    # Only the reports of the open image are capped, at 120 seconds each (see add_time). What an
    # annotation took is whatever the client says, as in v1.
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80, active_seconds=500.0)
    assert first.active_seconds == 500.0


def test_deleting_and_linking_add_no_time_or_strokes(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80, active_seconds=12.0, stroke_count=3)
    repository.save(task)
    task.set_links(1, 1, ["img_a_b01"], "pai", at(1))
    task.delete_annotation(1, 2, "pai", at(2))
    assert (first.active_seconds, first.stroke_count) == (12.0, 3)
    assert [(v.active_seconds, v.stroke_count) for v in repository.history(first)[1:]] == [
        (0.0, 0), (0.0, 0)]


# --------------------------------------------------------------------------- deleting


def test_delete_unresolves_box(repository):
    # The only annotation linked to img_a_b00 is deleted.
    task = tiny_task()
    draw(task, 60, 60, 80, 80)
    repository.save(task)
    assert task.unresolved_boxes() == ["img_a_b01"]

    deleted = task.delete_annotation(1, 1, "pai", at(1))
    assert deleted.deleted is True and deleted.version == 2
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]


def test_delete_is_a_soft_delete_with_a_version_of_its_own(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    repository.save(task)
    before = snapshot(first)

    deleted = task.delete_annotation(1, 1, "filho", at(1))
    assert snapshot(deleted) == {**before, "deleted": True, "version": 2, "updated_at": at(1)}

    # The annotation stays in the task, with its links, its mask and its history, and the
    # deletion is a version of its own.
    assert task.annotations == [deleted]
    assert deleted.linked_boxes == ("img_a_b00",) and deleted.mask_id == before["mask_id"]
    v1, v2 = repository.history(deleted)
    assert (v1.deleted, v2.deleted, v2.annotator) == (False, True, "filho")
    assert v2.new_mask is None and v2.linked_boxes == ("img_a_b00",)

    # It is out of the way of the image, unless it is asked for. (That the label still counts it
    # as a use, so that it cannot be deleted from under it, is a rule of the use case.)
    assert task.live_annotations() == []
    assert task.annotations == [deleted]
    assert task.annotation(1) is deleted


def test_a_deleted_annotation_can_still_be_updated_and_stays_deleted(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    repository.save(task)
    task.delete_annotation(1, 1, "pai", at(1))

    changed = task.update_annotation(1, 2, "filho", at(2), label_id=RESTAURACAO,
                                     mask=rectangle(160, 60, 180, 80))

    assert changed is first and changed.deleted is True and changed.version == 3
    assert changed.label_id == RESTAURACAO and changed.linked_boxes == ("img_a_b01",)
    assert repository.history(first)[2].deleted is True      # the version says so too
    # Linked as any new drawing is, but deleted: it still settles nothing, and stays out of the way.
    assert task.live_annotations() == []
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]


def test_a_change_that_changes_nothing_is_still_a_version(repository):
    # Every accepted call is a request to save, and the history is a record of saves.
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    repository.save(task)
    before = snapshot(first)

    task.update_annotation(1, 1, "filho", at(5))                           # asks for nothing
    assert snapshot(first) == {**before, "version": 2, "updated_at": at(5)}
    [second] = first.pending_versions
    assert (second.version, second.label_id, second.annotator, second.saved_at,
            second.new_mask) == (2, CARIE, "filho", at(5), None)

    task.update_annotation(1, 2, "pai", at(6), label_id=CARIE, unsure=False)   # what it already is
    task.delete_annotation(1, 3, "pai", at(7))
    task.delete_annotation(1, 4, "pai", at(8))                             # and again
    assert first.version == 5 and first.deleted is True
    assert [v.version for v in repository.history(first)] == [1, 2, 3, 4, 5]


def test_the_notes_for_the_repository_pile_up_until_it_clears_them(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    repository.save(task)
    task.update_annotation(1, 1, "pai", at(1), unsure=True)
    task.update_annotation(1, 2, "pai", at(2), label_id=RESTAURACAO)
    task.decide_box("img_a_b01", "wrong_box", None, "pai", at(3))

    assert [v.version for v in first.pending_versions] == [2, 3]
    assert len(task.pending_decisions) == 1

    repository.save(task)
    assert first.pending_versions == [] and task.pending_decisions == []
    assert first.version == 3 and first.label_id == RESTAURACAO   # clearing changes no state
    assert set(task.latest_decisions) == {"img_a_b01"}


# --------------------------------------------------------------------------- links


def test_manual_links_survive_mask_edit(repository):
    # The expert chose the box by hand, and redrawing does not undo the choice.
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)                      # linked to img_a_b00 on its own
    repository.save(task)
    chosen = task.set_links(1, 1, ["img_a_b01"], "pai", at(1))
    assert chosen.linked_boxes == ("img_a_b01",) and chosen.version == 2
    assert first.links_manual is True

    # The new drawing is still inside img_a_b00, but the links are no longer the program's to set.
    edited = task.update_annotation(1, 2, "pai", at(2), mask=rectangle(62, 62, 77, 77))
    assert edited.version == 3 and edited.bbox == BBox(62, 62, 77, 77)
    assert edited.linked_boxes == ("img_a_b01",) and edited.source == "box"
    assert task.unresolved_boxes() == ["img_a_b00"]


def test_a_new_mask_links_again_unless_the_links_were_set_by_hand(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)                      # inside img_a_b00
    repository.save(task)

    # Moved into the other box: the link moves with it, and the old one is gone.
    moved = task.update_annotation(1, 1, "pai", at(1), mask=rectangle(160, 60, 180, 80))
    assert moved.linked_boxes == ("img_a_b01",) and moved.source == "box"

    # Moved out of every box: no link, and it becomes something the expert added.
    outside = task.update_annotation(1, 2, "pai", at(2), mask=rectangle(110, 110, 130, 130))
    assert outside.linked_boxes == () and outside.source == "expert_added"
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]

    # And back into a box.
    back = task.update_annotation(1, 3, "pai", at(3), mask=rectangle(60, 60, 80, 80))
    assert back.linked_boxes == ("img_a_b00",) and back.source == "box"

    # Each version of the history remembers the links it had.
    assert [v.linked_boxes for v in repository.history(first)] == [
        ("img_a_b00",), ("img_a_b01",), (), ("img_a_b00",)]
    assert first.links_manual is False


def test_a_change_that_is_not_a_drawing_does_not_touch_the_links(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    repository.save(task)
    task.update_annotation(1, 1, "pai", at(1), label_id=RESTAURACAO)
    flagged = task.update_annotation(1, 2, "pai", at(2), unsure=True)
    assert flagged.linked_boxes == ("img_a_b00",)
    assert flagged.source == "box"
    assert [v.linked_boxes for v in repository.history(first)] == [("img_a_b00",)] * 3


def test_set_links_replaces_the_links_and_is_a_version(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)                      # img_a_b00
    outside = draw(task, 110, 60, 140, 90)                  # expert_added
    repository.save(task)
    assert outside.source == "expert_added"
    before = snapshot(outside)

    # The boxes come in any order, and one twice. The annotation becomes one of a box.
    linked = task.set_links(outside.annotation_id, 1, ["img_a_b01", "img_a_b00", "img_a_b01"],
                            "filho", at(1))
    assert snapshot(linked) == {**before, "linked_boxes": ("img_a_b00", "img_a_b01"),
                                "source": "box", "links_manual": True, "version": 2,
                                "updated_at": at(1)}

    # A box can have several annotations, and an annotation several boxes.
    states = {state.box.box_id: state for state in task.box_states()}
    assert states["img_a_b00"].linked_annotations == [first.annotation_id, 2]
    assert states["img_a_b01"].linked_annotations == [2]

    # The history has the new links and who made them, and the drawing is not saved again.
    v1, v2 = repository.history(outside)
    assert (v1.linked_boxes, v2.linked_boxes, v2.annotator) == (
        (), ("img_a_b00", "img_a_b01"), "filho")
    assert v2.new_mask is None and outside.mask_id == before["mask_id"]


def test_set_links_can_take_every_link_away(repository):
    task = tiny_task()
    draw(task, 60, 60, 80, 80)                                          # img_a_b00
    repository.save(task)
    unlinked = task.set_links(1, 1, [], "pai", at(1))
    assert unlinked.linked_boxes == () and unlinked.source == "expert_added"
    assert unlinked.version == 2
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]

    # It was the expert's choice, so redrawing inside img_a_b00 does not link it again.
    again = task.update_annotation(1, 2, "pai", at(2), mask=rectangle(60, 60, 70, 70))
    assert again.linked_boxes == () and again.source == "expert_added"


def test_set_links_refuses_boxes_that_are_not_on_the_image(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)                                  # on img_a
    repository.save(task)
    state, history = snapshot(first), repository.history(first)

    # The error names the box. (v1's message also named the image, and the test looked for it
    # there; UnknownBox, from Task 2, has the box id only.)
    with pytest.raises(UnknownBox) as error:
        task.set_links(1, 1, ["img_c_b00"], "pai", at(1))               # a box of img_c
    assert error.value.box_id == "img_c_b00"
    with pytest.raises(UnknownBox):
        task.set_links(1, 1, ["nope"], "pai", at(1))
    with pytest.raises(UnknownBox) as error:                            # all or nothing
        task.set_links(1, 1, ["img_a_b01", "nope"], "pai", at(1))
    assert error.value.box_id == "nope"

    assert snapshot(first) == state
    assert first.links_manual is False and repository.history(first) == history


def test_set_links_looks_at_the_version_before_the_boxes(repository):
    # As in v1: an annotation that moved on is a conflict whatever boxes were asked for.
    task = tiny_task()
    draw(task, 60, 60, 80, 80)
    repository.save(task)
    task.update_annotation(1, 1, "pai", at(1), unsure=True)
    with pytest.raises(VersionConflict):
        task.set_links(1, 1, ["nope"], "pai", at(2))
    with pytest.raises(UnknownBox):
        task.set_links(1, 2, ["nope"], "pai", at(2))


def test_set_links_in_a_project_without_boxes(repository):
    task = tiny_task(has_boxes=False)
    draw(task, 60, 60, 80, 80)
    repository.save(task)
    with pytest.raises(UnknownBox):
        task.set_links(1, 1, ["img_a_b00"], "pai", at(1))
    unlinked = task.set_links(1, 1, [], "pai", at(1))                   # nothing to say
    assert unlinked.linked_boxes == () and unlinked.source is None


def test_links_are_sorted_and_without_repeats_even_when_given_as_a_generator(repository):
    task = tiny_task()
    draw(task, 60, 60, 80, 80)
    repository.save(task)
    linked = task.set_links(1, 1, (box for box in ["img_a_b01", "img_a_b00", "img_a_b00"]),
                            "pai", at(1))
    assert linked.linked_boxes == ("img_a_b00", "img_a_b01")


# --------------------------------------------------------------------------- other ids and times


def test_unknown_annotation_rejected(repository):
    task = tiny_task()
    draw(task, 60, 60, 80, 80)
    repository.save(task)
    calls = [
        lambda: task.annotation(42),
        lambda: task.update_annotation(42, 1, "pai", NOW, unsure=True),
        lambda: task.update_annotation(42, 1, "pai", NOW, mask=rectangle(0, 0, 10, 10)),
        lambda: task.delete_annotation(42, 1, "pai", NOW),
        lambda: task.set_links(42, 1, [], "pai", NOW),
    ]
    for call in calls:
        with pytest.raises(UnknownAnnotation) as error:
            call()
        assert error.value.annotation_id == 42
        assert str(error.value) == "there is no annotation with the number 42 in the project"
        assert isinstance(error.value, LookupError)    # v1: a KeyError; now a LookupError (Task 2)


def test_annotation_finds_the_stored_annotations_only(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)
    with pytest.raises(UnknownAnnotation):         # it has no number yet, so nobody can ask for it
        task.annotation(None)
    repository.save(task)
    assert task.annotation(1) is first
    with pytest.raises(UnknownAnnotation) as error:
        task.annotation(2)
    assert error.value.annotation_id == 2
    draw(task, 110, 60, 140, 90)                   # a new one
    with pytest.raises(UnknownAnnotation):
        task.annotation(None)


def test_live_annotations_lists_the_stored_ones_by_number_then_the_new_ones_as_added(repository):
    task = tiny_task()
    a = draw(task, 60, 60, 80, 80)
    b = draw(task, 110, 60, 140, 90)
    c = draw(task, 160, 60, 180, 80)
    repository.save(task)                                  # the numbers 1, 2 and 3
    task.delete_annotation(2, 1, "pai", at(1))
    task.annotations[:] = [c, b, a]                        # however the repository lists them
    d = draw(task, 10, 10, 20, 20, now=at(2))              # new: no number yet
    e = draw(task, 30, 10, 40, 20, now=at(2))

    assert task.live_annotations() == [a, c, d, e]         # b is deleted
    assert task.annotations == [c, b, a, d, e]             # and the list itself is left as it was


def test_every_save_stamps_the_row_and_its_version_with_the_same_time(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80, now=at(0))
    repository.save(task)
    task.update_annotation(1, 1, "pai", at(1), unsure=True)
    task.delete_annotation(1, 2, "pai", at(2))
    assert first.created_at == at(0)
    assert first.updated_at == at(2)
    assert [v.saved_at for v in repository.history(first)] == [at(0), at(1), at(2)]


# --------------------------------------------------------------------------- status


def test_set_status_records_who_and_when():
    task = tiny_task()          # img_a has two boxes: it can be finished once they are settled
    assert (task.status, task.annotator) == ("todo", None)

    task.open("pai", at(0))
    assert (task.status, task.annotator) == ("in_progress", "pai")
    assert task.opened_at == at(0) and task.done_at is None and task.skipped_at is None

    task.skip("filho", at(1))
    assert (task.status, task.annotator) == ("skipped", "filho")
    assert task.skipped_at == at(1) and task.opened_at == at(0)

    task.open("pai", at(2))                                 # opened again
    assert (task.status, task.annotator) == ("in_progress", "pai")
    assert task.opened_at == at(0)                          # the first opening is what counts
    assert task.skipped_at == at(1)                         # the record of the skip stays

    draw(task, 60, 60, 80, 80, now=at(3))                   # settle the boxes, to be able to finish
    task.decide_box("img_a_b01", "wrong_box", None, "pai", at(3))
    task.finish("pai", at(4))
    assert (task.status, task.annotator) == ("done", "pai")
    assert task.done_at == at(4)
    assert (task.opened_at, task.skipped_at) == (at(0), at(1))

    # v1 now opened the done image again with set_status(..., "in_progress", "filho"), "to review
    # it". The aggregate has no such free move: opening a done image changes nothing. What sends
    # it back is a review change that opens a box, which is that rule.
    task.decide_box("img_a_b01", "cleared", None, "filho", at(5))
    assert (task.status, task.annotator) == ("in_progress", "filho")
    assert task.done_at == at(4)                            # a time is stamped, never cleared
    assert (task.opened_at, task.skipped_at) == (at(0), at(1))
    # (v1 also checked that the other images were not touched. An image is a task of its own now.)


def test_an_image_skipped_before_it_was_ever_opened_gets_opened_at_later():
    task = tiny_task()
    task.skip("pai", at(0))
    assert task.opened_at is None
    task.open("pai", at(1))
    assert task.opened_at == at(1)


def test_skipping_again_stamps_the_time_again():
    task = tiny_task()
    task.skip("pai", at(0))
    task.skip("filho", at(1))
    assert (task.status, task.annotator, task.skipped_at) == ("skipped", "filho", at(1))


# --------------------------------------------------------------------------- time spent


def test_active_seconds_clamped():
    task = tiny_task()
    task.add_time(500)
    assert task.active_seconds == 120            # one call counts at most 120 s
    task.add_time(-5)
    assert task.active_seconds == 120            # and never counts backwards


def test_active_seconds_add_up_across_calls():
    task = tiny_task()
    for seconds in (0.5, 0.25, 100, 100):        # the limit is on each call, not on the total
        task.add_time(seconds)
    assert task.active_seconds == 200.75


@pytest.mark.parametrize("seconds, counted", [
    (0, 0), (119.5, 119.5), (120, 120), (120.5, 120),
    (float("inf"), 120), (float("-inf"), 0),
    (float("nan"), 0),      # JSON can carry NaN; it must not poison the total
])
def test_active_seconds_odd_values(seconds, counted):
    task = tiny_task()
    task.add_time(seconds)
    assert task.active_seconds == counted
    assert task.status == "todo" and task.annotator is None       # time is not work on the status


# --------------------------------------------------------------------------- opening and finishing


def test_opening_a_new_image_marks_it_in_progress_for_that_annotator():
    task = tiny_task()
    assert task.open("pai", NOW) == "in_progress"                     # it says what the status is
    assert (task.status, task.annotator) == ("in_progress", "pai") and task.opened_at == NOW


def test_opening_a_skipped_image_brings_it_back_in_progress():
    task = tiny_task()
    task.skip("pai", at(0))
    assert task.status == "skipped"
    assert task.open("pai", at(1)) == "in_progress"
    assert task.status == "in_progress"


def test_opening_a_finished_image_for_review_leaves_it_finished_and_untouched():
    task = tiny_task("img_b")
    task.finish("pai", at(0))                                         # finished by "pai"
    before = work_of(task)
    assert before[0] == "done"

    assert task.open("filho", at(1)) == "done"                        # somebody else looks at it

    assert work_of(task) == before                                    # not even who or when
    assert not in_the_queue(task)


def test_opening_an_image_already_in_progress_changes_nothing():
    task = tiny_task()
    task.open("pai", at(0))
    before = work_of(task)

    assert task.open("filho", at(1)) == "in_progress"

    assert work_of(task) == before


def test_done_blocked_until_boxes_resolved():
    task = tiny_task()
    with pytest.raises(UnresolvedBoxes) as blocked:
        task.finish("pai", NOW)
    assert blocked.value.box_ids == ["img_a_b00", "img_a_b01"]
    assert isinstance(str(blocked.value), str) and "2 box(es)" in str(blocked.value)
    assert work_of(task) == ("todo", None, None, None, None)           # nothing changed

    draw(task, 60, 60, 90, 90)                                         # resolves b00
    with pytest.raises(UnresolvedBoxes) as still_blocked:
        task.finish("pai", NOW)
    assert still_blocked.value.box_ids == ["img_a_b01"]
    assert task.status == "todo"

    task.decide_box("img_a_b01", "wrong_box", None, "pai", NOW)
    task.finish("pai", NOW)
    assert task.status == "done"


def test_done_needs_no_boxes_where_the_image_has_none():
    task = tiny_task("img_b")
    task.finish("pai", at(0))
    assert (task.status, task.annotator, task.done_at) == ("done", "pai", at(0))


def test_done_in_a_project_without_boxes_is_always_allowed():
    task = tiny_task(has_boxes=False)
    task.finish("pai", at(0))
    assert task.status == "done"


def test_finishing_an_image_again_stamps_the_time_again():
    task = tiny_task("img_b")
    task.finish("pai", at(0))
    first = task.done_at

    task.finish("pai", at(1))

    assert task.done_at == at(1) and task.done_at > first


# --------------------------------------------------------------------------- review of a done image


def finished_img_a(repository):
    """Finish img_a: two annotations in img_a_b00 (saved, returned), b01 flagged wrong, done."""
    task = tiny_task()
    first = draw(task, 60, 60, 90, 90)
    second = draw(task, 65, 65, 85, 85)
    repository.save(task)
    task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))
    task.finish("pai", at(2))
    return task, first, second


@pytest.mark.parametrize("change", ["delete", "unlink", "redraw in another box", "clear the flag"])
def test_a_review_change_that_opens_a_box_sends_the_done_image_back_to_the_queue(
        repository, change):
    # "Done" promises that every box is resolved. A change made while reviewing a done image that
    # leaves a box with no annotation and no flag sends the image back to the queue, until the
    # expert confirms it again with "Image done".
    task, first, second = finished_img_a(repository)
    task.delete_annotation(second.annotation_id, 1, "pai", at(3))
    assert task.status == "done"                                      # first still holds it
    number = first.annotation_id

    {
        "delete": lambda: task.delete_annotation(number, 1, "filho", at(4)),
        "unlink": lambda: task.set_links(number, 1, [], "filho", at(4)),
        "redraw in another box": lambda: task.update_annotation(
            number, 1, "filho", at(4), mask=rectangle(160, 60, 180, 80)),
        "clear the flag": lambda: task.decide_box("img_a_b01", "cleared", None, "filho", at(4)),
    }[change]()

    assert (task.status, task.annotator) == ("in_progress", "filho")
    assert not all(state.resolved for state in task.box_states())
    assert in_the_queue(task)
    assert task.done_at == at(2)                    # when it was finished is still on record


@pytest.mark.parametrize("change", ["delete one of two", "unlink one of two",
                                    "redraw in the same box", "relabel"])
def test_a_review_change_that_leaves_every_box_resolved_keeps_the_image_done(
        repository, change):
    task, first, _ = finished_img_a(repository)
    before = work_of(task)
    number = first.annotation_id

    {
        "delete one of two": lambda: task.delete_annotation(number, 1, "filho", at(3)),
        "unlink one of two": lambda: task.set_links(number, 1, [], "filho", at(3)),
        "redraw in the same box": lambda: task.update_annotation(
            number, 1, "filho", at(3), mask=rectangle(70, 70, 80, 80)),
        "relabel": lambda: task.update_annotation(number, 1, "filho", at(3), label_id=RESTAURACAO),
    }[change]()

    assert work_of(task) == before                  # done, by whom and when: unchanged
    assert not in_the_queue(task)


def test_a_refused_review_change_leaves_the_done_image_as_it_was(repository):
    task, first, _ = finished_img_a(repository)
    before, decisions = work_of(task), list(task.pending_decisions)

    with pytest.raises(VersionConflict):
        task.delete_annotation(first.annotation_id, 9, "filho", at(3))
    with pytest.raises(UnknownBox):
        task.set_links(first.annotation_id, 1, ["nope"], "filho", at(3))
    with pytest.raises(ValueError):
        task.decide_box("img_a_b01", "maybe", None, "filho", at(3))
    with pytest.raises(UnknownBox):
        task.decide_box("nope", "cleared", None, "filho", at(3))

    assert work_of(task) == before and first.version == 1
    assert task.pending_decisions == decisions                # no verdict was added

"""Tests for annotator.domain.boxes and the box rules of the ImageTask aggregate.

These are v1's tests from ``test_boxes.py`` with the same names and the same assertions,
rewritten for the new objects. What changed with the objects, and why:

* ``auto_link(mask, boxes)`` takes a ``Mask`` (the pixels together with the box that says where
  they sit) and ``ReferenceBox`` objects. v1's took a bare array, a tuple and dicts with
  ``xmin`` ... ``ymax``. ``sitting_at`` below makes the ``Mask`` from the array and the corner
  that v1 wrote as a tuple.
* v1 kept the verdicts in a table and asked functions that took a connection and a project
  (``set_box_decision``, ``box_status``, ``unresolved_boxes``). An image's ``ImageTask`` now holds
  its boxes, its latest verdicts and its annotations, so the same questions are its methods:
  ``decide_box``, ``box_states`` and ``unresolved_boxes``. The tests build the tiny project's
  images in memory (``tiny_task``): no database, no files, no clock.
* "A row in the decisions table" is a ``BoxDecision`` in ``task.pending_decisions``, the note the
  repository will write. The image column is gone: a decision belongs to the image whose task
  holds it.
* A box's status was a dict (``status["resolved"]``) and is a ``BoxState`` (``state.resolved``);
  ``xmin`` ... ``ymax`` are the ``BBox`` of the ``ReferenceBox``.
* ``reopen_if_unresolved`` was a function that every route called after its change. It is now run
  by the methods that can leave a box open (``delete_annotation``, ``update_annotation``,
  ``set_links`` and ``decide_box``), so the ported tests make the change and look at the status
  afterwards, where v1 called the function by hand and checked its ``True`` or ``False``.
* A new annotation has no number until the repository saves it. The ``repository`` fixture is a
  stand-in that does to a task what the real save does, for the tests that need a stored
  annotation (``FakeRepository``). It, ``tiny_task`` and the other helpers are in
  ``domain_support.py``, which this file shares with ``test_domain_image_task.py``.

Not ported, because they were about the boxes file, the database or a query and not about a rule
of one image: ``load_boxes`` and its cache, ``image_of_box``, ``progress``, the transaction
tests, and ``an_annotation_on_another_image_does_not_resolve_the_box`` (an aggregate holds one
image, so another image's annotation cannot even be handed to it).

The tiny project has three boxes (the max edges are not included): ``img_a_b00`` (50, 50, 100,
100) and ``img_a_b01`` (150, 50, 200, 100) on img_a, none on img_b, and ``img_c_b00`` (10, 10, 40,
40) on img_c.
"""

import dataclasses

import numpy as np
import pytest

from annotator.domain.boxes import (
    DECISIONS,
    LINK_MIN_SHARE,
    BoxDecision,
    BoxState,
    ReferenceBox,
    auto_link,
)
from annotator.domain.errors import UnknownBox
from annotator.domain.geometry import BBox
from annotator.domain.masks import Mask

from domain_support import (
    NOW,
    at,
    draw,
    in_the_queue,
    rectangle,
    repository,  # noqa: F401  (a pytest fixture: the tests ask for it by its name)
    tiny_task,
    work_of,
)


def by_box(states):
    """The list that ``box_states`` returns, as ``{box_id: state}``."""
    return {state.box.box_id: state for state in states}


# --------------------------------------------------------------------------- the constants


def test_the_constants_are_the_agreed_ones():
    assert DECISIONS == ("wrong_box", "cleared")
    assert LINK_MIN_SHARE == 0.5


def test_a_reference_box_and_a_decision_are_values():
    box = ReferenceBox("img_a_b00", BBox(50, 50, 100, 100))
    assert box == ReferenceBox("img_a_b00", BBox(50, 50, 100, 100))
    assert hash(box) == hash(ReferenceBox("img_a_b00", BBox(50, 50, 100, 100)))
    with pytest.raises(dataclasses.FrozenInstanceError):
        box.box_id = "other"                                    # type: ignore[misc]

    decision = BoxDecision("img_a_b00", "wrong_box", "artefato", "pai", NOW)
    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.decision = "cleared"                           # type: ignore[misc]


# --------------------------------------------------------------------------- auto_link

# Two boxes 10 pixels wide and 10 high, with a gap between them: A covers x = 0..9, B covers
# x = 20..29, both y = 0..9.
BOX_A = ReferenceBox("A", BBox(0, 0, 10, 10))
BOX_B = ReferenceBox("B", BBox(20, 0, 30, 10))


def striped(width, height, columns):
    """A mask of ``width`` x ``height`` set in the given column ranges, e.g. ``[(0, 7)]``."""
    mask = np.zeros((height, width), dtype=bool)
    for first, stop in columns:
        mask[:, first:stop] = True
    return mask


def sitting_at(pixels, x0=0, y0=0):
    """The array as a ``Mask`` whose top-left pixel is the image pixel (x0, y0).

    v1 passed that position as a separate ``(x0, y0, x1, y1)`` tuple next to the array; a
    ``Mask`` carries it with its pixels.
    """
    height, width = pixels.shape
    return Mask(pixels, BBox(x0, y0, x0 + width, y0 + height))


def test_auto_link_picks_the_box_that_holds_most_of_the_mask():
    mask = striped(30, 10, [(0, 7), (20, 23)])          # 70 pixels in A, 30 in B
    assert auto_link(sitting_at(mask), [BOX_A, BOX_B]) == "A"
    mask = striped(30, 10, [(0, 3), (20, 27)])          # 30 pixels in A, 70 in B
    assert auto_link(sitting_at(mask), [BOX_A, BOX_B]) == "B"


def test_auto_link_needs_at_least_half_of_the_pixels_inside_the_box():
    # The mask has 100 pixels. 50 in A is exactly half: that is enough ("at least 50 %") ...
    half = striped(20, 10, [(0, 5), (12, 17)])          # 50 in A, 50 in the gap
    assert auto_link(sitting_at(half), [BOX_A, BOX_B]) == "A"

    # ... and 49 is not: the other 51 pixels are outside every box.
    less = striped(20, 10, [(12, 17)])                  # 50 in the gap
    less[:, 0:4] = True                                 # 40 more in A
    less[0:9, 4] = True                                 # and 9 more: 49 in A
    less[0, 17] = True                                  # and one more pixel outside: 100 in all
    assert less.sum() == 100
    assert auto_link(sitting_at(less), [BOX_A, BOX_B]) is None


def test_auto_link_prefers_the_box_listed_first_when_two_hold_the_same():
    mask = striped(30, 10, [(0, 5), (20, 25)])          # 50 pixels in A, 50 in B
    assert auto_link(sitting_at(mask), [BOX_A, BOX_B]) == "A"
    assert auto_link(sitting_at(mask), [BOX_B, BOX_A]) == "B"


def test_auto_link_counts_the_pixels_inside_a_box_that_starts_in_the_middle_of_the_mask():
    mask = np.ones((10, 10), dtype=bool)                # x = 0..9
    box = ReferenceBox("C", BBox(5, 0, 20, 10))         # holds x = 5..9
    assert auto_link(sitting_at(mask), [box]) == "C"    # half of the mask


def test_auto_link_uses_the_position_of_the_mask_in_the_image():
    mask = np.ones((4, 4), dtype=bool)
    assert auto_link(sitting_at(mask, 6, 6), [BOX_A]) == "A"        # x, y = 6..9: inside A
    assert auto_link(sitting_at(mask, 8, 8), [BOX_A]) is None       # only a quarter inside A
    assert auto_link(sitting_at(mask, 100, 100), [BOX_A]) is None   # far from every box


def test_the_max_edges_of_a_box_are_not_inside_it():
    column = np.ones((10, 1), dtype=bool)
    assert auto_link(sitting_at(column, 9, 0), [BOX_A]) == "A"      # x = 9 is the last column of A
    assert auto_link(sitting_at(column, 10, 0), [BOX_A]) is None    # x = 10 is already outside
    row = np.ones((1, 10), dtype=bool)
    assert auto_link(sitting_at(row, 0, 9), [BOX_A]) == "A"
    assert auto_link(sitting_at(row, 0, 10), [BOX_A]) is None


def test_the_min_edges_of_a_box_are_inside_it():
    # v1 had no test for this side. A box covers x0 up to x1 - 1, so its first column is inside
    # and the column before it is not (and the same for the rows).
    box = ReferenceBox("C", BBox(5, 5, 20, 20))
    column = np.ones((10, 1), dtype=bool)                           # rows 5..14: inside the box
    assert auto_link(sitting_at(column, 5, 5), [box]) == "C"        # x = 5 is the first column
    assert auto_link(sitting_at(column, 4, 5), [box]) is None       # x = 4 is still outside
    row = np.ones((1, 10), dtype=bool)
    assert auto_link(sitting_at(row, 5, 5), [box]) == "C"           # y = 5 is the first row
    assert auto_link(sitting_at(row, 5, 4), [box]) is None          # y = 4 is still outside


def test_auto_link_counts_exactly_the_pixels_that_are_inside():
    # A mask of 10 columns, x = 0..9, and a box that holds only the last 4 (x = 6..9): 40 % is not
    # enough, and 5 columns (x = 5..9) would be exactly half.
    mask = np.ones((10, 10), dtype=bool)
    assert auto_link(sitting_at(mask), [ReferenceBox("C", BBox(6, 0, 20, 10))]) is None
    assert auto_link(sitting_at(mask), [ReferenceBox("C", BBox(5, 0, 20, 10))]) == "C"


def test_auto_link_with_nothing_to_link():
    assert auto_link(sitting_at(np.ones((4, 4), dtype=bool)), []) is None        # no boxes
    assert auto_link(sitting_at(np.zeros((4, 4), dtype=bool)), [BOX_A]) is None  # no pixels


def test_auto_link_refuses_a_mask_that_does_not_fit_its_bbox():
    # v1 checked this inside auto_link, because it was handed an array and a tuple that could
    # disagree. The two now travel together in a Mask, which cannot be made with the wrong shape
    # (Task 2), so the refusal is the Mask's and auto_link never meets a mismatch.
    with pytest.raises(ValueError):
        Mask(np.ones((4, 4), dtype=bool), BBox(0, 0, 5, 4))


def test_auto_link_does_not_change_the_mask_or_the_boxes():
    pixels = striped(30, 10, [(0, 7), (20, 23)])
    mask, boxes = sitting_at(pixels), [BOX_A, BOX_B]
    auto_link(mask, boxes)
    assert np.array_equal(mask.pixels, striped(30, 10, [(0, 7), (20, 23)]))
    assert boxes == [BOX_A, BOX_B]


# --------------------------------------------------------------------------- decisions


def test_wrong_box_resolves_and_cleared_unresolves():
    task = tiny_task()
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]

    task.decide_box("img_a_b01", "wrong_box", "artefato", "pai", NOW)
    states = by_box(task.box_states())
    assert (states["img_a_b01"].resolved, states["img_a_b01"].decision) == (True, "wrong_box")
    assert (states["img_a_b00"].resolved, states["img_a_b00"].decision) == (False, None)
    assert task.unresolved_boxes() == ["img_a_b00"]

    # "Cleared" takes the flag back: the box needs an annotation or a new flag again.
    task.decide_box("img_a_b01", "cleared", None, "pai", NOW)
    states = by_box(task.box_states())
    assert (states["img_a_b01"].resolved, states["img_a_b01"].decision) == (False, "cleared")
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]


def test_the_latest_decision_is_the_one_that_counts():
    task = tiny_task()
    for decision in ("wrong_box", "cleared", "wrong_box"):
        task.decide_box("img_a_b00", decision, None, "pai", NOW)
    assert task.unresolved_boxes() == ["img_a_b01"]                  # flagged again
    # Nothing was overwritten: the box has its whole history, for the repository to append.
    assert [decision.decision for decision in task.pending_decisions] == [
        "wrong_box", "cleared", "wrong_box"]
    assert task.latest_decisions["img_a_b00"] is task.pending_decisions[-1]

    task.decide_box("img_a_b00", "cleared", None, "pai", NOW)
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]


def test_decisions_about_one_box_do_not_touch_another():
    task = tiny_task()
    task.decide_box("img_a_b00", "wrong_box", None, "pai", NOW)
    task.decide_box("img_a_b01", "wrong_box", None, "pai", NOW)
    task.decide_box("img_a_b00", "cleared", None, "pai", NOW)
    assert task.unresolved_boxes() == ["img_a_b00"]
    assert set(task.latest_decisions) == {"img_a_b00", "img_a_b01"}
    # v1 also looked at img_c here, to see that its box was left alone. Another image is another
    # task, which this one cannot reach; the nearest thing is that this task refuses its box.
    assert tiny_task("img_c").unresolved_boxes() == ["img_c_b00"]
    with pytest.raises(UnknownBox):
        task.decide_box("img_c_b00", "wrong_box", None, "pai", NOW)


def test_a_decision_records_who_why_and_when():
    task = tiny_task("img_c")
    task.decide_box("img_c_b00", "wrong_box", "restauração", "filho", at(0))
    task.decide_box("img_c_b00", "cleared", None, "pai", at(1))
    assert task.pending_decisions == [
        BoxDecision("img_c_b00", "wrong_box", "restauração", "filho", at(0)),
        BoxDecision("img_c_b00", "cleared", None, "pai", at(1)),
    ]
    assert task.latest_decisions == {"img_c_b00": task.pending_decisions[1]}


def test_unknown_box_rejected():
    task = tiny_task()
    with pytest.raises(UnknownBox) as error:
        task.decide_box("img_a_b99", "wrong_box", None, "pai", NOW)
    assert error.value.box_id == "img_a_b99"
    assert str(error.value) == "there is no box with the id 'img_a_b99' in the project"
    assert isinstance(error.value, LookupError)    # v1: a KeyError; Task 2 made these LookupErrors
    assert task.pending_decisions == [] and task.latest_decisions == {}    # nothing was recorded

    # An image id is not a box id, and the box of another image is not this image's box (v1 looked
    # a box up in the whole project; now the use case finds the image first and this refuses a
    # stranger).
    with pytest.raises(UnknownBox):
        task.decide_box("img_a", "wrong_box", None, "pai", NOW)
    with pytest.raises(UnknownBox):
        task.decide_box("img_c_b00", "wrong_box", None, "pai", NOW)

    # And a project without boxes has no box at all.
    plain = tiny_task(has_boxes=False)
    with pytest.raises(UnknownBox):
        plain.decide_box("img_a_b00", "wrong_box", None, "pai", NOW)
    assert plain.pending_decisions == []


@pytest.mark.parametrize("decision", ["maybe", "WRONG_BOX", "", None])
def test_an_unknown_decision_is_refused(decision):
    task = tiny_task()
    with pytest.raises(ValueError, match="wrong_box"):
        task.decide_box("img_a_b00", decision, None, "pai", NOW)
    assert task.pending_decisions == [] and task.latest_decisions == {}


def test_the_decision_is_checked_before_the_box():
    # As in v1: when both are wrong, the answer is about the decision.
    task = tiny_task()
    with pytest.raises(ValueError, match="wrong_box"):
        task.decide_box("img_a_b99", "maybe", None, "pai", NOW)


# --------------------------------------------------------------------------- the status of boxes


def test_box_status_describes_every_box_of_the_image():
    assert tiny_task().box_states() == [
        BoxState(box=ReferenceBox("img_a_b00", BBox(50, 50, 100, 100)), decision=None,
                 linked_annotations=[], resolved=False),
        BoxState(box=ReferenceBox("img_a_b01", BBox(150, 50, 200, 100)), decision=None,
                 linked_annotations=[], resolved=False)]
    assert tiny_task("img_c").box_states() == [
        BoxState(box=ReferenceBox("img_c_b00", BBox(10, 10, 40, 40)), decision=None,
                 linked_annotations=[], resolved=False)]


def test_box_status_lists_the_annotations_linked_to_a_box(repository):
    task = tiny_task()
    first = draw(task, 60, 60, 80, 80)       # inside img_a_b00
    second = draw(task, 70, 70, 90, 90)      # inside img_a_b00 as well
    other = draw(task, 160, 60, 180, 80)     # inside img_a_b01
    repository.save(task)
    states = by_box(task.box_states())
    assert states["img_a_b00"].linked_annotations == [first.annotation_id, second.annotation_id]
    assert states["img_a_b01"].linked_annotations == [other.annotation_id]
    assert states["img_a_b00"].resolved and states["img_a_b01"].resolved
    assert task.unresolved_boxes() == []

    # Only an annotation that is not deleted counts, and one is enough to resolve the box.
    task.delete_annotation(first.annotation_id, 1, "pai", at(1))
    states = by_box(task.box_states())
    assert states["img_a_b00"].linked_annotations == [second.annotation_id]
    assert states["img_a_b00"].resolved
    task.delete_annotation(second.annotation_id, 1, "pai", at(2))
    states = by_box(task.box_states())
    assert states["img_a_b00"].linked_annotations == []
    assert not states["img_a_b00"].resolved
    assert task.unresolved_boxes() == ["img_a_b00"]


def test_a_box_is_resolved_by_a_flag_or_by_an_annotation_whichever_is_still_there(repository):
    task = tiny_task()
    annotation = draw(task, 160, 60, 180, 80)                        # img_a_b01
    repository.save(task)
    task.decide_box("img_a_b01", "wrong_box", None, "pai", NOW)
    task.delete_annotation(annotation.annotation_id, 1, "pai", NOW)
    assert task.unresolved_boxes() == ["img_a_b00"]                  # the flag still holds
    task.decide_box("img_a_b01", "cleared", None, "pai", NOW)
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]


def test_images_without_boxes_have_nothing_to_resolve():
    task = tiny_task("img_b")                       # in the project's boxes file, with no boxes
    assert task.box_states() == []
    assert task.unresolved_boxes() == []
    plain = tiny_task(has_boxes=False)              # a project with no boxes file at all
    assert plain.box_states() == []
    assert plain.unresolved_boxes() == []


def test_a_new_annotation_settles_its_box_before_it_is_saved():
    task = tiny_task()
    annotation = draw(task, 60, 60, 80, 80)         # no number yet: the repository gives it
    assert annotation.annotation_id is None
    state = by_box(task.box_states())["img_a_b00"]
    assert state.resolved and state.linked_annotations == []     # it cannot be listed by number
    assert task.unresolved_boxes() == ["img_a_b01"]


def test_the_boxes_are_listed_in_the_order_of_the_boxes_file():
    task = tiny_task()
    flipped = dataclasses.replace(task, boxes=tuple(reversed(task.boxes)))
    assert [state.box.box_id for state in flipped.box_states()] == ["img_a_b01", "img_a_b00"]
    assert flipped.unresolved_boxes() == ["img_a_b01", "img_a_b00"]


def test_a_box_state_is_a_picture_of_the_moment():
    task = tiny_task()
    [first, _] = task.box_states()
    first.linked_annotations.append(99)             # editing the picture...
    first.resolved = True
    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]    # ...changes nothing
    assert task.box_states()[0].linked_annotations == []


# --------------------------------------------------------------------------- done stays resolved


@pytest.fixture
def done_img_a(repository):
    """img_a done by "pai": an annotation in img_a_b00 and b01 flagged wrong. (task, annotation)."""
    task = tiny_task()
    annotation = draw(task, 60, 60, 80, 80)
    repository.save(task)
    task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))
    task.finish("pai", at(2))
    return task, annotation


def test_a_done_image_with_a_box_open_again_goes_back_to_the_queue(done_img_a):
    task, annotation = done_img_a
    assert task.status == "done" and not in_the_queue(task)

    # img_a_b00 is open again. v1 then called reopen_if_unresolved by hand and checked for True;
    # the delete does it itself now, in the same step as the change.
    task.delete_annotation(annotation.annotation_id, 1, "filho", at(3))

    assert (task.status, task.annotator) == ("in_progress", "filho")
    assert in_the_queue(task)


def test_a_done_image_whose_boxes_are_all_still_resolved_stays_done(done_img_a, repository):
    task, annotation = done_img_a
    second = draw(task, 70, 70, 90, 90, now=at(3))                      # a second one in img_a_b00
    repository.save(task)
    before = work_of(task)                    # v1 took this after the delete; the delete is the
    assert before[0] == "done"                # thing that must not touch a done image here

    task.delete_annotation(annotation.annotation_id, 1, "filho", at(4))

    assert work_of(task) == before            # still done, by "pai", at the same time
    assert second.deleted is False and not in_the_queue(task)


@pytest.mark.parametrize("status", ["todo", "in_progress", "skipped"])
def test_only_a_done_image_is_sent_back(status, repository):
    task = tiny_task(status=status)
    annotation = draw(task, 60, 60, 80, 80)         # settles img_a_b00; img_a_b01 stays open
    repository.save(task)
    before = work_of(task)

    # Every kind of change that can leave a box open, made by somebody else. None of them moves an
    # image that is not done: v1 called reopen_if_unresolved once, with both boxes open.
    task.decide_box("img_a_b01", "cleared", None, "filho", at(1))
    task.set_links(annotation.annotation_id, 1, [], "filho", at(2))
    task.update_annotation(annotation.annotation_id, 2, "filho", at(3),
                           mask=rectangle(60, 60, 70, 70))
    task.delete_annotation(annotation.annotation_id, 3, "filho", at(4))

    assert task.unresolved_boxes() == ["img_a_b00", "img_a_b01"]        # both boxes are open...
    assert work_of(task) == before                                      # ...and nothing moved


def test_sending_an_image_back_keeps_the_times_it_already_has(repository):
    task = tiny_task()
    task.open("pai", at(0))
    annotation = draw(task, 60, 60, 80, 80)
    repository.save(task)
    task.decide_box("img_a_b01", "wrong_box", None, "pai", at(1))
    task.finish("pai", at(2))

    task.delete_annotation(annotation.annotation_id, 1, "filho", at(5))

    assert (task.status, task.annotator) == ("in_progress", "filho")
    assert (task.opened_at, task.done_at) == (at(0), at(2))    # stamped, never cleared


def test_an_image_finished_without_being_opened_is_opened_when_it_is_sent_back(done_img_a):
    task, annotation = done_img_a                   # finished straight from "todo"
    assert task.opened_at is None

    task.delete_annotation(annotation.annotation_id, 1, "filho", at(5))

    assert task.opened_at == at(5)                  # the first time it is in progress
    assert task.done_at == at(2)

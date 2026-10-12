"""Shared scaffolding of the domain tests: the tiny project's images in memory, and a fake save.

``test_domain_boxes.py`` and ``test_domain_image_task.py`` work on the same three images and need
the same helpers, so they are written here once. The reason that matters most is
``FakeRepository``. It states what saving does to a task (the new annotations get their numbers,
a drawing version gets its own ``mask_id``, the notes are cleared), which is the contract that
Task 4's real repository must honour. With two copies they could drift apart, and a test that
passed against one of them would prove less than it seems.

What is here::

    NOW, at(seconds)                  the moment the tests start from, and a later one
    CARIE, RESTAURACAO                the numbers of two labels
    BOXES, FILES, IMAGE_IDS, QUEUE    the tiny project (``annotator.devdata``): three 300 x 200
                                      images, their boxes, and the queue that puts img_c first
    tiny_task(key, ...)               an untouched ``ImageTask`` of one of those images
    rectangle(x0, y0, x1, y1)         a ``Mask`` shaped like a filled rectangle
    draw(task, x0, y0, x1, y1, ...)   add an annotation shaped like a rectangle (v1's ``draw``)
    draw_mask(task, mask, ...)        add an annotation with a ``Mask`` that is already made
    FakeRepository, repository        the fake save and its pytest fixture
    in_the_queue(task), work_of(task) two questions the tests ask of a task

It is a plain module and not ``conftest.py`` (the Postgres fixtures live there, and later tasks
rewrite it) nor ``fakes.py`` (the fakes of the application's ports). A test module that wants the
``repository`` fixture imports it, and pytest finds it by its name there::

    from domain_support import repository  # noqa: F401  (a pytest fixture)
"""

import itertools
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from annotator.domain.boxes import ReferenceBox
from annotator.domain.geometry import BBox
from annotator.domain.images import ImageTask
from annotator.domain.masks import Mask
from annotator.domain.queue import QueueEntry, work_queue

# The domain never reads the clock: every moment is handed in.
NOW = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)

CARIE, RESTAURACAO = 1, 2      # the numbers of two labels, "Cárie" and "Restauração"

# The tiny project (``annotator.devdata``): three 300 x 200 images, the boxes below, and a queue
# that puts img_c first, then img_a, then img_b.
BOXES = {
    "img_a": (ReferenceBox("img_a_b00", BBox(50, 50, 100, 100)),
              ReferenceBox("img_a_b01", BBox(150, 50, 200, 100))),
    "img_b": (),
    "img_c": (ReferenceBox("img_c_b00", BBox(10, 10, 40, 40)),),
}
FILES = {"img_a": "img_a.png", "img_b": "img_b.png", "img_c": "img_c.jpg"}
IMAGE_IDS = {"img_a": 1, "img_b": 2, "img_c": 3}
QUEUE = {"img_c": ("test_expert_priority", 0), "img_a": ("test", 1), "img_b": ("train", 2)}


def at(seconds):
    """A moment ``seconds`` after 09:00:00 UTC."""
    return NOW + timedelta(seconds=seconds)


def tiny_task(key="img_a", *, has_boxes=True, status="todo"):
    """The tiny project's image ``key`` the way the repository hands it over: untouched.

    ``has_boxes=False`` is the same image in a project that has no boxes at all (the ``plain``
    project of the v1 tests).
    """
    group, rank = QUEUE[key]
    return ImageTask(
        image_id=IMAGE_IDS[key], key=key, file_name=FILES[key], width=300, height=200,
        queue_group=group, queue_rank=rank, file_missing=False,
        status=status, annotator=None, opened_at=None, done_at=None, skipped_at=None,
        active_seconds=0.0,
        has_boxes=has_boxes, boxes=BOXES[key] if has_boxes else (),
        latest_decisions={}, pending_decisions=[], annotations=[])


def rectangle(x0, y0, x1, y1):
    """A mask shaped like the filled rectangle with corners (x0, y0) and (x1, y1), not including
    x1 and y1: v1's ``draw`` helper saved the same shape as a PNG."""
    return Mask(np.ones((y1 - y0, x1 - x0), dtype=bool), BBox(x0, y0, x1, y1))


def draw_mask(task, mask, *, client_uuid=None, label_id=CARIE, unsure=False, annotator="pai",
              now=NOW, active_seconds=12.0, stroke_count=3):
    """Add an annotation with this ``mask`` to the task, and return it.

    The defaults are those of v1's ``draw`` fixture: saved by "pai", 12 seconds and 3 strokes.
    Without a ``client_uuid`` the drawing gets one that no other drawing of the task has.
    """
    return task.add_annotation(
        client_uuid=client_uuid or f"drawing-{len(task.annotations) + 1}", mask=mask,
        label_id=label_id, unsure=unsure, annotator=annotator, now=now,
        active_seconds=active_seconds, stroke_count=stroke_count)


def draw(task, x0, y0, x1, y1, **options):
    """Add an annotation shaped like a rectangle to the task, as v1's ``draw`` fixture did.

    ``options`` are those of ``draw_mask``.
    """
    return draw_mask(task, rectangle(x0, y0, x1, y1), **options)


class FakeRepository:
    """What the aggregate can see of the repository (Task 4), kept in memory.

    Saving a task writes the notes the task has left and then clears them: it numbers the
    annotations that are new, gives a ``mask_id`` to the annotation whose version drew a mask,
    appends the versions to a history that is never changed or removed, and empties
    ``pending_decisions``. A test that needs a *stored* annotation (one it can ask for by number)
    calls ``save`` where the use case would have saved; ``history`` is then every version of an
    annotation, the saved ones and the pending ones, which is what the history table would hold.
    """

    def __init__(self):
        self._annotation_numbers = itertools.count(1)
        self._mask_numbers = itertools.count(1)
        self._history = {}                  # annotation number -> its saved versions, oldest first

    def save(self, task):
        for annotation in task.annotations:
            if annotation.annotation_id is None:
                annotation.annotation_id = next(self._annotation_numbers)
            for version in annotation.pending_versions:
                if version.new_mask is not None:
                    annotation.mask_id = next(self._mask_numbers)
            saved = self._history.setdefault(annotation.annotation_id, [])
            saved.extend(annotation.pending_versions)
            annotation.pending_versions.clear()
        task.pending_decisions.clear()

    def history(self, annotation):
        """Every version of the annotation, saved or still pending, oldest first."""
        return [*self._history.get(annotation.annotation_id, []), *annotation.pending_versions]


@pytest.fixture
def repository():
    """A fresh ``FakeRepository`` for one test. The module docstring says how to import it."""
    return FakeRepository()


def in_the_queue(task):
    """True if the work queue would hand the image out: it lists every image that is not done."""
    entry = QueueEntry(task.key, task.status, task.queue_rank, task.skipped_at)
    return task.key in work_queue([entry])


def work_of(task):
    """The status, the annotator and the three times of an image, as one tuple to compare."""
    return (task.status, task.annotator, task.opened_at, task.done_at, task.skipped_at)

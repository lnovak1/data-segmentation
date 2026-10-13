"""Annotating: the use cases of the drawing screen.

The expert draws a lesion on an X-ray with the Apple Pencil, picks a label, and taps Save. What happens next is
``Annotating``: it saves the drawing as an annotation, and it also changes one, deletes one, sets by hand the
reference boxes it belongs to, gives back its mask, and records the expert's verdict on a box::

    annotating.create("CariesXrays", "000007", "pai", client_uuid="3f9c...", mask_png=png, offset_xy=(412, 230),
                      label_id=1)                                  # the annotation as a view, with its new number
    annotating.update("CariesXrays", 41, "pai", base_version=2, label_id=2)            # a new version of it
    annotating.delete("CariesXrays", 41, 3, "pai")                                     # soft: it stays, deleted
    annotating.set_links("CariesXrays", 41, 4, ["000007_b00"], "pai")                  # by hand, to these boxes
    annotating.mask_png("CariesXrays", 41)                     # (png bytes, [x0, y0, x1, y1]) of the current drawing
    annotating.decide_box("CariesXrays", "000007_b01", "wrong_box", "artefact", "pai")  # the boxes of that image

The rules of an annotation (its versions and the refusal of a stale one, which box it is linked to, what a soft
delete keeps, when a done image goes back to the queue because a box was left open) are the ``ImageTask``'s, in
``domain/images.py``. This module does what lies around them: it turns the drawing the iPad sent into a mask, it
looks at the other aggregates (is there such a label?), it keeps a repeated save from making two annotations, and
it takes the lock only for the part that needs it.

The order of the checks in ``create``
-------------------------------------

Saving a new drawing is the busiest request of the program, and the order in which it looks at things is on
purpose. Each step is cheaper, or safer, than the one after it::

    1. Look     a unit of work that only reads loads the image.            no such image?   UnknownImage
    2. Measure  the size of the PNG, from its header, against the size     too large?       CropTooLarge
                of the display image.
    3. Place    decode the PNG, enlarge it to the pixels of the original,  not a PNG?       InvalidMask
                cut it at the edges of the image, trim it.                 nothing left?    EmptyMask
    4. Write    a second unit of work: lock the project; look for the      (a repeat)       the first annotation
                client_uuid; look for the label; add the annotation to     no such label?   UnknownLabel
                the image; save; commit.

The size is measured before the picture is decoded because a PNG is compressed: a few kilobytes can decode into
gigabytes, and the header says the size without decoding anything. A drawing is a piece cut from the display image
(the image shrunk to fit a canvas), so it cannot be larger than that image: a drawing exactly its size is fine, one
pixel more is refused.

Steps 2 and 3 are the slow ones (decoding a picture, building arrays of millions of pixels) and need nothing from
the database that can change: the size of an image is stored when it is registered and never changes. So they run
**before** the lock is taken (spec 4.6). While one drawing is being decoded the project is not locked, and the
expert's other requests go through. The lock is held only for step 4, which looks at what other requests may have
changed (is the uuid already used? is the label still there?) and writes. The image is loaded again there, under the
lock, because it is the state under the lock that the new annotation is added to.

``client_uuid``: the same save twice is one annotation
------------------------------------------------------

The iPad makes up a ``client_uuid`` for each new drawing *before* it sends it. If the answer is lost (the Wi-Fi
drops, the tap is repeated, a request is sent again after a timeout), the iPad sends the same drawing with the same
uuid. Without care the server would make two annotations of one drawing. So ``create`` looks the uuid up in step 4,
under the lock: if an annotation of the project has it, **nothing is written** and that annotation is returned, as
it is *now* (it may have been changed since, even deleted), from whichever image it is on: the uuid is unique in
the whole project, so a repeat is found whatever image it names. Looking under the lock also tells two repeats that
arrive at the same moment apart: the second waits, and then finds the first one's annotation.

Because the placing comes first, a repeat is measured and decoded again before it is recognised, and a repeat
whose drawing cannot be used is refused like any other drawing. That is the price of keeping the slow work out of
the lock.

The order of the checks in ``update``
-------------------------------------

``update`` keeps the order of ``create`` for a new drawing: it is measured, decoded and placed first (steps 2 and 3,
against the image the annotation is on), before the lock. Under the lock, two more checks follow, and their order
matters when a request is wrong in two ways at once::

    the version   the annotation is at another version than the caller was looking at     VersionConflict
    the label     there is no label with that number                                      UnknownLabel

A tab that was left open can still carry a label that another tab deleted since, together with an old version of
the annotation. The right answer is "the annotation has changed" (``VersionConflict``, a 409: the iPad says so and
shows the image again as the server has it) and not "no such label" (``UnknownLabel``, a 422: the iPad says the
label is gone and goes on showing the old data). The version is the aggregate's rule, and
``ImageTask.update_annotation`` looks at it first thing, so the use case calls it first and looks at the label
next. The change exists only in memory until the commit, so an ``UnknownLabel`` at that point leaves nothing
behind: the error leaves the ``with`` block, which undoes it.

Everything else in this module follows the rules of ``expert.py``: find (and, for a write, lock) the project, one
unit of work, commit last, errors reach the caller as they were raised.
"""

from collections.abc import Callable, Collection
from datetime import datetime

from annotator.application.errors import CropTooLarge
from annotator.application.expert import find_project
from annotator.application.ports import Clock, DataFolder, MaskCodec, Queries, UnitOfWork
from annotator.application.views import annotation_view, box_view
from annotator.domain.geometry import display_size
from annotator.domain.images import Annotation, ImageTask
from annotator.domain.labels import LabelCatalog
from annotator.domain.masks import Mask


class Annotating:
    """The use cases of the drawings. Make one with the unit of work, the queries, the data folder, the mask codec
    and the clock.

    ``uow`` is a function that makes a new unit of work each time it is called, so that every use case is one
    transaction of its own (``infrastructure.unit_of_work.unit_of_work_factory``).
    """

    def __init__(self, uow: Callable[[], UnitOfWork], queries: Queries, data: DataFolder, codec: MaskCodec,
                 clock: Clock):
        self._uow = uow
        self._queries = queries
        self._data = data
        self._codec = codec
        self._clock = clock

    # ----------------------------------------------------------------------- saving a drawing

    def create(self, project: str, key: str, annotator: str, *, client_uuid: str, mask_png: bytes,
               offset_xy: tuple[int, int], label_id: int, unsure: bool = False, active_seconds: float = 0.0,
               stroke_count: int = 0) -> dict:
        """Save a new drawing on the image ``key`` and return the annotation as a view (``views.annotation_view``).

        ``mask_png`` is the PNG the iPad sent (a crop of the display image) and ``offset_xy`` the display pixel
        where its top-left corner is. ``client_uuid`` makes the save idempotent, ``unsure`` is the expert's flag, and
        ``active_seconds`` and ``stroke_count`` are the time and the strokes it took. In a project with boxes the
        annotation is linked to the box that holds most of the drawing, if there is one.

        The checks are made in the order described in the module docstring. Raises ``UnknownImage``,
        ``CropTooLarge``, ``InvalidMask``, ``EmptyMask``, ``UnknownLabel`` and, for a blank ``client_uuid``,
        ``ValueError``; nothing is saved when one is raised. A ``client_uuid`` that an annotation of the project
        already has gives that annotation back and writes nothing.
        """
        with self._uow() as work:                           # 1. look: reads only, so it takes no lock
            found = find_project(work, self._data, project)
            task = work.images.get(found.project_id, key, has_boxes=found.has_boxes)
        mask = self._place(task, mask_png, offset_xy)       # 2 and 3. measure, decode, place: no unit of work is open

        with self._uow() as work:                           # 4. write
            found = find_project(work, self._data, project, lock=True)
            existing = work.images.find_by_client_uuid(found.project_id, client_uuid)
            catalog = work.labels.get(found.project_id)
            if existing is not None:                        # the same save again: the first one stands
                where, annotation_id = existing
                there = work.images.get(found.project_id, where, has_boxes=found.has_boxes)
                return annotation_view(there.annotation(annotation_id), where, catalog)
            catalog.get(label_id)                           # UnknownLabel
            task = work.images.get(found.project_id, key, has_boxes=found.has_boxes)
            annotation = task.add_annotation(
                client_uuid=client_uuid, mask=mask, label_id=label_id, unsure=unsure, annotator=annotator,
                now=self._clock.now(), active_seconds=active_seconds, stroke_count=stroke_count)
            work.images.save(task)                          # gives the annotation its number
            work.commit()
        return annotation_view(annotation, key, catalog)

    # ----------------------------------------------------------------------- changing an annotation

    def update(self, project: str, annotation_id: int, annotator: str, *, base_version: int,
               mask_png: bytes | None = None, offset_xy: tuple[int, int] | None = None, label_id: int | None = None,
               unsure: bool | None = None, active_seconds: float = 0.0, stroke_count: int = 0) -> dict:
        """Change an annotation as a new version and return it as a view.

        ``base_version`` is the version the caller was looking at. Only what is given changes: a new drawing
        (``mask_png`` with the ``offset_xy`` of its corner), the ``label_id``, the ``unsure`` flag.
        ``active_seconds`` and ``stroke_count`` are the work of *this* change and are added to the totals.
        A call that gives nothing new is still a version: it is a request to save.

        A new drawing is measured, decoded and placed first, against the image the annotation is on, exactly as
        ``create`` does it (steps 2 and 3 of the module docstring), before the lock is taken. Then, under the
        lock, the version is looked at and only after it the label: a request that is wrong in both ways is a
        ``VersionConflict``, not an ``UnknownLabel`` (see "The order of the checks in update"). Raises
        ``ValueError`` for a ``mask_png`` without its ``offset_xy``, ``UnknownAnnotation``, ``CropTooLarge``,
        ``InvalidMask``, ``EmptyMask``, ``VersionConflict`` (which says the current version) and ``UnknownLabel``,
        in that order; nothing is saved when one is raised. A deleted annotation can be updated, and it stays
        deleted.
        """
        if mask_png is not None and offset_xy is None:
            raise ValueError("a new mask needs its offset_xy: the display pixel where its top-left corner is")
        mask = None
        if mask_png is not None:
            with self._uow() as work:                       # look at the image the annotation is on, without a lock
                found = find_project(work, self._data, project)
                key = work.images.image_of_annotation(found.project_id, annotation_id)
                task = work.images.get(found.project_id, key, has_boxes=found.has_boxes)
            mask = self._place(task, mask_png, offset_xy)

        def edit(task: ImageTask, catalog: LabelCatalog, now: datetime) -> Annotation:
            annotation = task.update_annotation(            # looks at the version first (VersionConflict)
                annotation_id, base_version, annotator, now, mask=mask, label_id=label_id, unsure=unsure,
                active_seconds=active_seconds, stroke_count=stroke_count)
            if label_id is not None:
                # Only after the version: see "The order of the checks in update". The change exists only in memory
                # until the commit, so this error leaves the unit of work, which throws it away: nothing is saved.
                catalog.get(label_id)                       # UnknownLabel
            return annotation

        return self._amend(project, annotation_id, edit)

    def delete(self, project: str, annotation_id: int, base_version: int, annotator: str) -> dict:
        """Delete an annotation, softly, as a new version, and return it with ``deleted`` true.

        The annotation, its history, its mask and its links stay; it stops showing on the image and stops
        settling its boxes, so a done image whose box it settled goes back to ``in_progress``. Raises
        ``UnknownAnnotation`` and ``VersionConflict``.
        """
        return self._amend(project, annotation_id, lambda task, catalog, now: task.delete_annotation(
            annotation_id, base_version, annotator, now))

    def set_links(self, project: str, annotation_id: int, base_version: int, box_ids: Collection[str],
                  annotator: str) -> dict:
        """Set by hand the boxes an annotation is linked to, as a new version, and return it as a view.

        ``box_ids`` replaces the links (an empty list takes them all away). From then on drawing the annotation
        again does not choose the box again. Raises ``UnknownBox`` for an id that is not a box of the annotation's
        image (and then nothing is changed, even if the other ids were good), ``UnknownAnnotation`` and
        ``VersionConflict``.
        """
        return self._amend(project, annotation_id, lambda task, catalog, now: task.set_links(
            annotation_id, base_version, box_ids, annotator, now))

    # ----------------------------------------------------------------------- reading a mask

    def mask_png(self, project: str, annotation_id: int) -> tuple[bytes, list[int]]:
        """The 1-bit PNG of the annotation's current drawing, and where it lies: ``(png, [x0, y0, x1, y1])``.

        The box is in the pixels of the original image, ``x1`` and ``y1`` not included, as a list, ready for the
        ``X-Bbox`` header. A deleted annotation has its mask too. Raises ``UnknownAnnotation``.
        """
        with self._uow() as work:
            found = find_project(work, self._data, project)
        png, bbox = self._queries.mask_png(found.project_id, annotation_id)
        return png, bbox.as_list()

    # ----------------------------------------------------------------------- the boxes

    def decide_box(self, project: str, box_id: str, decision: str, reason: str | None, annotator: str) -> list[dict]:
        """Record the expert's verdict on a reference box and return the views of all the boxes of its image.

        ``decision`` is ``"wrong_box"`` to flag the box (``reason`` is the optional quick reason: healthy,
        restoration, artefact, other) or ``"cleared"`` to take the flag back. Taking it back on a done image
        sends the image back to ``in_progress``. Raises ``UnknownBox`` (a project without boxes has none) and
        ``ValueError`` for another decision.
        """
        with self._uow() as work:
            found = find_project(work, self._data, project, lock=True)
            key = work.images.image_of_box(found.project_id, box_id)
            task = work.images.get(found.project_id, key, has_boxes=found.has_boxes)
            task.decide_box(box_id, decision, reason, annotator, self._clock.now())
            work.images.save(task)
            work.commit()
        return [box_view(state) for state in task.box_states()]

    # ----------------------------------------------------------------------- the pieces

    def _place(self, task: ImageTask, png: bytes, offset_xy: tuple[int, int]) -> Mask:
        """Steps 2 and 3 of ``create``: measure the PNG, decode it, and put it in the pixels of the original.

        It touches no database: ``task`` only lends the image's size, which is fixed. Raises ``CropTooLarge``,
        ``InvalidMask`` and ``EmptyMask``.
        """
        limit_width, limit_height = display_size(task.width, task.height)
        width, height = self._codec.png_size(png)           # the header only: nothing is decoded yet
        if width > limit_width or height > limit_height:
            raise CropTooLarge(f"the drawing is {width} x {height} pixels, larger than the display image "
                               f"({limit_width} x {limit_height})")
        crop = self._codec.decode(png)
        return Mask.place(crop, offset_xy, task.display_scale, (task.width, task.height))

    def _amend(self, project: str, annotation_id: int,
               edit: Callable[[ImageTask, LabelCatalog, datetime], Annotation]) -> dict:
        """The shape of every change to an annotation that exists: lock, find its image, change, save, commit.

        An annotation does not say which image it is on, so the repository is asked (``UnknownAnnotation`` for a
        number the project does not have). ``edit`` is given the image, the project's labels and the moment, and
        returns the annotation it changed; if it raises, nothing is saved. Returns the annotation as a view.
        """
        with self._uow() as work:
            found = find_project(work, self._data, project, lock=True)
            key = work.images.image_of_annotation(found.project_id, annotation_id)
            catalog = work.labels.get(found.project_id)
            task = work.images.get(found.project_id, key, has_boxes=found.has_boxes)
            annotation = edit(task, catalog, self._clock.now())
            work.images.save(task)
            work.commit()
        return annotation_view(annotation, key, catalog)

"""Images: the work on one X-ray, kept consistent by a single object, the ``ImageTask``.

The expert works on one image at a time, and everything done to it has to stay in step: its
*status* (to do, in progress, done, skipped), the *reference boxes* to review, the *verdicts* on
those boxes, and the *annotations* drawn on it, each with the history of its versions. Facts that
must agree with one another need one keeper, and here it is ``ImageTask``.

What an aggregate is
--------------------

Some facts belong together so closely that a rule is about the group and not about any one of
them. "An image can be finished only when every one of its boxes has an annotation or is flagged
as wrong" mentions the status, the boxes, the verdicts and the annotations in one breath, and no
single annotation can check it alone. Domain-driven design calls such a group an *aggregate* and
gives it one *root*, the only object that the rest of the program talks to. The other members are
reached through the root and changed only by the root's methods::

    ImageTask                  the root: one per image
        Annotation             an entity: it has a number, and it changes over time
            AnnotationVersion  a value: one line of its history, never changed
        ReferenceBox           a value: a box to review, never changed
        BoxDecision            a value: one verdict on a box, never changed

A use case loads one ``ImageTask`` (the repository builds it from the database), calls one of its
methods and saves it. It does not reach in to set a status or to edit an annotation. That is the
point of the design: the rules are in the methods, so no caller can break one by forgetting to
check it.

Why this group
--------------

The boundary is drawn where the rules are. Every rule below is about one image, so one image is
what a use case loads, changes and saves together, in one unit of work (a step that saves
everything or nothing) and, under the project's lock, one use case at a time. Annotations of
different images never constrain one another, so they are not in the same group, and opening an
image does not mean loading the project. What lies outside the boundary is checked outside it, by
the use case: that the label exists (the ``LabelCatalog`` is another aggregate), that a label in
use is not deleted, that a ``client_uuid`` was not saved before on another image.

What this aggregate guards
--------------------------

1. **Status.** ``open`` moves a new or a skipped image to ``in_progress``; an image that is
   ``done`` stays done when it is opened for review. ``skip`` and ``finish`` set ``skipped`` and
   ``done``. The annotator is replaced on every change. A time stamp is only ever set, never
   cleared: ``opened_at`` the first time the image is in progress, ``done_at`` and ``skipped_at``
   every time.
2. **Time.** ``add_time`` counts at most 120 seconds for each report, and nothing for a negative
   number or one that is not a number, so that a tablet left on a table cannot add hours.
3. **Versions.** Every change to an annotation (the drawing, the label, the unsure flag, the
   links, the deletion) is based on the version the caller was looking at, ``base_version``. If
   the annotation has moved on since (another tab, another iPad, a double tap that arrived twice)
   the change is refused with ``VersionConflict``, which says the current version, and nothing is
   changed. Otherwise the change adds exactly one version, even if it changes nothing: the
   history is a record of saves. Version 1 is the creation.
4. **Nothing is lost.** Deleting is soft: the annotation stays, deleted, with its links and its
   history, and it can still be updated (it stays deleted). Versions, verdicts and masks are only
   ever added.
5. **Links.** A new drawing is linked to the box that holds most of it (``auto_link``), unless the
   expert set the links by hand (``links_manual``). ``set_links`` takes only boxes of this image
   (``UnknownBox``). ``source`` follows the links: ``None`` in a project without boxes, ``"box"``
   for an annotation that is linked and ``"expert_added"`` for one that is not.
6. **Done means resolved.** A box is resolved by a link from an annotation that is not deleted,
   or by a ``wrong_box`` verdict. ``finish`` is refused (``UnresolvedBoxes``) while a box is not.
   A done image stays done when it is opened to be corrected, so a change that leaves a box open
   (deleting or unlinking the only annotation of a box, drawing it somewhere else, taking back a
   flag) sends the image back to ``in_progress``. The methods that can do that all end with the
   same private check, ``_reopen_if_unresolved``, so the rule is written once.
7. **A mask is written once.** A version that draws carries the new mask (``new_mask``) and the
   annotation's ``mask_id`` is cleared until the repository has stored it; a version that does
   not draw has ``new_mask=None`` and the annotation keeps its ``mask_id``, which is how a change
   of label does not copy a picture.

**Notes for the repository.** The aggregate has no database and writes nothing. Each change leaves
a note: ``Annotation.pending_versions`` for the versions to add to the history, and
``ImageTask.pending_decisions`` for the verdicts. The repository writes the notes and clears the
lists, and the aggregate never reads history back: the current state is on the annotation itself.
A new annotation has no number (``annotation_id`` is ``None``) until the repository gives one.

**Time.** A method that needs the time is given ``now``, a ``datetime`` in UTC that knows its time
zone. The domain never reads the clock (see ``domain/__init__.py``).

An image with two boxes, ``img_a_b00`` and ``img_a_b01``, is worked on like this::

    task.open("pai", now)                                   # "in_progress"
    task.add_annotation(client_uuid="a1", mask=mask, label_id=1, unsure=False,
                        annotator="pai", now=now, active_seconds=12.0, stroke_count=3)
    task.unresolved_boxes()                                 # ["img_a_b01"]: the drawing is in b00
    task.finish("pai", now)                                 # raises UnresolvedBoxes(["img_a_b01"])
    task.decide_box("img_a_b01", "wrong_box", "artefact", "pai", now)
    task.finish("pai", now)                                 # the image is done
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime

from annotator.domain import geometry
from annotator.domain.boxes import (
    DECISIONS,
    WRONG_BOX,
    BoxDecision,
    BoxState,
    ReferenceBox,
    auto_link,
)
from annotator.domain.errors import (
    UnknownAnnotation,
    UnknownBox,
    UnresolvedBoxes,
    VersionConflict,
)
from annotator.domain.geometry import BBox
from annotator.domain.masks import Mask

# The values of ``ImageTask.status``. (The database refuses any other.)
STATUSES = ("todo", "in_progress", "done", "skipped")

# While an image is open the iPad reports the time spent on it every 30 seconds (and the client
# itself never reports more than 60). This is the most that one report counts for here, a second
# safety net, so that a tablet left on the table or a report gone wrong cannot add hours.
MAX_SECONDS_PER_CALL = 120

# The values of ``Annotation.source`` besides ``None`` (a project without boxes).
SOURCE_BOX = "box"
SOURCE_EXPERT_ADDED = "expert_added"


@dataclass(frozen=True)
class AnnotationVersion:
    """One line of an annotation's history: what it was at a version, and who saved it when.

    ``version`` is the number of the line (1 is the creation). ``label_id``, ``unsure``,
    ``deleted`` and ``linked_boxes`` are what the annotation looked like at that version.
    ``annotator`` is the person who saved it and ``saved_at`` when; ``active_seconds`` and
    ``stroke_count`` are the work that went into this version alone (the annotation holds the
    totals).

    ``new_mask`` is the drawing, and is set only when this version drew a new one. A version that
    changed only the label, the flag, the links or the deletion has ``new_mask=None``: its mask is
    the one the annotation already had. A line of history is never changed, so this is frozen.
    """

    version: int
    label_id: int
    unsure: bool
    deleted: bool
    linked_boxes: tuple[str, ...]
    annotator: str | None
    saved_at: datetime
    active_seconds: float
    stroke_count: int
    new_mask: Mask | None


@dataclass
class Annotation:
    """One thing the expert outlined on the image: its mask, its label, its links and its state.

    * ``annotation_id`` is the number, ``None`` until the repository saves the annotation.
      ``client_uuid`` is made up by the iPad for each new drawing, so that a Save sent twice is
      one annotation (the use case looks for it before adding).
    * ``label_id`` is the label's number and never its name, so that renaming a label changes it
      everywhere. ``annotator`` is the author who created it; each version says who saved it.
    * ``source`` is ``"box"`` when the annotation is linked to a box, ``"expert_added"`` when the
      project has boxes and it is linked to none, and ``None`` in a project without boxes.
      ``linked_boxes`` are the box ids, sorted, and ``links_manual`` says that the expert set
      them by hand, so drawing again does not choose the box again.
    * ``unsure`` is the expert's flag, and ``deleted`` a soft delete: the annotation stays.
    * ``mask_id`` is the stored mask, ``None`` until the repository has stored the drawing, and
      ``bbox`` and ``area`` are the mask's box and its number of pixels.
    * ``created_at`` and ``updated_at`` are moments in UTC, and ``active_seconds`` and
      ``stroke_count`` the work done over all its versions.
    * ``version`` counts the saves, and ``pending_versions`` are the new lines of its history,
      written by the repository and then cleared.

    An annotation is an entity of the ``ImageTask`` aggregate: it is told apart by its number, and
    it changes only through the task's methods.
    """

    annotation_id: int | None
    client_uuid: str
    label_id: int
    annotator: str | None
    source: str | None
    unsure: bool
    deleted: bool
    links_manual: bool
    linked_boxes: tuple[str, ...]
    mask_id: int | None
    bbox: BBox
    area: int
    created_at: datetime
    updated_at: datetime
    active_seconds: float
    stroke_count: int
    version: int
    pending_versions: list[AnnotationVersion] = field(default_factory=list)


@dataclass
class ImageTask:
    """The work on one image: its status, its boxes and verdicts, and its annotations.

    * The image: ``image_id`` (``None`` until saved), ``key`` (the file name without its
      extension, the image's id in the expert API), ``file_name``, and ``width`` and ``height``
      of the original, read once when the image was registered. ``queue_group`` and
      ``queue_rank`` are where the project's queue puts it; the task only holds them.
      ``file_missing`` says that the file has gone from the folder.
    * The work: ``status`` (one of ``STATUSES``), the ``annotator`` who made the last change to
      it, ``opened_at``, ``done_at`` and ``skipped_at``, and ``active_seconds``, the time the
      expert has really spent on the image.
    * The boxes: ``has_boxes`` says whether the *project* has boxes (an image of such a project
      can have none), ``boxes`` are the image's boxes in the order of the boxes file,
      ``latest_decisions`` the latest verdict on each box that has one, and
      ``pending_decisions`` the new verdicts, written by the repository and then cleared.
    * ``annotations`` are all the annotations of the image, the deleted ones included. The ones
      the repository has not saved yet have no number.

    The constructor refuses what could not be true: a status that does not exist, two boxes with
    one id, boxes in a project that has none, a verdict about something that is not a box of the
    image, and two annotations with one number (``ValueError``). The repository builds a task
    from rows that were checked when they were written, so this never fires in normal use.
    """

    image_id: int | None
    key: str
    file_name: str
    width: int
    height: int
    queue_group: str
    queue_rank: int
    file_missing: bool
    status: str
    annotator: str | None
    opened_at: datetime | None
    done_at: datetime | None
    skipped_at: datetime | None
    active_seconds: float
    has_boxes: bool
    boxes: tuple[ReferenceBox, ...]
    latest_decisions: dict[str, BoxDecision] = field(default_factory=dict)
    pending_decisions: list[BoxDecision] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}; "
                             f"the statuses are {', '.join(STATUSES)}")
        self.boxes = tuple(self.boxes)
        box_ids: set[str] = set()
        for box in self.boxes:
            if box.box_id in box_ids:
                raise ValueError(f"the image has the box {box.box_id!r} twice: box ids are unique")
            box_ids.add(box.box_id)
        if self.boxes and not self.has_boxes:
            raise ValueError("the project has no boxes, but this image is given some")
        for box_id, decision in self.latest_decisions.items():
            if decision.box_id != box_id:
                raise ValueError(f"the decision kept for {box_id!r} is about the box "
                                 f"{decision.box_id!r}")
            if box_id not in box_ids:
                raise ValueError(f"there is a decision about {box_id!r}, which is not a box of "
                                 f"this image")
        numbers: set[int] = set()
        for annotation in self.annotations:
            if annotation.annotation_id is None:
                continue
            if annotation.annotation_id in numbers:
                raise ValueError(f"two annotations have the number {annotation.annotation_id}")
            numbers.add(annotation.annotation_id)

    @property
    def display_scale(self) -> float:
        """By what factor the image is shrunk to be shown on the iPad, at most 1 (see geometry)."""
        return geometry.display_scale(self.width, self.height)

    # ----------------------------------------------------------------------- the work

    def open(self, annotator: str, now: datetime) -> str:
        """The expert starts working on the image. Returns the status it has afterwards.

        A new (``todo``) or skipped image becomes ``in_progress`` for ``annotator``. An image that
        is ``done`` (opened from the review list) stays done, with the annotator and the time it
        had, and one that is already in progress is left alone too, who and when included.
        """
        if self.status in ("todo", "skipped"):
            self._set_status("in_progress", annotator, now)
        return self.status

    def skip(self, annotator: str, now: datetime) -> None:
        """Put the image aside; it comes back after the others. ``skipped_at`` is set every time.

        As in v1, any image can be skipped, a done one too. Offering only the moves that make
        sense is for the screens.
        """
        self._set_status("skipped", annotator, now)

    def finish(self, annotator: str, now: datetime) -> None:
        """Mark the image done, if every one of its boxes is resolved.

        Raises ``UnresolvedBoxes``, which lists the boxes that are not, and then changes nothing.
        ``done_at`` is set every time, so finishing an image again stamps the time again.
        """
        unresolved = self.unresolved_boxes()
        if unresolved:
            raise UnresolvedBoxes(unresolved)
        self._set_status("done", annotator, now)

    def add_time(self, seconds: float) -> None:
        """Add the time the expert spent on the image since the last report.

        The iPad reports every 30 seconds or so while the image is open and in use. Each report
        counts for between 0 and ``MAX_SECONDS_PER_CALL`` (120) seconds: a longer time is cut to
        120, and a negative one, or one that is not a number, counts for 0. The limit is on each
        report, not on the total.
        """
        # "seconds > 0" is false for NaN, as every comparison with NaN is, so NaN counts for 0 too.
        counted = float(min(seconds, MAX_SECONDS_PER_CALL)) if seconds > 0 else 0.0
        self.active_seconds += counted

    # ----------------------------------------------------------------------- the annotations

    def add_annotation(self, *, client_uuid: str, mask: Mask, label_id: int, unsure: bool,
                       annotator: str, now: datetime, active_seconds: float,
                       stroke_count: int) -> Annotation:
        """Add a new annotation, as version 1, and return it. It has no number until it is saved.

        ``mask`` is the drawing, already placed in the pixels of the original image. In a project
        with boxes it is linked to the box that holds most of it, if there is one
        (``boxes.auto_link``), and the ``source`` is then ``"box"``; otherwise it is
        ``"expert_added"``. In a project without boxes the ``source`` is ``None``.
        ``active_seconds`` and ``stroke_count`` are the time and the strokes it took (time that
        makes no sense counts for 0).

        Raises ``ValueError`` for a blank ``client_uuid``, which would make every such save "the
        same drawing" as the one before. That a label with this number exists, and that no
        annotation has this ``client_uuid`` already, are for the use case to check.
        """
        if not isinstance(client_uuid, str) or not client_uuid.strip():
            raise ValueError("client_uuid is required: it is what makes a repeated save the same "
                             "save")
        seconds, strokes = _effort(active_seconds, stroke_count)
        links = self._auto_links(mask)
        # Version 1 is recorded like every other version: the annotation starts at version 0,
        # "nothing saved", and recording adds the first line of its history.
        annotation = Annotation(
            annotation_id=None, client_uuid=client_uuid, label_id=label_id, annotator=annotator,
            source=self._source(links), unsure=bool(unsure), deleted=False, links_manual=False,
            linked_boxes=links, mask_id=None, bbox=mask.bbox, area=mask.area,
            created_at=now, updated_at=now, active_seconds=0.0, stroke_count=0, version=0)
        self._record_version(annotation, annotator, now, seconds, strokes, new_mask=mask)
        self.annotations.append(annotation)
        return annotation

    def update_annotation(self, annotation_id: int, base_version: int, annotator: str,
                          now: datetime, *, mask: Mask | None = None,
                          label_id: int | None = None, unsure: bool | None = None,
                          active_seconds: float = 0.0, stroke_count: int = 0) -> Annotation:
        """Change an annotation, as a new version, and return it.

        ``base_version`` is the version the caller is looking at. Only what is given changes:

        * ``mask`` is a new drawing. The annotation takes its box and area, its ``mask_id`` is
          cleared until the repository has stored the new mask, and, unless the links were set by
          hand (``links_manual``), the box is chosen again for the new drawing, and so is
          ``source``;
        * ``label_id`` is a new label, and ``unsure`` a new value of the flag.

        ``active_seconds`` and ``stroke_count`` are the time and the strokes of *this* change, and
        are added to the totals. Every call that is accepted makes a version, even one that gives
        nothing new: it is a request to save, and the history is a record of saves. A deleted
        annotation can be updated too, and it stays deleted.

        Raises ``UnknownAnnotation`` and ``VersionConflict`` (``base_version`` is not the current
        version), and then changes nothing. That the label exists is for the use case to check.
        """
        annotation = self._at_version(annotation_id, base_version)
        seconds, strokes = _effort(active_seconds, stroke_count)
        if label_id is not None:
            annotation.label_id = label_id
        if unsure is not None:
            annotation.unsure = bool(unsure)
        if mask is not None:
            annotation.mask_id = None
            annotation.bbox = mask.bbox
            annotation.area = mask.area
            if not annotation.links_manual:
                annotation.linked_boxes = self._auto_links(mask)
                annotation.source = self._source(annotation.linked_boxes)
        self._record_version(annotation, annotator, now, seconds, strokes, new_mask=mask)
        self._reopen_if_unresolved(annotator, now)
        return annotation

    def delete_annotation(self, annotation_id: int, base_version: int, annotator: str,
                          now: datetime) -> Annotation:
        """Delete an annotation, softly, as a new version, and return it with ``deleted`` true.

        The annotation, its history, its mask and its links stay; it is left out of
        ``live_annotations`` and stops resolving its boxes. Raises ``UnknownAnnotation`` and
        ``VersionConflict`` as ``update_annotation`` does.
        """
        annotation = self._at_version(annotation_id, base_version)
        annotation.deleted = True
        self._record_version(annotation, annotator, now, 0.0, 0, new_mask=None)
        self._reopen_if_unresolved(annotator, now)
        return annotation

    def set_links(self, annotation_id: int, base_version: int, box_ids: Iterable[str],
                  annotator: str, now: datetime) -> Annotation:
        """Set by hand the boxes an annotation is linked to, as a new version, and return it.

        ``box_ids`` replaces the links the annotation has (an empty list takes them all away);
        the order does not matter and an id given twice counts once. The annotation becomes
        ``links_manual``, so that drawing it again does not choose the box again, and its
        ``source`` becomes ``"box"`` if it has links and ``"expert_added"`` if it has none
        (``None`` in a project without boxes). The drawing is not changed.

        Raises ``UnknownBox`` for an id that is not a box of this image (and nothing is changed,
        even if other ids were good), and ``UnknownAnnotation`` and ``VersionConflict`` as
        ``update_annotation`` does. The version is looked at first, as in v1.
        """
        annotation = self._at_version(annotation_id, base_version)
        wanted = tuple(sorted(set(box_ids)))
        on_the_image = {box.box_id for box in self.boxes}
        for box_id in wanted:
            if box_id not in on_the_image:
                raise UnknownBox(box_id)
        annotation.links_manual = True
        annotation.linked_boxes = wanted
        annotation.source = self._source(wanted)
        self._record_version(annotation, annotator, now, 0.0, 0, new_mask=None)
        self._reopen_if_unresolved(annotator, now)
        return annotation

    # ----------------------------------------------------------------------- the boxes

    def decide_box(self, box_id: str, decision: str, reason: str | None, annotator: str,
                   now: datetime) -> None:
        """Record the expert's verdict on a box of this image.

        ``decision`` is ``"wrong_box"`` to flag the box (``reason`` is the optional quick reason:
        healthy, restoration, artefact, other) or ``"cleared"`` to take the flag back. The verdict
        becomes the box's latest and is added to ``pending_decisions``; the earlier ones stay in
        the history. The box is resolved while its latest decision is ``wrong_box``.

        Raises ``ValueError`` for a decision that is not in ``DECISIONS`` and ``UnknownBox`` for a
        box that is not on this image. Nothing is recorded in either case.
        """
        if decision not in DECISIONS:
            raise ValueError(f"unknown decision {decision!r}; the decisions are "
                             f"{', '.join(DECISIONS)}")
        if not any(box.box_id == box_id for box in self.boxes):
            raise UnknownBox(box_id)
        verdict = BoxDecision(box_id, decision, reason, annotator, now)
        self.latest_decisions[box_id] = verdict
        self.pending_decisions.append(verdict)
        self._reopen_if_unresolved(annotator, now)

    # ----------------------------------------------------------------------- questions

    def annotation(self, annotation_id: int) -> Annotation:
        """The annotation with this number, deleted or not. Raises ``UnknownAnnotation``.

        Only an annotation that has been saved has a number, so one that is still new cannot be
        found this way. An image has a handful of annotations, so the list is simply searched.
        """
        if annotation_id is not None:
            for annotation in self.annotations:
                if annotation.annotation_id == annotation_id:
                    return annotation
        raise UnknownAnnotation(annotation_id)

    def live_annotations(self) -> list[Annotation]:
        """The annotations that are not deleted: the saved ones by number, then the new ones.

        The new ones (no number yet) come in the order they were added. The list is a copy: the
        task's own ``annotations`` are left as they are.
        """
        live = [annotation for annotation in self.annotations if not annotation.deleted]
        saved = sorted((a for a in live if a.annotation_id is not None),
                       key=lambda annotation: annotation.annotation_id)
        new = [annotation for annotation in live if annotation.annotation_id is None]
        return saved + new

    def box_states(self) -> list[BoxState]:
        """The state of every box of the image, in the order of the boxes file.

        An image without boxes gets an empty list; no error is raised for it. A box is resolved
        if an annotation that is not deleted is linked to it, whether or not that annotation has
        a number yet, or if its latest decision is ``wrong_box``.
        """
        settled: set[str] = set()
        numbers: dict[str, list[int]] = {}
        for annotation in self.live_annotations():       # the saved ones come by number
            for box_id in annotation.linked_boxes:
                settled.add(box_id)
                if annotation.annotation_id is not None:
                    numbers.setdefault(box_id, []).append(annotation.annotation_id)
        states = []
        for box in self.boxes:
            decision = self.latest_decisions.get(box.box_id)
            verdict = decision.decision if decision is not None else None
            states.append(BoxState(
                box=box, decision=verdict, linked_annotations=numbers.get(box.box_id, []),
                resolved=box.box_id in settled or verdict == WRONG_BOX))
        return states

    def unresolved_boxes(self) -> list[str]:
        """The ids of the boxes that are not resolved yet, in the order of the boxes file.

        An image can be finished when this is empty (an image without boxes is always empty).
        """
        return [state.box.box_id for state in self.box_states() if not state.resolved]

    # ----------------------------------------------------------------------- the rules, once

    def _set_status(self, status: str, annotator: str, now: datetime) -> None:
        """Move the image to ``status``, made by ``annotator``: the one place a status changes.

        The annotator is replaced. The time is stamped as ``opened_at`` the first time the image
        becomes ``in_progress``, as ``done_at`` each time it becomes ``done`` and as
        ``skipped_at`` each time it becomes ``skipped``. A time is only ever stamped, never
        cleared: an image that is opened again keeps its ``opened_at``, one that is done after
        having been skipped keeps its ``skipped_at``, and one that is sent back keeps its
        ``done_at``. So ``done_at`` and ``skipped_at`` say when the image last became ``done`` or
        ``skipped``, and only mean something while ``status`` is that.
        """
        self.status = status
        self.annotator = annotator
        if status == "in_progress" and self.opened_at is None:
            self.opened_at = now
        elif status == "done":
            self.done_at = now
        elif status == "skipped":
            self.skipped_at = now

    def _reopen_if_unresolved(self, annotator: str, now: datetime) -> None:
        """Send a done image back to the queue if one of its boxes is not resolved any more.

        "Done" promises that every box is resolved, and an image opened to be corrected stays done
        while the expert works on it. A correction that opens a box again makes the promise false,
        so the image becomes ``in_progress`` for ``annotator``, who made the change (``done_at``
        stays as it was), and "Image done" confirms it again. An image that is not done is left
        as it is. Every method that can leave a box open ends by calling this.
        """
        if self.status == "done" and self.unresolved_boxes():
            self._set_status("in_progress", annotator, now)

    def _at_version(self, annotation_id: int, base_version: int) -> Annotation:
        """The annotation that is at ``base_version``; the first thing a change looks at.

        Raises ``UnknownAnnotation``, or ``VersionConflict`` if the annotation is at another
        version. Nothing has been changed by then.
        """
        annotation = self.annotation(annotation_id)
        if annotation.version != base_version:
            raise VersionConflict(annotation.version)
        return annotation

    def _record_version(self, annotation: Annotation, annotator: str, now: datetime,
                        seconds: float, strokes: int, *, new_mask: Mask | None) -> None:
        """Make the version after the annotation's current one, and note it for the repository.

        Call it after the change has been made to the annotation: the new line of history says
        what the annotation looks like now. ``seconds`` and ``strokes`` are the work of this
        version alone and are added to the totals; ``new_mask`` is the drawing, if this version
        drew one.
        """
        annotation.version += 1
        annotation.updated_at = now
        annotation.active_seconds += seconds
        annotation.stroke_count += strokes
        annotation.pending_versions.append(AnnotationVersion(
            version=annotation.version, label_id=annotation.label_id, unsure=annotation.unsure,
            deleted=annotation.deleted, linked_boxes=annotation.linked_boxes, annotator=annotator,
            saved_at=now, active_seconds=seconds, stroke_count=strokes, new_mask=new_mask))

    def _auto_links(self, mask: Mask) -> tuple[str, ...]:
        """The boxes to link a new drawing to: the one box that ``auto_link`` chooses, or none."""
        box_id = auto_link(mask, self.boxes)
        return () if box_id is None else (box_id,)

    def _source(self, links: tuple[str, ...]) -> str | None:
        """``source`` for an annotation with these links: see ``Annotation``."""
        if not self.has_boxes:
            return None
        return SOURCE_BOX if links else SOURCE_EXPERT_ADDED


def _effort(active_seconds: float, stroke_count: int) -> tuple[float, int]:
    """The time and the strokes to add up: what makes no sense (negative, infinite, NaN) is 0."""
    seconds = float(active_seconds)
    return (seconds if math.isfinite(seconds) and seconds > 0 else 0.0,
            max(0, int(stroke_count)))

"""The read queries: what the screens show, read straight from the tables.

The screens ask questions that cross aggregates: how many boxes of a project are resolved, which
images are left and in what order, which labels the expert used last. Loading every ``ImageTask`` of
a project to count its boxes would build thousands of objects for one number, so these answers are
read with one SELECT each, directly, and handed back as plain dictionaries, ready to be sent as
JSON.

They only read, and they take no lock. Each opens a connection of its own, reads what is committed
at that moment (PostgreSQL's READ COMMITTED), and never waits for a write in progress. That is also
why no command uses them to decide anything: a command reads what it decides on through a
repository, under the project's lock, where the answer cannot change before it is done. A query's
answer may be a moment old, which a screen does not mind.

The rules they count by are the domain's, written once more in SQL where the counting happens in
the database (a box is resolved when an annotation that is not deleted is linked to it, or when its
latest verdict is ``wrong_box``), or applied in Python to what was read (the order of the queue is
``domain.queue.work_queue`` itself). The tests check that both agree with the domain.

**Every table is read in one pass.** A count that asks a question row by row ("what is the latest
verdict on *this* box?") is a subquery that PostgreSQL runs once for every row, and that reads the
verdicts again each time: its time grows with the boxes *times* the verdicts, so a page gets slower
the more the expert works. Here the questions are asked of whole tables instead: the latest verdict
of every box at once (``DISTINCT ON``), the counts of every project at once (``GROUP BY``), and the
answers are matched to their rows with joins, which PostgreSQL does by hashing. The time then grows
with the number of rows, whatever it is. A test reads the plans to keep it that way.

What each query answers::

    progress(project_id)          {images_total, images_done, boxes_total, boxes_resolved}
    work_queue(project_id)        ["img_c", "img_a", ...]: the keys of the images left, in order
    review_list(project_id)       [{image_id, done_at}]: the finished images, the latest first
    label_listing(project_id)     [{label_id, name, color, n_uses}]: in the label picker's order
    mask_png(project_id, a)       (PNG bytes, BBox): the current drawing of an annotation
    project_summaries()           one dictionary per project, for the admin's list

Times are text in the JSON time format, ``2026-10-11T14:03:22.123+00:00``: UTC, with milliseconds.
Text is sorted by the codes of its characters (``COLLATE "C"``), as Python sorts, and not by the
rules of the database's language, which depend on how the server was set up and may put ``alpha``
before ``Beta`` or overlook a ``_``.
"""

from datetime import datetime, timezone

from sqlalchemy import DateTime, Engine, and_, func, or_, select
from sqlalchemy.dialects.postgresql import distinct_on

from annotator.domain import queue
from annotator.domain.boxes import WRONG_BOX
from annotator.domain.errors import UnknownAnnotation
from annotator.domain.geometry import BBox
from annotator.infrastructure import mappers
from annotator.infrastructure.orm import (
    AnnotationRow,
    BoxDecisionRow,
    BoxLinkRow,
    ImageRow,
    LabelRow,
    MaskRow,
    ProjectRow,
    ReferenceBoxRow,
)

# The status of a finished image (``domain.images.STATUSES``).
DONE = "done"


def _json_time(moment: datetime | None) -> str | None:
    """A time as the JSON answers write it: UTC, with milliseconds. ``None`` stays ``None``."""
    return None if moment is None else moment.astimezone(timezone.utc).isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- the rules, in SQL
#
# The pieces the queries are built from (see "Every table is read in one pass" above).

# A moment: the type of what GREATEST and MAX give back when they compare moments.
_MOMENT = DateTime(timezone=True)


def _count(row_class, project_id: int, *conditions):
    """How many rows of ``row_class`` the project has that meet ``conditions``, as a subquery.

    It does not depend on the query around it, so PostgreSQL runs it once (an *InitPlan*).
    """
    return (select(func.count()).select_from(row_class)
            .where(row_class.project_id == project_id, *conditions)
            .scalar_subquery())


def _boxes():
    """Every reference box and whether it is resolved: a table of ``(project_id, box_id, resolved)``.

    A box is resolved when an annotation that is not deleted is linked to it, or when its latest
    verdict is ``wrong_box`` (``domain/boxes.py``). Two tables are made for that, each in one pass,
    and joined to the boxes:

    * ``live_links``: the boxes that an annotation that is not deleted is linked to (``DISTINCT``:
      a box can have several such annotations, and it must still count once);
    * ``latest_verdicts``: the latest verdict on each box that has one. ``DISTINCT ON`` keeps the
      first row of each box in the order given, and ``decision_id DESC`` puts the latest first; it
      is the rule that ``ImageTaskRepository.get`` reads the verdicts of one image with.

    The joins are ``LEFT`` joins, so a box with neither still has its row, with NULLs.
    ``IS NOT DISTINCT FROM`` is ``=`` that says *false*, not NULL, for a box with no verdict, so
    ``resolved`` is always true or false.
    """
    live_links = (select(BoxLinkRow.project_id, BoxLinkRow.box_id)
                  .join(AnnotationRow, AnnotationRow.annotation_id == BoxLinkRow.annotation_id)
                  .where(AnnotationRow.deleted.is_(False))
                  .distinct()
                  .subquery("live_links"))
    latest_verdicts = (select(BoxDecisionRow.project_id, BoxDecisionRow.box_id, BoxDecisionRow.decision)
                       .ext(distinct_on(BoxDecisionRow.project_id, BoxDecisionRow.box_id))
                       .order_by(BoxDecisionRow.project_id, BoxDecisionRow.box_id,
                                 BoxDecisionRow.decision_id.desc())
                       .subquery("latest_verdicts"))
    resolved = or_(live_links.c.box_id.is_not(None),
                   latest_verdicts.c.decision.is_not_distinct_from(WRONG_BOX))
    return (select(ReferenceBoxRow.project_id, ReferenceBoxRow.box_id, resolved.label("resolved"))
            .outerjoin(live_links, and_(live_links.c.project_id == ReferenceBoxRow.project_id,
                                        live_links.c.box_id == ReferenceBoxRow.box_id))
            .outerjoin(latest_verdicts, and_(latest_verdicts.c.project_id == ReferenceBoxRow.project_id,
                                             latest_verdicts.c.box_id == ReferenceBoxRow.box_id))
            .subquery("boxes"))


# --------------------------------------------------------------------------- the queries


class SqlQueries:
    """The read queries on PostgreSQL (port: ``Queries``). Each method opens its own connection."""

    def __init__(self, engine: Engine):
        self._engine = engine

    def _read(self, statement):
        """Every row ``statement`` gives, read on a connection that goes back to the pool at once."""
        with self._engine.connect() as connection:
            return connection.execute(statement).all()

    def progress(self, project_id: int) -> dict:
        """``{images_total, images_done, boxes_total, boxes_resolved}``, in one SELECT.

        Four counts, each a subquery that PostgreSQL runs once. The resolved boxes are counted
        among the project's rows of ``_boxes()``. This is asked each time an image is opened,
        finished or skipped, so it must stay quick however much work the project holds.
        """
        boxes = _boxes()
        resolved = (select(func.count()).select_from(boxes)
                    .where(boxes.c.project_id == project_id, boxes.c.resolved)
                    .scalar_subquery())
        (row,) = self._read(select(
            _count(ImageRow, project_id).label("images_total"),
            _count(ImageRow, project_id, ImageRow.status == DONE).label("images_done"),
            _count(ReferenceBoxRow, project_id).label("boxes_total"),
            resolved.label("boxes_resolved")))
        return {"images_total": row.images_total, "images_done": row.images_done,
                "boxes_total": row.boxes_total, "boxes_resolved": row.boxes_resolved}

    def work_queue(self, project_id: int) -> list[str]:
        """The images left to do, in the domain's order: one SELECT, then ``queue.work_queue``.

        The order is not written again in SQL: the rows are read as they come, and the domain's own
        rule puts them in order, so that the queue on the screen cannot drift from the rule.
        """
        rows = self._read(
            select(ImageRow.image_key, ImageRow.status, ImageRow.queue_rank, ImageRow.skipped_at)
            .where(ImageRow.project_id == project_id, ImageRow.status != DONE))
        return queue.work_queue(mappers.queue_entry_from_row(row) for row in rows)

    def review_list(self, project_id: int) -> list[dict]:
        """The finished images, ``[{image_id, done_at}]``: the one finished last first, ties by key."""
        rows = self._read(
            select(ImageRow.image_key, ImageRow.done_at)
            .where(ImageRow.project_id == project_id, ImageRow.status == DONE)
            .order_by(ImageRow.done_at.desc(), ImageRow.image_key.collate("C")))
        return [{"image_id": row.image_key, "done_at": _json_time(row.done_at)} for row in rows]

    def label_listing(self, project_id: int) -> list[dict]:
        """The labels in the order a picker wants them, each with its number of uses.

        The labels used most recently come first: the latest ``updated_at`` of the annotations that
        use each one. PostgreSQL puts NULLs *first* when sorting downwards, so the unused labels
        (no annotation, no time) are sent to the end explicitly with ``NULLS LAST``. Then the newer
        label first: by ``created_at``, and by number for labels made in the same instant.
        ``n_uses`` counts every annotation row, the deleted ones included.
        """
        last_used = func.max(AnnotationRow.updated_at)
        rows = self._read(
            select(LabelRow.label_id, LabelRow.name, LabelRow.color,
                   func.count(AnnotationRow.annotation_id).label("n_uses"))
            .select_from(LabelRow)
            .outerjoin(AnnotationRow, and_(AnnotationRow.project_id == LabelRow.project_id,
                                           AnnotationRow.label_id == LabelRow.label_id))
            .where(LabelRow.project_id == project_id)
            .group_by(LabelRow.project_id, LabelRow.label_id)
            .order_by(last_used.desc().nulls_last(), LabelRow.created_at.desc(), LabelRow.label_id.desc()))
        return [{"label_id": row.label_id, "name": row.name, "color": row.color, "n_uses": row.n_uses}
                for row in rows]

    def mask_png(self, project_id: int, annotation_id: int) -> tuple[bytes, BBox]:
        """The PNG of the annotation's current mask and its box; deleted annotations included.

        Raises ``UnknownAnnotation`` if the project has no annotation with this number.
        """
        rows = self._read(
            select(MaskRow.png, MaskRow.x0, MaskRow.y0, MaskRow.x1, MaskRow.y1)
            .join(AnnotationRow, and_(AnnotationRow.mask_id == MaskRow.mask_id,
                                      AnnotationRow.project_id == MaskRow.project_id))
            .where(AnnotationRow.project_id == project_id, AnnotationRow.annotation_id == annotation_id))
        if not rows:
            raise UnknownAnnotation(annotation_id)
        (row,) = rows
        return bytes(row.png), BBox(row.x0, row.y0, row.x1, row.y1)

    def project_summaries(self) -> list[dict]:
        """Every project with its counts, for the admin's list: one SELECT, sorted by name.

        Each table is counted for every project at once, in one pass (``GROUP BY project_id``),
        and the counts are joined to their project. A project that has no row in a table gets no
        row of counts from it, hence ``COALESCE(..., 0)``. Its last activity is the latest of the
        latest moments of its images (opened, finished, skipped), its annotations' last saves and
        its verdicts: ``GREATEST`` leaves out the NULLs, and is NULL only when nobody has worked on
        the project.
        """
        boxes = _boxes()
        images = (select(ImageRow.project_id,
                         func.count().label("total"),
                         func.count().filter(ImageRow.status == DONE).label("done"),
                         func.count().filter(ImageRow.file_missing).label("missing"),
                         func.max(func.greatest(ImageRow.opened_at, ImageRow.done_at, ImageRow.skipped_at,
                                                type_=_MOMENT)).label("latest"))
                  .group_by(ImageRow.project_id).subquery("images_per_project"))
        box_counts = (select(boxes.c.project_id,
                             func.count().label("total"),
                             func.count().filter(boxes.c.resolved).label("resolved"))
                      .group_by(boxes.c.project_id).subquery("boxes_per_project"))
        annotations = (select(AnnotationRow.project_id,
                              func.count().label("total"),
                              func.count().filter(AnnotationRow.deleted.is_(False)).label("live"),
                              func.max(AnnotationRow.updated_at).label("latest"))
                       .group_by(AnnotationRow.project_id).subquery("annotations_per_project"))
        verdicts = (select(BoxDecisionRow.project_id,
                           func.count().label("total"),
                           func.max(BoxDecisionRow.decided_at).label("latest"))
                    .group_by(BoxDecisionRow.project_id).subquery("verdicts_per_project"))

        def zero_if_none(count, name):
            return func.coalesce(count, 0).label(name)

        rows = self._read(
            select(ProjectRow.name, ProjectRow.archived, ProjectRow.created_at, ProjectRow.images_dir,
                   ProjectRow.boxes_file, ProjectRow.queue_file, ProjectRow.queue_order,
                   ProjectRow.queue_groups,
                   zero_if_none(images.c.total, "images_total"),
                   zero_if_none(images.c.done, "images_done"),
                   zero_if_none(images.c.missing, "images_missing"),
                   zero_if_none(box_counts.c.total, "boxes_total"),
                   zero_if_none(box_counts.c.resolved, "boxes_resolved"),
                   zero_if_none(annotations.c.live, "annotations"),
                   zero_if_none(annotations.c.total, "annotation_rows"),
                   zero_if_none(verdicts.c.total, "verdicts"),
                   func.greatest(images.c.latest, annotations.c.latest, verdicts.c.latest,
                                 type_=_MOMENT).label("last_activity"))
            .outerjoin(images, images.c.project_id == ProjectRow.project_id)
            .outerjoin(box_counts, box_counts.c.project_id == ProjectRow.project_id)
            .outerjoin(annotations, annotations.c.project_id == ProjectRow.project_id)
            .outerjoin(verdicts, verdicts.c.project_id == ProjectRow.project_id)
            .order_by(ProjectRow.name.collate("C")))
        return [_summary(row) for row in rows]


def _summary(row) -> dict:
    """One project's summary, from its row of ``project_summaries``."""
    return {
        "name": row.name, "archived": row.archived, "created_at": _json_time(row.created_at),
        "images_dir": row.images_dir, "boxes_file": row.boxes_file, "queue_file": row.queue_file,
        "queue_order": list(row.queue_order),
        # The queue file's groups are kept in a JSON object (jsonb), and PostgreSQL does not keep
        # the order of an object's keys. Sorted by name, the list at least has an order of its own.
        "groups": sorted(row.queue_groups),
        "images_total": row.images_total, "images_done": row.images_done,
        "images_missing": row.images_missing,
        "boxes_total": row.boxes_total, "boxes_resolved": row.boxes_resolved,
        "annotations": row.annotations,
        "last_activity": _json_time(row.last_activity),
        # The rule of ImageTaskRepository.project_has_work: no annotation, not even a deleted one,
        # and no verdict.
        "can_delete": row.annotation_rows == 0 and row.verdicts == 0,
    }

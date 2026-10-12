"""Mappers: the translation between the rows of the database and the objects of the domain.

The domain and the tables describe the same things in two shapes. A ``Project`` holds its queue
order as a tuple, the ``projects`` table as a JSON list. An ``Annotation`` knows the box and the area
of its drawing, while its row only knows the number of a ``masks`` row. An ``ImageTask`` is one
object, and its facts lie in six tables. The functions here translate, one kind of row at a time::

    project_from_row(row)          a row of ``projects``   ->  a Project        (when reading)
    project_values(project)        a Project               ->  the columns of its row, as a dict
                                                               (when writing)

and the same for labels, images, boxes, verdicts, annotations, their versions and masks. The
repositories (``repositories.py``) call them: they read rows, map them, and hand out domain objects;
they take domain objects, map them, and write the values.

Why the two are kept apart
--------------------------

SQLAlchemy could map the domain classes onto the tables directly, so that a ``Project`` *is* its row.
That would put the database inside the domain. The domain's classes would have to take the shapes
that suit the tables (lists rather than tuples, numbers rather than objects), they would carry
SQLAlchemy's bookkeeping with them, and changing an object would change the database at a moment of
the ORM's choosing. The rules of annotation would then be tied to one way of storing them, which is
what the layers exist to prevent (``domain/__init__.py``).

So each side keeps its own shape, and these plain functions are the only bridge. That costs some
lines and buys two things. Nothing is hidden: what is written to a table is exactly what a
``..._values`` function returns, written when the repository says so. And the domain stays free: it
holds a tuple where the table holds a list and a ``BBox`` where the table has four columns, and its
rules are tested without a database. The ``...Row`` classes of ``orm.py`` never leave infrastructure:
a repository maps every row it reads before it hands anything back.

Which columns a ``_values`` function gives
------------------------------------------

The columns that describe the object. A row that is only ever inserted (a history row, a verdict, a
new image) gets every column, its keys included. A row that is also updated (a project, a label, an
annotation) leaves out the keys that place it, its own number and its project's: the repository adds
them to an insert and uses them to find the row of an update.

Times
-----

psycopg returns a ``timestamptz`` as a ``datetime`` in the time zone that the connection is set to,
which depends on how the server was set up. The domain works in UTC, so every time read is turned
into UTC here (``utc``); it is the same moment either way.
"""

from collections.abc import Iterable
from datetime import datetime, timezone

from sqlalchemy import Row

from annotator.application.ports import NewBox, NewImage, RegisteredImage
from annotator.domain.boxes import BoxDecision, ReferenceBox
from annotator.domain.geometry import BBox
from annotator.domain.images import Annotation, AnnotationVersion, ImageTask
from annotator.domain.labels import Label, LabelCatalog
from annotator.domain.masks import Mask
from annotator.domain.projects import Project
from annotator.domain.queue import QueueEntry, QueuePosition
from annotator.infrastructure.orm import (
    AnnotationRow,
    BoxDecisionRow,
    ImageRow,
    LabelRow,
    ProjectRow,
    ReferenceBoxRow,
)
from annotator.infrastructure.png_codec import encode_mask_png


def utc(moment: datetime | None) -> datetime | None:
    """A time read from the database, in UTC (the same moment). ``None`` stays ``None``."""
    return None if moment is None else moment.astimezone(timezone.utc)


# --------------------------------------------------------------------------- projects and labels


def project_from_row(row: ProjectRow) -> Project:
    """The ``Project`` of a ``projects`` row. The JSON list of the queue order becomes a tuple."""
    return Project(
        project_id=row.project_id, name=row.name, images_dir=row.images_dir,
        boxes_file=row.boxes_file, queue_file=row.queue_file,
        queue_order=tuple(row.queue_order),
        queue_groups={group: list(keys) for group, keys in row.queue_groups.items()},
        archived=row.archived, created_at=utc(row.created_at))


def project_values(project: Project) -> dict:
    """The columns of a project's row, all but ``project_id`` (the database gives it).

    ``name_key``, the name in lower case, is written here: it is what makes names unique ignoring
    case (see ``orm.ProjectRow``).
    """
    return {
        "name": project.name, "name_key": project.name_key, "images_dir": project.images_dir,
        "boxes_file": project.boxes_file, "queue_file": project.queue_file,
        "queue_order": list(project.queue_order),
        "queue_groups": {group: list(keys) for group, keys in project.queue_groups.items()},
        "archived": project.archived, "created_at": project.created_at,
    }


def label_from_row(row: LabelRow) -> Label:
    """The ``Label`` of a ``labels`` row."""
    return Label(label_id=row.label_id, name=row.name, norm_name=row.norm_name, color=row.color,
                 created_by=row.created_by, created_at=utc(row.created_at),
                 renamed_from=list(row.renamed_from))


def label_values(label: Label) -> dict:
    """The columns of a label's row, all but its keys (``project_id`` and ``label_id``)."""
    return {"name": label.name, "norm_name": label.norm_name, "color": label.color,
            "created_by": label.created_by, "created_at": label.created_at,
            "renamed_from": list(label.renamed_from)}


def catalog_from_rows(project_id: int, labels_created: int, rows: Iterable[LabelRow]) -> LabelCatalog:
    """The project's ``LabelCatalog``: its label rows and the counter of its ``label_catalogs`` row."""
    return LabelCatalog(project_id=project_id, labels=[label_from_row(row) for row in rows],
                        labels_created=labels_created)


# --------------------------------------------------------------------------- registering images and boxes


def new_image_values(project_id: int, image: NewImage) -> dict:
    """The row of an image being registered. Its work starts empty: the database's defaults."""
    return {"project_id": project_id, "image_key": image.key, "file_name": image.file_name,
            "width": image.width, "height": image.height,
            "queue_group": image.position.group, "queue_rank": image.position.rank}


def new_box_values(project_id: int, image_id: int, box: NewBox) -> dict:
    """The row of a reference box being registered on the image numbered ``image_id``."""
    return {"project_id": project_id, "box_id": box.box_id, "image_id": image_id,
            "x0": box.bbox.x0, "y0": box.bbox.y0, "x1": box.bbox.x1, "y1": box.bbox.y1,
            "position": box.position}


def registered_image_from_row(row: Row) -> RegisteredImage:
    """What a project knows of an image: from its key, file name, queue place and missing flag."""
    return RegisteredImage(key=row.image_key, file_name=row.file_name,
                           position=QueuePosition(row.queue_group, row.queue_rank),
                           file_missing=row.file_missing)


def queue_entry_from_row(row: Row) -> QueueEntry:
    """What the work queue needs of an image: from its key, status, rank and last skip."""
    return QueueEntry(key=row.image_key, status=row.status, rank=row.queue_rank,
                      skipped_at=utc(row.skipped_at))


# --------------------------------------------------------------------------- the image task


def reference_box_from_row(row: ReferenceBoxRow) -> ReferenceBox:
    """The ``ReferenceBox`` of a ``reference_boxes`` row: its four corners become a ``BBox``."""
    return ReferenceBox(row.box_id, BBox(row.x0, row.y0, row.x1, row.y1))


def box_decision_from_row(row: BoxDecisionRow) -> BoxDecision:
    """The ``BoxDecision`` of a ``box_decisions`` row."""
    return BoxDecision(box_id=row.box_id, decision=row.decision, reason=row.reason,
                       annotator=row.annotator, decided_at=utc(row.decided_at))


def box_decision_values(project_id: int, image_id: int, decision: BoxDecision) -> dict:
    """The row of a verdict on a box of the image numbered ``image_id`` (verdicts are only added)."""
    return {"project_id": project_id, "box_id": decision.box_id, "image_id": image_id,
            "annotator": decision.annotator, "decision": decision.decision,
            "reason": decision.reason, "decided_at": decision.decided_at}


def annotation_from_row(row: AnnotationRow, bbox: BBox, area: int, linked_boxes: Iterable[str]) -> Annotation:
    """The ``Annotation`` of an ``annotations`` row, with its mask's box and area and its links.

    ``bbox`` and ``area`` are read from the annotation's ``masks`` row (the PNG itself is not read).
    ``linked_boxes`` come from ``box_links``, in any order; the annotation holds them sorted.
    """
    return Annotation(
        annotation_id=row.annotation_id, client_uuid=row.client_uuid, label_id=row.label_id,
        annotator=row.annotator, source=row.source, unsure=row.unsure, deleted=row.deleted,
        links_manual=row.links_manual, linked_boxes=tuple(sorted(linked_boxes)),
        mask_id=row.mask_id, bbox=bbox, area=area,
        created_at=utc(row.created_at), updated_at=utc(row.updated_at),
        active_seconds=row.active_seconds, stroke_count=row.stroke_count, version=row.version)


def annotation_values(annotation: Annotation) -> dict:
    """The columns of an annotation's row, all but its keys (its number, project and image).

    ``mask_id`` must be set: the repository stores a new drawing before it writes the row.
    """
    return {
        "client_uuid": annotation.client_uuid, "label_id": annotation.label_id,
        "annotator": annotation.annotator, "source": annotation.source,
        "unsure": annotation.unsure, "deleted": annotation.deleted,
        "links_manual": annotation.links_manual, "mask_id": annotation.mask_id,
        "created_at": annotation.created_at, "updated_at": annotation.updated_at,
        "active_seconds": annotation.active_seconds, "stroke_count": annotation.stroke_count,
        "version": annotation.version,
    }


def annotation_version_values(annotation_id: int, version: AnnotationVersion, mask_id: int) -> dict:
    """The ``annotation_versions`` row of one version: what the annotation was, and its mask then."""
    return {"annotation_id": annotation_id, "version": version.version,
            "label_id": version.label_id, "unsure": version.unsure, "deleted": version.deleted,
            "mask_id": mask_id, "linked_boxes": list(version.linked_boxes),
            "annotator": version.annotator, "saved_at": version.saved_at,
            "active_seconds": version.active_seconds, "stroke_count": version.stroke_count}


def mask_values(mask: Mask, created_at: datetime) -> dict:
    """The columns of a drawing's ``masks`` row, all but ``project_id``: its PNG, its box, its area."""
    box = mask.bbox
    return {"png": encode_mask_png(mask.pixels), "x0": box.x0, "y0": box.y0, "x1": box.x1,
            "y1": box.y1, "area": mask.area, "created_at": created_at}


def image_task_from_rows(image: ImageRow, *, has_boxes: bool, boxes: Iterable[ReferenceBoxRow],
                         latest_decisions: Iterable[BoxDecisionRow],
                         annotations: Iterable[Annotation]) -> ImageTask:
    """The ``ImageTask`` of an image: its row, its boxes, the latest verdict on each, its annotations.

    ``boxes`` come in the order of the boxes file. ``latest_decisions`` hold one row per box that has
    a verdict, the latest. ``annotations`` are already mapped (``annotation_from_row``). The task
    starts with no notes for the repository: nothing has changed yet.
    """
    return ImageTask(
        image_id=image.image_id, key=image.image_key, file_name=image.file_name,
        width=image.width, height=image.height,
        queue_group=image.queue_group, queue_rank=image.queue_rank, file_missing=image.file_missing,
        status=image.status, annotator=image.annotator, opened_at=utc(image.opened_at),
        done_at=utc(image.done_at), skipped_at=utc(image.skipped_at),
        active_seconds=image.active_seconds,
        has_boxes=has_boxes, boxes=tuple(reference_box_from_row(row) for row in boxes),
        latest_decisions={row.box_id: box_decision_from_row(row) for row in latest_decisions},
        pending_decisions=[], annotations=list(annotations))


def image_status_values(task: ImageTask) -> dict:
    """The columns of the image's row that its work changes: the status, who, when, and the time spent."""
    return {"status": task.status, "annotator": task.annotator, "opened_at": task.opened_at,
            "done_at": task.done_at, "skipped_at": task.skipped_at,
            "active_seconds": task.active_seconds}

"""The COCO export: a project's annotations read from PostgreSQL, made into one COCO file, and kept on the disk.

The training study does not talk to the database. It reads one file, in the format that segmentation libraries
know, and this module makes it. There are three pieces, one for each thing that can go wrong, and each is a
port of ``application/ports.py`` or a function that the use case ``Exports`` (``application/export.py``) is given::

    SqlExportReader(engine)      reads the project's work in one transaction: a snapshot of one moment
    build_coco(snapshot, now)    turns the snapshot into the document, a dictionary of JSON values; pure
    FileExportStore(folder)      writes the document as a file, whole or not at all, and finds it again

The format
----------

COCO ("Common Objects in Context") is a JSON file with a fixed layout; ``pycocotools`` is the reference code that
reads it. Everything is in one object::

    {"info":        what this file is: the project, its images folder, the scope, the date
     "licenses":    []
     "categories":  the labels      {"id": 1, "name": "Cárie", "supercategory": "", "color": "#e6194b"}
     "images":      the pictures    {"id": 17, "file_name": "000001.png", "width": 1976, "height": 976, ...}
     "annotations": the drawings    {"id": 42, "image_id": 17, "category_id": 1, "segmentation": {...},
                                     "area": 1600, "bbox": [50, 50, 40, 40], "iscrowd": 0, ...}}

Everything has an ``id``, and things point at one another by it: an annotation says which image it is on
(``image_id``) and which label it has (``category_id``). The ids are the database's own (an image's number, an
annotation's number, a label's number), so they are the same in every export and a result can be traced back to
the row it came from. Each of the three lists is sorted by ``id``. ``bbox`` is COCO's ``[x, y, width, height]`` (the
program's own boxes say ``[x0, y0, x1, y1]``); ``area`` is the number of pixels drawn.

What a standard tool does not know is added beside the standard keys, where it ignores it: the image's ``status``
and ``queue_group``, the ``reference_boxes`` of an image with what the expert said of each, and the
``attributes`` of an annotation (the unsure flag, where it came from, the boxes it is linked to, who drew it, its
version and times). Spec 8.1 lists every key; ``build_coco`` writes them in that order.

Masks as run lengths (RLE)
--------------------------

A mask is a grid of pixels, each drawn or not. A polygon would be smaller but cannot say a hole, and a lesion with
a hole in it must come back with the hole. So the mask is stored as it is, compressed by *run lengths*: instead of
every pixel, the lengths of the runs of equal pixels, counted down the first column, then down the next, and so on
(the order of Fortran, not of C: ``np.asfortranarray``), starting with a run of pixels that are not drawn. A 4 x 6
picture with a 2 x 2 square drawn in the middle::

    . . . . . .
    . # # . . .          column by column: 4 empty | 1 empty, 2 drawn, 1 empty | 1 empty, 2 drawn,
    . # # . . .          1 empty | 12 empty  -->  runs  5, 2, 2, 2, 13  -->  the text "5220;"
    . . . . . .

The text is ``counts``, and the picture's size, ``[height, width]``, is ``size``: ``{"size": [4, 6], "counts":
"5220;"}``. (The text writes each run as characters, and the runs after the third as the difference from the one two
places back, to be short: nobody needs to read it, ``pycocotools.mask.decode`` does.) Only the columns that the
drawing touches have runs of their own, and the rest of the image is one long run of empty pixels: a lesion of
40 x 40 pixels on an image of 1976 x 976 (nearly two million pixels) is a text of about ninety characters, and
decoding it gives back every pixel. ``rle_of`` is the one function that calls ``pycocotools``.

One moment
----------

An export is made of several SELECTs (the project, its images, their boxes, the annotations). PostgreSQL's usual
isolation, ``READ COMMITTED``, gives each statement the database as it is when *that statement* begins. The expert
keeps working meanwhile, and between two of the SELECTs he may finish an image and save a drawing on it: the first
SELECT then said that the image was in progress and left it out, and the second brings its drawing, which belongs
to an image that is not in the file. So the reader asks for ``REPEATABLE READ``, in which a transaction sees the
database as it was when its first statement began, however long it lasts, and ``READ ONLY``, which makes the database
refuse any write it might attempt. PostgreSQL keeps old versions of rows for such readers (MVCC), so the reader waits
for nobody and nobody waits for it: the expert never notices an export. ``in_one_moment`` is the few lines that do it.

The file
--------

``exports/<project>/<project>-coco-<YYYYmmdd-HHMMSS>Z.json``, in UTC, UTF-8 (the names of labels keep their
accents), indented so that a person can look inside. Two things are promised and kept:

* **It is whole or it is not there.** A program that reads a file while another writes it sees half of it. So the
  document is written to a temporary name in the same folder, and then renamed to its own name with ``os.replace``,
  which the operating system does in one step. The temporary file is hidden (it starts with a dot) and is removed
  if anything goes wrong, so a folder holds exports and nothing else.
* **It is never overwritten.** The training config names the exact file it reads, which is what keeps the results
  reproducible. Two exports in one second would get the same name; the second is named ``...Z-2.json``, then
  ``-3``, and so on. The name is *taken* by creating the file with the flag that fails if it exists
  (``O_EXCL``) before the rename puts the document in its place, so two exports at the same moment (the admin's
  button and the command, say) cannot choose the same name: asking whether a name is free and then using it would
  leave a gap between the two in which the other one could do the same.

The program never removes an export either: there is no delete in this module. (The bytes are not forced onto the
disk with ``fsync`` before the rename: an export can be made again from the database, which is the source of truth,
and a power cut that left a short file would show at once, since a cut-off JSON file does not load.)

When the disk says no
---------------------

A folder that cannot be written (the permissions of ``./exports`` on the host), a full disk: the ``OSError`` becomes
``ExportFailed``, whose message ends with the operating system's own reason ("Permission denied", "No space left on
device") and never with the path, which is a path of the container. Whatever was made on the way is removed.
"""

import json
import os
import re
import uuid
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import count
from pathlib import Path

import numpy as np
import pycocotools.mask
from sqlalchemy import Connection, Engine, and_, select
from sqlalchemy.dialects.postgresql import distinct_on

from annotator.application.errors import ExportFailed, UnknownExport
from annotator.application.ports import ExportAnnotation, ExportBox, ExportImage, ExportSnapshot
from annotator.application.views import format_time
from annotator.domain.boxes import WRONG_BOX
from annotator.domain.errors import InvalidProjectName, UnknownProject
from annotator.domain.geometry import BBox
from annotator.domain.masks import Mask
from annotator.domain.projects import check_project_name
from annotator.infrastructure import mappers
from annotator.infrastructure.data_folder import why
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
from annotator.infrastructure.png_codec import decode_mask_png

# The status of a finished image (``domain.images.STATUSES``): the default scope of an export.
DONE = "done"

# ``info.version``: the version of this layout of the file, as text. A change of the layout that a reader of the files
# would have to know about makes it "2".
FORMAT_VERSION = "1"

# The name of an export, ``<project>-coco-<YYYYmmdd-HHMMSS>Z.json``, with ``-2``, ``-3``... when the name was taken.
# The digits are written [0-9], not \d: \d would take the digits of any alphabet. A name is matched whole (fullmatch).
EXPORT_NAME = re.compile(
    r"[A-Za-z0-9_-]{1,64}-coco-(?P<stamp>[0-9]{8}-[0-9]{6})Z(?:-(?P<number>[0-9]+))?\.json")

# How the moment in a name is written (UTC), and the mode of a new file: readable by everyone, as the person who
# reads the exports is not the user the server runs as.
STAMP_FORMAT = "%Y%m%d-%H%M%S"
FILE_MODE = 0o644


# --------------------------------------------------------------------------- the masks


def rle_of(full_mask: np.ndarray) -> dict:
    """The mask as COCO's compressed run lengths: ``{"size": [height, width], "counts": "..."}``.

    ``full_mask`` is a boolean array of one row per row of the *image* (``Mask.to_full`` makes it). ``pycocotools``
    wants an array of bytes laid out in columns, which this makes of any array, and gives its ``counts`` as bytes,
    which JSON has not: they are text of plain ASCII, and become a ``str``. ``size`` is made of Python integers for
    the same reason.
    """
    encoded = pycocotools.mask.encode(np.asfortranarray(full_mask.astype(np.uint8)))
    return {"size": [int(side) for side in encoded["size"]], "counts": encoded["counts"].decode("ascii")}


# --------------------------------------------------------------------------- the document


def build_coco(snapshot: ExportSnapshot, now: datetime) -> dict:
    """The COCO document of spec 8.1 for a snapshot, as a dictionary of JSON values (port: ``CocoBuilder``).

    It is pure: it reads and writes nothing, and the same snapshot and moment give the same document. ``now`` is the
    ``date_created``. Categories, images and annotations are each sorted by ``id`` whatever order the snapshot has
    them in; the reference boxes of an image keep the order of the snapshot, which is that of the boxes file, and
    every key is written in the order of the spec. Decoding a drawing and coding it as run lengths is the heavy part
    (about a millisecond for a drawing on an image of two million pixels); the snapshot has been read and its
    transaction is over by then, so the database is not held up by it.
    """
    project = snapshot.project
    images = sorted(snapshot.images, key=lambda image: image.image_id)
    sizes = {image.image_id: (image.width, image.height) for image in images}
    return {
        "info": {
            "description": f"{project.name} expert annotations",
            "version": FORMAT_VERSION,
            "date_created": format_time(now),
            "project": project.name,
            "images_dir": project.images_dir,
            "scope": "all" if snapshot.include_unfinished else "finished",
        },
        "licenses": [],
        "categories": [
            {"id": label.label_id, "name": label.name, "supercategory": "", "color": label.color}
            for label in sorted(snapshot.labels, key=lambda label: label.label_id)],
        "images": [_image(image) for image in images],
        "annotations": [
            _annotation(annotation, sizes[annotation.image_id])
            for annotation in sorted(snapshot.annotations, key=lambda annotation: annotation.annotation_id)],
    }


def _image(image: ExportImage) -> dict:
    """An entry of ``images``: COCO's own keys, then what the study needs besides (spec 8.1)."""
    return {
        "id": image.image_id,
        "file_name": image.file_name,
        "width": image.width,
        "height": image.height,
        "image_key": image.key,
        "status": image.status,
        "queue_group": image.queue_group,
        "annotator": image.annotator,
        "done_at": format_time(image.done_at),
        "active_seconds": image.active_seconds,
        "reference_boxes": [_reference_box(box) for box in image.boxes],
    }


def _reference_box(box: ExportBox) -> dict:
    """An entry of ``reference_boxes``: the box as COCO writes one, who covers it, and the expert's last word on it.

    ``wrong_box`` and ``reason`` come from the latest verdict only (an earlier one was changed, and is history): a box
    that was flagged and then cleared is not wrong, and a box nobody judged is not wrong either and has no reason.
    """
    verdict = box.decision
    return {
        "box_id": box.box.box_id,
        "bbox": box.box.bbox.as_coco(),
        "linked_annotations": sorted(box.linked_annotations),
        "wrong_box": verdict is not None and verdict.decision == WRONG_BOX,
        "reason": None if verdict is None else verdict.reason,
    }


def _annotation(annotation: ExportAnnotation, image_size: tuple[int, int]) -> dict:
    """An entry of ``annotations``: the drawing as run lengths on a picture the size of its image, and its attributes.

    The stored PNG is the drawing cropped to its box; it is decoded, put back on a blank picture of the image's size
    (``Mask.to_full``) and coded. ``area`` counts the pixels that are drawn, so a hole is not area, and ``bbox`` is the
    drawing's box. ``iscrowd`` is 0: a crowd is a group of objects drawn as one, which no annotation here is.
    """
    mask = Mask(decode_mask_png(annotation.png), annotation.bbox)
    return {
        "id": annotation.annotation_id,
        "image_id": annotation.image_id,
        "category_id": annotation.label_id,
        "segmentation": rle_of(mask.to_full(image_size)),
        "area": mask.area,
        "bbox": annotation.bbox.as_coco(),
        "iscrowd": 0,
        "attributes": {
            "unsure": annotation.unsure,
            "source": annotation.source,
            "linked_boxes": sorted(annotation.linked_boxes),
            "annotator": annotation.annotator,
            "version": annotation.version,
            "active_seconds": annotation.active_seconds,
            "created_at": format_time(annotation.created_at),
            "updated_at": format_time(annotation.updated_at),
        },
    }


# --------------------------------------------------------------------------- the snapshot


def _could_be_a_project(name: str) -> bool:
    """Whether ``name`` is a name that a project can have (``check_project_name``).

    Every project's name was checked when the project was made, so a text that fails is no project's: it is "no such
    project" without asking the database (which could not even be asked about a NUL) or the disk.
    """
    try:
        check_project_name(name)
    except InvalidProjectName:
        return False
    return True


@contextmanager
def in_one_moment(engine: Engine) -> Iterator[Connection]:
    """A connection whose transaction is ``REPEATABLE READ, READ ONLY``: everything it reads is of one moment.

    ``with in_one_moment(engine) as connection:`` and then any number of SELECTs. The moment is that of the first
    statement. Nothing can be written (the database refuses), and nothing is committed: the end of the block
    rolls the transaction back, which for a transaction that wrote nothing is only letting it go. The options belong
    to the connection and are reset when it goes back to the pool (``tests/test_infrastructure_coco.py`` checks
    it), so the next use of that connection, a save of an annotation, is an ordinary transaction again.
    """
    with engine.connect() as connection:
        yield connection.execution_options(isolation_level="REPEATABLE READ", postgresql_readonly=True)


class SqlExportReader:
    """Takes the snapshot of a project's work for the export (port: ``ExportReader``)."""

    def __init__(self, engine: Engine):
        self._engine = engine

    def exists(self, project_name: str) -> bool:
        """Whether a project has exactly this name. Names that no project can have are not asked about."""
        if not _could_be_a_project(project_name):
            return False
        with self._engine.connect() as connection:
            found = connection.execute(select(ProjectRow.project_id).where(ProjectRow.name == project_name)).first()
        return found is not None

    def read(self, project_name: str, *, include_unfinished: bool) -> ExportSnapshot:
        """The project's labels, images and live annotations, as they were at one moment (see "One moment").

        With ``include_unfinished`` false the images are those that are ``done``; true, all of them. The annotations
        are those that are not deleted, in their current version, and only those of the images in the scope.
        Raises ``UnknownProject``. Seven SELECTs; the PNGs of the drawings are read with them, as they are stored.
        """
        if not _could_be_a_project(project_name):
            raise UnknownProject(project_name)
        with in_one_moment(self._engine) as connection:
            project_row = connection.execute(select(ProjectRow).where(ProjectRow.name == project_name)).one_or_none()
            if project_row is None:
                raise UnknownProject(project_name)
            project_id = project_row.project_id
            # The scope: the project's images, or the finished ones. Every other SELECT joins to the images with it,
            # so that a box or a drawing of an image that is not in the file is not read at all.
            scope = [ImageRow.project_id == project_id]
            if not include_unfinished:
                scope.append(ImageRow.status == DONE)
            on_its_image = {
                table: and_(table.project_id == ImageRow.project_id, table.image_id == ImageRow.image_id)
                for table in (ReferenceBoxRow, BoxDecisionRow, AnnotationRow)}

            label_rows = connection.execute(
                select(LabelRow).where(LabelRow.project_id == project_id).order_by(LabelRow.label_id)).all()
            image_rows = connection.execute(
                select(ImageRow).where(*scope).order_by(ImageRow.image_id)).all()
            box_rows = connection.execute(
                select(ReferenceBoxRow).join(ImageRow, on_its_image[ReferenceBoxRow]).where(*scope)
                .order_by(ReferenceBoxRow.image_id, ReferenceBoxRow.position)).all()
            # The latest verdict on each box: DISTINCT ON keeps the first row of each box_id in the order given, and
            # decision_id DESC puts the latest first (the rule that the repository reads an image's verdicts with).
            verdict_rows = connection.execute(
                select(BoxDecisionRow).ext(distinct_on(BoxDecisionRow.box_id))
                .join(ImageRow, on_its_image[BoxDecisionRow]).where(*scope)
                .order_by(BoxDecisionRow.box_id, BoxDecisionRow.decision_id.desc())).all()
            annotation_rows = connection.execute(
                select(AnnotationRow.annotation_id, AnnotationRow.image_id, AnnotationRow.label_id,
                       AnnotationRow.unsure, AnnotationRow.source, AnnotationRow.annotator, AnnotationRow.version,
                       AnnotationRow.active_seconds, AnnotationRow.created_at, AnnotationRow.updated_at,
                       MaskRow.png, MaskRow.x0, MaskRow.y0, MaskRow.x1, MaskRow.y1)
                .select_from(AnnotationRow).join(ImageRow, on_its_image[AnnotationRow])
                .join(MaskRow, and_(MaskRow.mask_id == AnnotationRow.mask_id,
                                    MaskRow.project_id == AnnotationRow.project_id))
                .where(*scope, AnnotationRow.deleted.is_(False))
                .order_by(AnnotationRow.annotation_id)).all()
            link_rows = connection.execute(
                select(BoxLinkRow.annotation_id, BoxLinkRow.box_id)
                .select_from(BoxLinkRow)
                .join(AnnotationRow, AnnotationRow.annotation_id == BoxLinkRow.annotation_id)
                .join(ImageRow, on_its_image[AnnotationRow])
                .where(*scope, AnnotationRow.deleted.is_(False))).all()
        # The transaction is over and the connection is back in the pool; what is left is arranging rows.

        boxes_of_annotation: dict[int, list[str]] = defaultdict(list)
        annotations_of_box: dict[str, list[int]] = defaultdict(list)
        for annotation_id, box_id in link_rows:
            boxes_of_annotation[annotation_id].append(box_id)
            annotations_of_box[box_id].append(annotation_id)
        verdicts = {row.box_id: mappers.box_decision_from_row(row) for row in verdict_rows}
        boxes_of_image: dict[int, list[ExportBox]] = defaultdict(list)
        for row in box_rows:
            boxes_of_image[row.image_id].append(ExportBox(
                box=mappers.reference_box_from_row(row), decision=verdicts.get(row.box_id),
                linked_annotations=tuple(sorted(annotations_of_box[row.box_id]))))

        return ExportSnapshot(
            project=mappers.project_from_row(project_row),
            include_unfinished=include_unfinished,
            labels=tuple(mappers.label_from_row(row) for row in label_rows),
            images=tuple(ExportImage(
                image_id=row.image_id, key=row.image_key, file_name=row.file_name, width=row.width,
                height=row.height, status=row.status, queue_group=row.queue_group, annotator=row.annotator,
                done_at=mappers.utc(row.done_at), active_seconds=row.active_seconds,
                boxes=tuple(boxes_of_image[row.image_id])) for row in image_rows),
            annotations=tuple(ExportAnnotation(
                annotation_id=row.annotation_id, image_id=row.image_id, label_id=row.label_id, png=bytes(row.png),
                bbox=BBox(row.x0, row.y0, row.x1, row.y1), unsure=row.unsure, source=row.source,
                linked_boxes=tuple(sorted(boxes_of_annotation[row.annotation_id])), annotator=row.annotator,
                version=row.version, active_seconds=row.active_seconds, created_at=mappers.utc(row.created_at),
                updated_at=mappers.utc(row.updated_at)) for row in annotation_rows))


# --------------------------------------------------------------------------- the files


@dataclass(frozen=True)
class _Found:
    """An export in a folder: its name, its size, and the moment and number in its name (the order it was made in)."""

    name: str
    size: int
    moment: datetime
    number: int


def _moment_of(stamp: str) -> datetime | None:
    """The UTC moment written in a name (``20261012-153000``), or ``None`` for a time that does not exist."""
    try:
        return datetime.strptime(stamp, STAMP_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:                                  # 20261012-999999 has the digits and not the meaning
        return None


def _remove(path: Path) -> None:
    """Remove a file we made if it is there; say nothing if we cannot. It is cleaning up after a failure, and the
    failure that made us clean is the one to report."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


class FileExportStore:
    """The exports, as files in ``<exports folder>/<project>/`` (port: ``ExportStore``).

    The folder of a project is made the first time something is written to it. See the module docstring for the
    name of a file, the atomic write and why nothing is overwritten.
    """

    def __init__(self, exports_dir: Path):
        self._root = Path(exports_dir)

    def write(self, project_name: str, data: dict, now: datetime) -> dict:
        """Write the document as a new file of the project's folder and return ``{"file", "created_at", "bytes"}``.

        Four steps: the document becomes UTF-8 text (before any file is made, so that a document that is not JSON is
        refused with nothing on the disk); the text is written to a hidden temporary file; the first free name is
        taken by creating it; and the temporary file is renamed over that name. ``created_at`` is the second in the
        name, as the listing says it. Raises ``UnknownProject`` for a name no project can have, ``ValueError`` for
        a document that is not JSON, and ``ExportFailed`` if the disk says no; then nothing is left behind.
        """
        folder = self._folder(project_name)
        payload = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        moment = now.astimezone(timezone.utc).replace(microsecond=0)
        stem = f"{project_name}-coco-{moment.strftime(STAMP_FORMAT)}Z"
        temporary = folder / f".{stem}.{uuid.uuid4().hex}.tmp"
        taken: Path | None = None
        published = False
        try:
            folder.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
            for number in count(1):
                name = f"{stem}.json" if number == 1 else f"{stem}-{number}.json"
                try:
                    os.close(os.open(folder / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE))
                except FileExistsError:                  # taken, by an export or by anything else: the next one
                    continue
                taken = folder / name
                break
            os.replace(temporary, taken)
            published = True
        except OSError as error:
            raise ExportFailed(f"the export could not be written: {why(error)}") from error
        finally:
            _remove(temporary)                           # gone already, after a rename that worked
            if taken is not None and not published:
                _remove(taken)                           # the name we held and did not use
        return {"file": taken.name, "created_at": format_time(moment), "bytes": len(payload)}

    def path(self, project_name: str, file: str) -> Path:
        """The place of one of the project's exports. Raises ``UnknownProject`` and ``UnknownExport``.

        ``file`` is matched whole against the pattern of an export's name and then against what the folder holds
        (regular files only), so it is only ever a name the program itself gave a file; it is never joined into a path
        as it came, and a way up, a link or a text with a line break in it finds nothing.
        """
        folder = self._folder(project_name)
        if EXPORT_NAME.fullmatch(file) is None:                 # not even the shape of a name: the disk is not asked
            raise UnknownExport(project_name, file)
        if file not in {found.name for found in self._found(folder, project_name)}:
            raise UnknownExport(project_name, file)
        return folder / file

    def _folder(self, project_name: str) -> Path:
        """The folder of a project's exports. A name that no project can have is ``UnknownProject``.

        This is the one place where the name of a project becomes a part of a path, so the name is checked here,
        whatever the caller did.
        """
        if not _could_be_a_project(project_name):
            raise UnknownProject(project_name)
        return self._root / project_name

    @staticmethod
    def _found(folder: Path, project_name: str) -> list[_Found]:
        """The exports in a folder, newest first. A folder that is not there holds none."""
        found: list[_Found] = []
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    parts = EXPORT_NAME.fullmatch(entry.name)
                    moment = None if parts is None else _moment_of(parts["stamp"])
                    if moment is None or not entry.is_file(follow_symlinks=False):
                        continue
                    found.append(_Found(entry.name, entry.stat(follow_symlinks=False).st_size, moment,
                                        int(parts["number"] or 1)))
        except FileNotFoundError:
            return []
        except OSError as error:
            raise ExportFailed(
                f"the exports of the project {project_name!r} could not be read: {why(error)}") from error
        return sorted(found, key=lambda item: (item.moment, item.number), reverse=True)

    # Last, because inside the class body the name "list" means this method from here on.
    def list(self, project_name: str) -> list[dict]:
        """The project's exports, newest first (the moment in the name, then its number: ``-10`` is after ``-9``).

        Only regular files whose name is an export's (a link, a folder, a temporary file or a note somebody left
        there are not exports). Raises ``UnknownProject``, and ``ExportFailed`` if the folder cannot be read.
        """
        found = self._found(self._folder(project_name), project_name)
        return [{"file": item.name, "created_at": format_time(item.moment), "bytes": item.size} for item in found]

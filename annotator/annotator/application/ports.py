"""Ports: what the use cases need from the outside world, written as Protocols.

Each port is an interface that the application owns and infrastructure implements
(``application/__init__.py`` says why). There are six kinds.

* **Repositories**, one per aggregate: ``ProjectRepository``, ``LabelCatalogRepository`` and
  ``ImageTaskRepository``. A repository hands out an aggregate whole and takes it back whole; the
  use cases never write a table themselves. It speaks only in domain objects: a ``Project`` goes
  in, a ``Project`` comes out, and no table, row or SQL statement is ever seen through it.
* **The unit of work**, ``UnitOfWork``: one transaction, holding the three repositories. A use case
  that writes runs inside one, and starts by locking its project::

      with uow() as work:
          project = work.lock_project("CariesXrays")
          task = work.images.get(project.project_id, "000001", has_boxes=project.has_boxes)
          task.finish("pai", now)
          work.images.save(task)
          work.commit()                   # everything is kept, or, without this line, nothing

* **The read queries**, ``Queries``: the lists and counts that the screens show, read without a
  lock and answered as plain dictionaries, ready to be sent as JSON. A command never decides
  anything from them: what a command needs in order to decide, it reads through a repository,
  under the lock, where the answer cannot change before the command is done.
* **The outside world that is not the database**: ``DataFolder``, the folder where the datasets
  live (it lists what is there, looks at the pictures and reads the JSON files); ``Clock``, which
  says what time it is; ``DisplayImages``, which makes the pictures the iPad draws on from the
  original X-rays; and ``MaskCodec``, which turns the PNG that holds a drawing into pixels and back.
  The domain never reads the clock, and a use case does not read the disk or open a picture itself:
  it asks these, so that a test can answer with a made-up folder, a fixed moment and a picture that is
  never made.
* **The export**: ``ExportReader``, which takes a snapshot of a project's work from the database, as it was
  at one moment; ``CocoBuilder``, which turns that snapshot into the COCO document; and ``ExportStore``, which
  keeps the documents as files and hands them out again. The three steps of an export, and the use case that
  strings them together, are in ``export.py``.
* **The backups**: ``BackupRunner``, which copies the whole database into a file with ``pg_dump``, puts a copy back
  with ``pg_restore``, and holds or looks at the lock that says a server is using the database. What is done with it
  (the names of the files, how many are kept, the order of a restore) is the use case's, in ``backups.py``.

The data shapes
---------------

Five small frozen dataclasses carry what is not an aggregate::

    NewImage(key, file_name, width, height, position)         an image file to register
    NewBox(box_id, image_key, bbox, position)                 a reference box to register
    RegisteredImage(key, file_name, position, file_missing)   what a project knows of an image file
    ImageFile(key, file_name, width, height)                  a picture found in a folder
    FolderScan(images, problems)                              what looking at a folder found

Images and boxes are registered when a project is created (and new images on a refresh),
thousands at a time, so they go in through ``add_images`` and ``add_boxes`` in bulk rather than as
one ``ImageTask`` each.

Four more carry a project's work to the export, all read-only values (the section "the export", last)::

    ExportBox(box, decision, linked_annotations)              a reference box, its latest verdict, its annotations
    ExportImage(image_id, key, ..., boxes)                    an image in the export's scope, with its boxes
    ExportAnnotation(annotation_id, ..., png, bbox)           a live annotation with its current drawing
    ExportSnapshot(project, include_unfinished, labels, images, annotations)
                                                              all of them, as they were at one moment

Numbers and projects
--------------------

``project_id``, ``image_id``, ``annotation_id`` and the other numbers are given by the database,
and each is unique across all projects. Every method that takes a number also takes the
``project_id`` it must belong to, and a number of another project is unknown to it: a request about
one project can never reach a row of another, whatever number it carries.

Times
-----

Every ``datetime`` that crosses a port knows its time zone and is in UTC. The answers of
``Queries`` are for screens, so they hold times as text in the JSON time format:
``2026-10-11T14:03:22.123+00:00``.

Paths
-----

The paths that ``DataFolder`` is asked about are the ones a project stores: relative to the data
root, written with ``/``, like ``tiny/images`` or ``tiny/boxes.json``. A path that leads outside the
root is refused with the domain's ``InvalidPath``; the adapter must not trust that the caller has
checked (``domain.projects.check_data_path`` is the first fence, and the adapter the second).

The paths that a port hands back are those of files the program itself wrote: the file of a display image
(``DisplayImages.display_png``) and that of an export (``ExportStore.path``), which the web layer sends as they
are. Each is a ``pathlib.Path`` into the program's own folder (the cache, the exports), not into the data
root: the data root is never written.
"""

from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Protocol

import numpy as np

from annotator.domain.boxes import BoxDecision, ReferenceBox
from annotator.domain.geometry import BBox
from annotator.domain.images import ImageTask
from annotator.domain.labels import Label, LabelCatalog
from annotator.domain.projects import Project
from annotator.domain.queue import QueuePosition

# --------------------------------------------------------------------------- the data shapes


@dataclass(frozen=True)
class NewImage:
    """An image file to register in a project: its key, its file, its size and its place in the queue.

    ``key`` is the file name without its extension (``000001`` for ``000001.png``), the image's id
    in the expert API. ``width`` and ``height`` are read from the file once, when it is registered,
    and kept; nothing opens the file again to learn them.
    """

    key: str
    file_name: str
    width: int
    height: int
    position: QueuePosition


@dataclass(frozen=True)
class NewBox:
    """A reference box to register: its id, the key of its image, where it is, and its place in the file.

    ``bbox`` is in the pixels of the original image (``x1`` and ``y1`` not included). ``position`` is
    the box's place in the boxes file, counted over the whole file: an image's boxes are listed in
    that order.
    """

    box_id: str
    image_key: str
    bbox: BBox
    position: int


@dataclass(frozen=True)
class RegisteredImage:
    """What a project knows of one of its images: what a refresh compares the folder with.

    ``file_missing`` says that the file was not in the folder at the last refresh. The image stays
    registered, with its work, in case the file comes back.
    """

    key: str
    file_name: str
    position: QueuePosition
    file_missing: bool


@dataclass(frozen=True)
class ImageFile:
    """A picture found in an images folder: its key, its file name and the size stored in the file.

    ``key`` is the file name without its extension (``000001`` for ``000001.png``), ``width`` and
    ``height`` are read from the file's header, in the pixels of the file as it is: an EXIF
    orientation tag is not applied. This is what a scan gives, before the picture is registered
    (then it becomes a ``NewImage``, with a place in the queue).
    """

    key: str
    file_name: str
    width: int
    height: int


@dataclass(frozen=True)
class FolderScan:
    """What looking at an images folder found: the pictures that can be used, and what is wrong.

    ``images`` are the pictures that can be registered, sorted by key. ``problems`` are lines for a
    person, each about one file (or one clash of files): two files that would be the same image, a
    file that is not a readable picture, a picture with more than 8 bits per pixel. A file that is
    in ``problems`` is not in ``images``.
    """

    images: list[ImageFile]
    problems: list[str]


# --------------------------------------------------------------------------- the repositories


class ProjectRepository(Protocol):
    """The projects: ``Project`` aggregates, found by their name."""

    def add(self, project: Project) -> Project:
        """Store a new project, give it its number (``project_id`` is set on the object), return it.

        The project's label catalogue is made at the same time, empty. Raises ``ProjectExists`` if a
        project has the same name ignoring case; the unit of work can still be used after that.
        """

    def get(self, name: str) -> Project:
        """The project with exactly this name: case counts. Raises ``UnknownProject``."""

    def lock(self, name: str) -> Project:
        """The project, locked until the unit of work ends (see ``UnitOfWork.lock_project``).

        Raises ``UnknownProject``. The project is read as it is once the lock is held, so it
        includes what the writer before had changed.
        """

    def save(self, project: Project) -> None:
        """Write the project back: its queue order and groups, whether it is archived, and the rest."""

    def delete(self, project: Project) -> None:
        """Remove the project and everything it owns.

        It is not checked here whether the project has work in it; the use case asks
        ``ImageTaskRepository.project_has_work`` first, under the lock.
        """

    def save_queue_positions(self, project_id: int, positions: Mapping[str, QueuePosition]) -> None:
        """Give the images named by key their new place in the queue, all of them in one go.

        The queue belongs to the project (its order and its groups decide every place), so its
        repository writes the places; an ``ImageTask`` only reads its own. Only the queue group and
        the rank of each image are written: its work is not touched.
        """

    # Last, because inside the class body the name "list" means this method from here on.
    def list(self, *, include_archived: bool) -> list[Project]:
        """Every project (the archived ones only if asked), sorted by name.

        The names are compared by the codes of their characters, as Python's ``sorted`` does, so
        ``Zeta`` comes before ``alpha``.
        """


class LabelCatalogRepository(Protocol):
    """The label catalogues: one ``LabelCatalog`` per project, made with the project."""

    def get(self, project_id: int) -> LabelCatalog:
        """The project's catalogue: its labels, and how many it has ever created.

        Raises ``LookupError`` if the project has no catalogue, which means there is no such project.
        """

    def save(self, catalog: LabelCatalog) -> None:
        """Write the catalogue back: new labels are added, renamed ones changed, deleted ones removed."""


class ImageTaskRepository(Protocol):
    """The images of the projects: each one's ``ImageTask`` aggregate, and the lookups use cases need."""

    def add_images(self, project_id: int, images: Sequence[NewImage]) -> None:
        """Register image files in the project, all of them in one go. They start ``todo``."""

    def add_boxes(self, project_id: int, boxes: Sequence[NewBox]) -> None:
        """Register reference boxes on the project's images, all of them in one go.

        Raises ``UnknownImage`` for a box whose image is not registered, and then adds none.
        """

    def registered(self, project_id: int) -> dict[str, RegisteredImage]:
        """Every image the project has registered, by key, in the order of the queue."""

    def set_file_missing(self, project_id: int, missing: Collection[str]) -> None:
        """Flag the images whose file has gone, by key, and only those.

        ``missing`` is the whole answer: an image not named in it is not missing, so one whose file
        has come back loses its flag.
        """

    def get(self, project_id: int, key: str, *, has_boxes: bool) -> ImageTask:
        """The image's ``ImageTask``, with its boxes, its latest verdicts and all its annotations.

        ``has_boxes`` says whether the *project* has boxes (``Project.has_boxes``); the task needs
        it to give its annotations the right ``source``. Raises ``UnknownImage``.
        """

    def image_of_annotation(self, project_id: int, annotation_id: int) -> str:
        """The key of the image an annotation is on, deleted or not. Raises ``UnknownAnnotation``."""

    def image_of_box(self, project_id: int, box_id: str) -> str:
        """The key of the image a reference box is on. Raises ``UnknownBox``."""

    def find_by_client_uuid(self, project_id: int, client_uuid: str) -> tuple[str, int] | None:
        """``(image key, annotation_id)`` of the annotation that the iPad made with this uuid, or ``None``.

        The uuid is unique in the whole project, so a repeated save is found whatever image it
        names.
        """

    def count_label_uses(self, project_id: int, label_id: int) -> int:
        """How many annotations use the label, soft-deleted ones included (0 means it can be deleted)."""

    def project_has_work(self, project_id: int) -> bool:
        """Whether the project has any annotation (soft-deleted ones included) or any box verdict."""

    def save(self, task: ImageTask) -> None:
        """Write what changed in the task: its status and times, the new versions and verdicts.

        The numbers the database gives are set on the domain objects (a new annotation's
        ``annotation_id``, the ``mask_id`` of a drawing), and the notes the task left
        (``pending_versions``, ``pending_decisions``) are cleared, so the task can go on being used.
        """


# --------------------------------------------------------------------------- the unit of work


class UnitOfWork(Protocol):
    """One transaction, with the three repositories working inside it.

    Use it in a ``with`` block. Leaving the block without ``commit()``, normally or by an error,
    undoes everything done inside it. ``projects``, ``labels`` and ``images`` are there inside the
    block.
    """

    projects: ProjectRepository
    labels: LabelCatalogRepository
    images: ImageTaskRepository

    def __enter__(self) -> "UnitOfWork":
        """Begin: the repositories are ready to use."""

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        """End: what was not committed is undone. An error raised in the block is not swallowed."""

    def commit(self) -> None:
        """Keep everything done so far, make it visible to everybody, and let the project's lock go."""

    def lock_project(self, name: str) -> Project:
        """Lock the project for the rest of the transaction and return it, as ``projects.lock`` does.

        Every use case that writes calls this first, before it reads what it will change. A second
        writer to the same project then waits here until the first one has committed or rolled
        back, and reads what the first one left. Writers to other projects do not wait.
        """


# --------------------------------------------------------------------------- the read queries


class Queries(Protocol):
    """Read-only lists and counts for the screens: no lock, plain dictionaries, times as JSON text.

    Unknown numbers simply count nothing (an empty list, zeros), except in ``mask_png``.
    """

    def progress(self, project_id: int) -> dict:
        """``{"images_total", "images_done", "boxes_total", "boxes_resolved"}``, as whole numbers.

        A box is resolved when an annotation that is not deleted is linked to it, or when its
        latest verdict is ``wrong_box``; it counts once however it is resolved.
        """

    def work_queue(self, project_id: int) -> list[str]:
        """The keys of the images left to do, in the order to do them (``domain.queue.work_queue``)."""

    def review_list(self, project_id: int) -> list[dict]:
        """The finished images, ``[{"image_id": key, "done_at": JSON time}]``, the latest first."""

    def label_listing(self, project_id: int) -> list[dict]:
        """The project's labels, ``[{"label_id", "name", "color", "n_uses"}]``, in the picker's order.

        The labels used most recently come first (the latest ``updated_at`` of the annotations that
        use each one), and the unused ones last; ties go to the newer label. ``n_uses`` counts the
        soft-deleted annotations too, so 0 means the label can be deleted.
        """

    def mask_png(self, project_id: int, annotation_id: int) -> tuple[bytes, BBox]:
        """The 1-bit PNG of the annotation's current drawing, and where it lies in the image.

        It is there for a deleted annotation too. Raises ``UnknownAnnotation``.
        """

    def project_summaries(self) -> list[dict]:
        """One summary per project, archived ones included, sorted by name as ``list`` sorts them.

        Each is ``{"name", "archived", "created_at", "images_dir", "boxes_file", "queue_file",
        "queue_order", "groups", "images_total", "images_done", "images_missing", "boxes_total",
        "boxes_resolved", "annotations", "last_activity", "can_delete"}``:

        * ``groups`` are the group names of the queue file as stored, sorted by name (the database
          keeps them in a JSON object, which does not remember an order);
        * ``annotations`` counts the ones that are not deleted;
        * ``last_activity`` is the latest moment anyone worked on the project (an image opened,
          finished or skipped, an annotation saved, a box decided), or ``None``;
        * ``can_delete`` is true while the project has no annotation, not even a deleted one, and
          no box verdict.
        """


# --------------------------------------------------------------------------- the data folder and the clock


class DataFolder(Protocol):
    """The data root: the folder where the datasets live, which the program reads and never writes.

    Every path is relative to the root, written with ``/`` (``tiny/images``). The folder is read-only
    in the container, and the adapter keeps every path inside it (``infrastructure/data_folder.py``
    says how).
    """

    def listing(self) -> dict:
        """What the admin can pick from, up to three levels below the root, hidden entries skipped.

        ``{"folders": [{"path", "images"}], "json_files": [path]}``: the folders that directly hold
        pictures, with how many, and the ``.json`` files. Paths use ``/`` and both lists are sorted by
        path. Nothing is listed for a folder that cannot be read.
        """

    def scan_images(self, images_dir: str) -> FolderScan:
        """Look at the pictures of a folder: their keys, file names and sizes, and what is wrong.

        Only the files directly in the folder count, with the extension ``.png``, ``.jpg`` or
        ``.jpeg`` in any case; hidden files and subfolders are left alone. Only the header of each
        picture is read, never its pixels. Raises ``InvalidPath`` for a path that leads outside the
        root, a folder that does not exist, and one that cannot be read.
        """

    def read_json(self, path: str) -> object:
        """The parsed content of a JSON file, with objects in the order the file lists them.

        Raises ``InvalidPath`` for a path that leads outside the root or is not a file, and
        ``ValueError`` for a file that cannot be read or is not JSON; the message names the file.
        """

    def folder_problem(self, images_dir: str) -> str | None:
        """What is wrong with the folder, as a sentence, or ``None`` when it can be read.

        It does not raise: the expert's requests ask it for every project, to tell a broken project
        from a healthy one.
        """


class Clock(Protocol):
    """The time, asked for instead of read, so that a test can fix it."""

    def now(self) -> datetime:
        """The current moment, as a ``datetime`` that knows its time zone, in UTC."""


class DisplayImages(Protocol):
    """The pictures the iPad draws on: one for each image, made from the original when it is first asked for."""

    def display_png(self, project: Project, task: ImageTask) -> Path:
        """The file of the image's display PNG, made if there is none yet for the original file as it is now.

        A canvas on the iPad has a size limit, so the picture is not sent as it is: the display image is
        the original as a PNG, shrunk if it has to be. Its size is
        ``domain.geometry.display_size(task.width, task.height)``: the size stored when the image was
        registered decides, so that the picture, the scale of the masks and the limit on a drawing agree.
        ``project`` gives the folder of the original and ``task`` the file in it. A kept picture must be the
        picture of that very file, not merely of the image's numbers: a restore of the database gives numbers
        again, so an image can have the numbers that another image had before it. Raises:

        * ``ImageFileMissing`` if the original's file is not in the folder any more;
        * ``UnreadableImage`` if it is not a PNG or JPEG that can be read, is cut short, or is too large
          to open safely;
        * ``UnsupportedImage`` if it has more than 8 bits per pixel.

        A failure to write the picture (a full disk) is not the picture's fault, and is an ``OSError``.
        """


class MaskCodec(Protocol):
    """Masks as PNG pictures, in both directions: the iPad's uploads and the drawings that are kept."""

    def png_size(self, data: bytes) -> tuple[int, int]:
        """``(width, height)`` of a PNG, read from its header without decoding the picture.

        That lets a use case refuse a drawing larger than the image it was drawn on *before* decoding it
        (a PNG is compressed: a few kilobytes can decode into gigabytes). Raises the domain's
        ``InvalidMask`` if the bytes are not a PNG that can be read.
        """

    def decode(self, data: bytes) -> np.ndarray:
        """The pixels of a PNG mask, a boolean array of one row per row of the picture, ``True`` where drawn.

        Raises ``InvalidMask`` if the bytes are not a PNG that can be read.
        """

    def encode(self, pixels: np.ndarray) -> bytes:
        """The 1-bit PNG of a mask: white where ``pixels`` is ``True``. The inverse of ``decode``."""


# --------------------------------------------------------------------------- the export


@dataclass(frozen=True)
class ExportBox:
    """A reference box as the export shows it: where it is, what the expert said of it, who covers it.

    ``box`` is the box (its id and its corners). ``decision`` is the latest verdict on it, ``wrong_box`` or
    ``cleared``, or ``None`` if the expert never gave one (earlier verdicts are history, and are not exported).
    ``linked_annotations`` are the numbers of the annotations that are linked to the box and are not deleted,
    lowest first.
    """

    box: ReferenceBox
    decision: BoxDecision | None
    linked_annotations: tuple[int, ...]


@dataclass(frozen=True)
class ExportImage:
    """An image of the export's scope, with the facts the file states about it and its boxes.

    ``image_id`` is the number the database gave the image, which the file uses as the image's ``id`` (it is
    the same from one export to the next). ``key`` is the image's id in the expert API (``000001``) and
    ``file_name`` its file in the project's images folder. ``width`` and ``height`` are the stored size of the
    original. ``status``, ``annotator``, ``done_at`` and ``active_seconds`` are the work done on it, and
    ``queue_group`` the group of the queue it was in. ``boxes`` come in the order of the boxes file.
    """

    image_id: int
    key: str
    file_name: str
    width: int
    height: int
    status: str
    queue_group: str
    annotator: str | None
    done_at: datetime | None
    active_seconds: float
    boxes: tuple[ExportBox, ...]


@dataclass(frozen=True)
class ExportAnnotation:
    """A live annotation (one that is not deleted) in its current version, with its drawing.

    ``png`` is the 1-bit PNG of the drawing, cropped to ``bbox``, the box that says where in the original image
    the PNG lies (``x1`` and ``y1`` not included): what the ``masks`` table keeps, as it is, and what
    ``decode_mask_png`` and ``Mask.to_full`` turn into the mask on a picture the size of the image.
    ``linked_boxes`` are the ids of the boxes it is linked to, sorted. ``annotator`` is who drew it; ``version``
    counts its saves, ``active_seconds`` is the total time spent on it, ``created_at`` and ``updated_at`` are
    when it was first and last saved.
    """

    annotation_id: int
    image_id: int
    label_id: int
    png: bytes
    bbox: BBox
    unsure: bool
    source: str | None
    linked_boxes: tuple[str, ...]
    annotator: str | None
    version: int
    active_seconds: float
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class ExportSnapshot:
    """What an export is made from: a project's work as it was at one moment.

    ``project`` is the project and ``labels`` all of its labels, used or not. ``include_unfinished`` is the scope
    that was asked for: ``False`` means that ``images`` are the ones that are ``done``, ``True`` that they are
    every image of the project. ``annotations`` are the live annotations of those images, and of no others (an
    annotation of an image that is not in the file would point at nothing). The snapshot is not sorted in any way
    that matters: the COCO document puts everything in order of its numbers (``infrastructure/coco.py``).
    """

    project: Project
    include_unfinished: bool
    labels: tuple[Label, ...]
    images: tuple[ExportImage, ...]
    annotations: tuple[ExportAnnotation, ...]


class ExportReader(Protocol):
    """Takes a snapshot of a project's work for the export."""

    def read(self, project_name: str, *, include_unfinished: bool) -> ExportSnapshot:
        """The project's labels, images (the ``done`` ones, or all of them) and live annotations, at one moment.

        Everything in the snapshot was true at the same instant, whatever the expert saves while it is being
        read: the database is read in one transaction that sees the world as it was when it began. It writes
        nothing and waits for nobody. Raises ``UnknownProject`` for a name that is no project's; an archived
        project can be exported.
        """

    def exists(self, project_name: str) -> bool:
        """Whether a project has exactly this name (case counts). It is how the files of a project are guarded:
        only the name of a project that exists is ever looked for on the disk."""


class CocoBuilder(Protocol):
    """Turns a snapshot into the COCO document (``infrastructure.coco.build_coco`` is the one)."""

    def __call__(self, snapshot: ExportSnapshot, now: datetime) -> dict:
        """The document of spec 8.1 as a dictionary of JSON values, for the moment ``now`` (its ``date_created``).

        It is pure: the same snapshot and moment give the same document, and nothing is read or written. It needs
        a library that the application must not import (the run-length coding of the masks), which is why a
        function is handed to the use case and the use case does not call it by name.
        """


class ExportStore(Protocol):
    """Keeps the COCO documents as files, one folder for each project, and hands them out again.

    An export is never changed or removed once it is written: the training study names the exact file it reads.
    Names of files are matched against a fixed pattern and against what the folder holds; a name is never joined
    into a path as it came. The name of a *project* becomes the name of a folder, so a name that no project can
    have is refused with ``UnknownProject`` by every method, whatever the caller checked.
    """

    def write(self, project_name: str, data: dict, now: datetime) -> dict:
        """Write the document as a new file and return ``{"file", "created_at", "bytes"}``.

        The file is named after the project and the UTC second of ``now`` (``CariesXrays-coco-20261012-153000Z.json``);
        a name that is taken gets ``-2``, ``-3``... and a file that exists is never overwritten. The file appears whole:
        it is written under a hidden temporary name and given its own when it is complete (``infrastructure/files.py``
        says how, and names the one case, a folder that cannot make hard links, where the name shows empty for the
        length of one rename). Raises ``ExportFailed`` if the disk says no, and then nothing is left behind.
        """

    def path(self, project_name: str, file: str) -> Path:
        """The place of one of the project's exports, to be sent as it is. Raises ``UnknownExport``.

        ``file`` is checked against the pattern of an export's name and against what the folder holds, so only
        a real export of that project is ever found, whatever text it is given.
        """

    # Last, because inside the class body the name "list" means this method from here on.
    def list(self, project_name: str) -> list[dict]:
        """The project's exports, newest first: ``[{"file", "created_at", "bytes"}]``.

        ``created_at`` is the second in the file's name, in the JSON time format. A project with none has an empty
        list. Raises ``ExportFailed`` if the folder cannot be read.
        """


# --------------------------------------------------------------------------- the backups


class BackupRunner(Protocol):
    """The work of a backup that needs the outside world: ``pg_dump``, ``pg_restore`` and the server's lock.

    ``Backups`` (``backups.py``) decides what is done and when: the names of the files, how many are kept, the order of
    a restore. This does the copying, tells a restore whether a server is running, and tells the automatic backup whether
    there is any work in the database to save. The copy is a file in the
    format of ``pg_dump --format=custom``, which holds every table with its rows and the masks in them, and ``restore``
    can read it back whole or not at all.

    **The server's lock.** A server that runs holds a lock on the database for as long as it lives (a PostgreSQL
    *advisory lock*: a lock that has no table or row, only a number that every program that cares agrees to respect).
    A restore replaces every table, so it must not run under a server that is working on them; it looks at the lock,
    and takes it itself while it works, so that no server can start in the middle of it either.
    """

    def dump(self, target: Path) -> None:
        """Write a complete copy of the database as the file ``target``, which must not exist yet.

        ``target`` is in the backups folder; the folder is made if it is not there. The file appears under its name
        only when it is whole, and an existing file is never replaced: if ``target`` exists, ``FileExistsError`` is
        raised and the caller tries another name. The database keeps serving meanwhile (``pg_dump`` reads a consistent
        snapshot). Raises ``BackupFailed`` when the copy cannot be made (the tool fails or is not installed, the disk
        says no); the message is a sentence for a person without the path of this computer or a password, and
        nothing is left behind.
        """

    def restore(self, source: Path) -> None:
        """Replace everything in the database with the copy in the file ``source``, all of it or none of it.

        The tables are dropped and made again from the copy in a single transaction: if anything goes wrong, nothing
        has changed. Raises ``BackupFailed`` (the file is not a backup, the tool fails). The caller has checked that
        no server is running, and holds the lock (``hold_server_lock``).
        """

    def hold_server_lock(self) -> AbstractContextManager[bool]:
        """Try to take the server's lock for the length of a ``with`` block; the block is given whether it was taken.

        ``with runner.hold_server_lock() as taken:`` gives ``True`` and holds the lock until the block ends, also when
        it ends by an error, or ``False`` when another program holds it (nothing is held then). The lock is on a
        connection of its own, made for this and kept outside the pool of the program's connections: a pooled
        connection goes back to the pool and keeps its locks, and the lock would outlive the block.
        """

    def server_running(self) -> bool:
        """Whether some program holds the server's lock right now. Looking takes nothing, so it disturbs nobody."""

    def holds_a_project(self) -> bool:
        """Whether the database holds at least one project, archived ones included (an archived project keeps its work).

        It is what the automatic backup asks before it dumps anything: a database with no project at all has no work to
        lose, and an automatic backup of it would only take the place of a good one (``Backups`` keeps the newest ten).
        Looking changes nothing and takes no lock.
        """

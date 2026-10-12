"""Ports: what the use cases need from the outside world, written as Protocols.

Each port is an interface that the application owns and infrastructure implements
(``application/__init__.py`` says why). There are three kinds.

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

The data shapes
---------------

Three small frozen dataclasses carry what is not an aggregate::

    NewImage(key, file_name, width, height, position)         an image file to register
    NewBox(box_id, image_key, bbox, position)                 a reference box to register
    RegisteredImage(key, file_name, position, file_missing)   what a project knows of an image file

Images and boxes are registered when a project is created (and new images on a refresh),
thousands at a time, so they go in through ``add_images`` and ``add_boxes`` in bulk rather than as
one ``ImageTask`` each.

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
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol

from annotator.domain.geometry import BBox
from annotator.domain.images import ImageTask
from annotator.domain.labels import LabelCatalog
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

"""Image work: the use cases of the home screen and of the screen of an image.

The expert opens a project and sees how far it has got, is given the images to work on in order, opens one, draws
on it, and calls it done, or puts it aside for later. ``ImageWork`` is what answers and records all of that::

    work.projects()                        the active projects, with their progress (or why one cannot be used)
    work.queue("CariesXrays")              {"next": ["000007", "000012", ...], "progress": {...}}
    work.review("CariesXrays")             the finished images, the latest first
    work.image("CariesXrays", "000007")    what the screen of an image needs: its size, status, boxes, annotations
    work.original_size(...)                (width, height) of the original picture
    work.display_png(...)                  the file of the picture the iPad draws on
    work.open(..., "pai")                  {"image_id": "000007", "status": "in_progress"}
    work.skip(..., "pai")                  {"image_id": "000007", "status": "skipped"}
    work.finish(..., "pai")                {"image_id": "000007", "status": "done"}
    work.heartbeat(..., seconds)           {"image_id": "000007"}: the time the expert has spent on it

The three that change the status are the ``ImageTask``'s methods (``open``, ``skip`` and ``finish``, in
``domain/images.py``), and so are their rules: an image that is done stays done when it is opened for review,
``finish`` is refused while a box is left open (``UnresolvedBoxes``, which says which), a heartbeat counts at most
120 seconds. This module finds and locks the project, loads the image, calls the method, saves the image and
commits; the ``ImageTask`` does the thinking.

Where the size of an image comes from
--------------------------------------

An image's size is read from its file once, when the image is registered (``ProjectSetup``), and kept in the
database. So ``image`` and ``original_size`` do not open the file: the screen of an image does not wait for a
disk, and it still works when the picture has gone from the folder. Only ``display_png`` needs the
file, because it is the picture itself. It asks the ``DisplayImages`` port, *after* the unit of work has ended:
making a picture can take half a second, and a database transaction must not wait for it.

The list of projects
--------------------

``projects()`` is the first thing the iPad asks. It lists the projects that are not archived, sorted by name, and
each is one of two shapes, so that one project that cannot be used does not hide the others::

    {"name": "CariesXrays", "images_total": 3000, "images_done": 812, "boxes_total": 4120, "boxes_resolved": 1203}
    {"name": "Dentes", "error": "'dentes/images' is not a folder in the data folder"}
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from annotator.application.expert import find_project
from annotator.application.ports import Clock, DataFolder, DisplayImages, Queries, UnitOfWork
from annotator.application.views import image_view
from annotator.domain.images import ImageTask
from annotator.domain.projects import Project


class ImageWork:
    """The use cases of the images. Make one with the unit of work, the queries, the data folder, the display
    images and the clock.

    ``uow`` is a function that makes a new unit of work each time it is called, so that every use case is one
    transaction of its own (``infrastructure.unit_of_work.unit_of_work_factory``).
    """

    def __init__(self, uow: Callable[[], UnitOfWork], queries: Queries, data: DataFolder, display: DisplayImages,
                 clock: Clock):
        self._uow = uow
        self._queries = queries
        self._data = data
        self._display = display
        self._clock = clock

    # ----------------------------------------------------------------------- the home screen

    def projects(self) -> list[dict]:
        """The projects that are not archived, sorted by name, each with its progress or its error.

        ``{"name", "images_total", "images_done", "boxes_total", "boxes_resolved"}`` for a project that works and
        ``{"name", "error"}`` for one whose images folder cannot be read now; ``error`` says why. (An archived
        project is not listed at all.)
        """
        with self._uow() as work:
            active = work.projects.list(include_archived=False)
        listing = []
        for project in active:
            problem = self._data.folder_problem(project.images_dir)
            if problem is None:
                listing.append({"name": project.name, **self._queries.progress(project.project_id)})
            else:
                listing.append({"name": project.name, "error": problem})
        return listing

    def queue(self, project: str) -> dict:
        """The images still to do, in the order to do them, and the progress of the project.

        ``{"next": ["000007", ...], "progress": {"images_total", "images_done", "boxes_total",
        "boxes_resolved"}}``. The images that are not done come first by their place in the queue, then the
        skipped ones, the one skipped longest ago first (``domain.queue.work_queue``).
        """
        with self._uow() as work:
            found = find_project(work, self._data, project)
        return {"next": self._queries.work_queue(found.project_id),
                "progress": self._queries.progress(found.project_id)}

    def review(self, project: str) -> list[dict]:
        """The finished images as ``{"image_id", "done_at"}``, the one finished last first.

        ``done_at`` is text in the JSON time format (UTC, with milliseconds).
        """
        with self._uow() as work:
            found = find_project(work, self._data, project)
        return self._queries.review_list(found.project_id)

    # ----------------------------------------------------------------------- the screen of an image

    def image(self, project: str, key: str) -> dict:
        """What the screen of an image needs: ``views.image_view``.

        The size and the scale of the display image, the status, the boxes with their verdicts, and the
        annotations that are not deleted. Raises ``UnknownImage``.
        """
        with self._uow() as work:
            found, task = self._load(work, project, key)
            catalog = work.labels.get(found.project_id)
        return image_view(task, catalog)

    def original_size(self, project: str, key: str) -> tuple[int, int]:
        """``(width, height)`` of the original picture, in whose pixels the boxes and the masks are.

        It comes from the database, where it was stored when the image was registered: the file is not opened.
        Raises ``UnknownImage``.
        """
        with self._uow() as work:
            _, task = self._load(work, project, key)
        return task.width, task.height

    def display_png(self, project: str, key: str) -> Path:
        """The file of the picture the iPad draws on, made if it is not there yet.

        The picture is made after the unit of work has ended (see the module docstring). Raises
        ``UnknownImage``, and the picture's own errors as they come from ``DisplayImages``: ``ImageFileMissing``,
        ``UnreadableImage`` and ``UnsupportedImage``.
        """
        with self._uow() as work:
            found, task = self._load(work, project, key)
        return self._display.display_png(found, task)

    # ----------------------------------------------------------------------- the status of an image

    def open(self, project: str, key: str, annotator: str) -> dict:
        """The expert starts working on the image: ``{"image_id", "status"}``, the status it has afterwards.

        A new image, or one that was skipped, becomes ``in_progress`` for ``annotator``. An image that is
        ``done`` (opened from the review list) stays done, and one that is in progress is left alone, who and
        when included.
        """
        task = self._change(project, key, lambda task, now: task.open(annotator, now))
        return {"image_id": key, "status": task.status}

    def skip(self, project: str, key: str, annotator: str) -> dict:
        """Put the image aside; it comes back after the others. Answers ``{"image_id", "status": "skipped"}``."""
        task = self._change(project, key, lambda task, now: task.skip(annotator, now))
        return {"image_id": key, "status": task.status}

    def finish(self, project: str, key: str, annotator: str) -> dict:
        """Mark the image done, if every one of its boxes is dealt with. Answers ``{"image_id", "status": "done"}``.

        Raises ``UnresolvedBoxes``, whose ``box_ids`` are the boxes that have no annotation and are not flagged as
        wrong; the image is not changed then.
        """
        task = self._change(project, key, lambda task, now: task.finish(annotator, now))
        return {"image_id": key, "status": task.status}

    def heartbeat(self, project: str, key: str, seconds: float) -> dict:
        """Add the seconds the expert spent on the image since the last report: ``{"image_id"}``.

        The iPad reports every 30 seconds or so while the image is open and in use. A report counts for between
        0 and 120 seconds: more is cut to 120, and a negative number, or one that is not a number, counts for 0.
        """
        self._change(project, key, lambda task, now: task.add_time(seconds))
        return {"image_id": key}

    # ----------------------------------------------------------------------- the shape of a change

    def _load(self, work: UnitOfWork, project: str, key: str, *, lock: bool = False) -> tuple[Project, ImageTask]:
        """The project and the image, found in an open unit of work; ``lock=True`` locks the project first."""
        found = find_project(work, self._data, project, lock=lock)
        return found, work.images.get(found.project_id, key, has_boxes=found.has_boxes)

    def _change(self, project: str, key: str, change: Callable[[ImageTask, datetime], object]) -> ImageTask:
        """The shape of every write to an image: lock the project, load the image, change it, save, commit.

        ``change`` is called with the image and the moment (``Clock.now``). If it raises, the unit of work ends
        without a commit and nothing is saved. Returns the image as it is after the change.
        """
        with self._uow() as work:
            _, task = self._load(work, project, key, lock=True)
            change(task, self._clock.now())
            work.images.save(task)
            work.commit()
        return task

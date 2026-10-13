"""Fakes: in-memory stand-ins for the ports of the application, so that its tests need no database and no disk.

A use case asks for what it needs through ports (``application/ports.py``): repositories, a unit of work,
queries, the data folder, a clock. In the running program those are answered by PostgreSQL and the disk; in
the tests of the use cases they are answered by the classes below, which keep everything in Python
dictionaries. A test of ``ProjectSetup`` then runs in milliseconds, and it sees exactly what the use case
did to the store, with nothing to start and nothing to clean up afterwards.

What is here::

    FakeStore                       the committed state: dicts of domain objects (projects, label
                                    catalogues, image tasks). Helpers for tests: project(name),
                                    task(name, key), queue_of(name), copy(), same_as(other)
    FakeUnitOfWork(store)           a transaction: works on a copy of the store, and commit() makes the copy
                                    the store's; leaving without a commit throws the copy away
    FakeProjectRepository,          the three repositories, working on that copy
    FakeLabelCatalogRepository,
    FakeImageTaskRepository
    FakeQueries(store)              the screens' lists and counts, computed from the committed store with
                                    the domain's own rules (``domain.queue``, ``ImageTask.box_states``)
    FakeDataFolder(images, json_files, problems, scan_problems)
                                    the data root, as dictionaries a test can change between two calls
    FixedClock(now)                 says the same moment until the test moves it (``advance(seconds)``)
    tiny_data_folder()              a FakeDataFolder holding the tiny dataset of ``annotator.devdata``
    store, data, clock              pytest fixtures: an empty store, the tiny data folder, a clock at NOW

A test module that wants the fixtures imports them, and pytest finds them by their names there::

    from fakes import clock, data, store  # noqa: F401  (pytest fixtures)

A use case is built over the fakes like this, and a test then looks at the store::

    setup = ProjectSetup(lambda: FakeUnitOfWork(store), FakeQueries(store), data, clock)
    setup.create(ProjectRequest("tiny", "tiny/images", "tiny/boxes.json", "tiny/splits.json"))
    [task.key for task in store.queue_of("tiny")]            # ["img_c", "img_a", "img_b"]

To start a test with the tiny project already there, make it through the use case as above, or through
the repositories, with the helper that the PostgreSQL tests use (it only calls methods of the ports)::

    with FakeUnitOfWork(store) as work:
        seed_tiny(work)                                      # persistence_support.seed_tiny
        work.commit()

Where a fake is stricter than the real thing
--------------------------------------------

A fake that accepts whatever it is given lets a wrong use case pass its tests. These are stricter, on
purpose, in three places:

* **Copies.** A repository hands out a copy of what it holds and keeps a copy of what it is given, as a
  database does, so a use case that changes a project and forgets to save it loses the change, here as in
  production. A fake that handed out the stored object itself would keep the change by luck.
* **The lock.** Every use case that writes locks its project first (spec 4.6). The real unit of work cannot
  tell whether a use case forgot, but the fake can: a write to a project that this unit of work has not
  locked (``lock_project``) or created (``projects.add``) fails with an ``AssertionError`` that says so.
* **The numbers.** The numbers a database gives (of annotations and masks) are never given twice, not even
  if the transaction that took them is rolled back, because they come from sequences. Here they come from
  ``domain_support.FakeRepository``, which is also the one place that states what saving a task does
  (it numbers the new annotations, gives each drawing a mask number and clears the notes the aggregate
  left), so the save contract is written once and the fakes cannot disagree with the domain tests.

What the fakes do not show: each unit of work works on a snapshot taken when it begins, and two units open
together do not wait for each other. Waiting for the lock, and PostgreSQL's isolation, are tested with the
real unit of work (``test_infrastructure_unit_of_work.py``).
"""

import copy
from collections.abc import Collection, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from types import TracebackType

import pytest

from annotator.application.ports import FolderScan, ImageFile, NewBox, NewImage, RegisteredImage
from annotator.application.views import format_time
from annotator.domain.boxes import ReferenceBox
from annotator.domain.errors import (
    InvalidPath,
    ProjectExists,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownProject,
)
from annotator.domain.images import ImageTask
from annotator.domain.labels import LabelCatalog
from annotator.domain.projects import Project
from annotator.domain.queue import QueueEntry, QueuePosition, work_queue
from annotator.infrastructure.png_codec import encode_mask_png

from domain_support import BOXES, FILES, NOW, FakeRepository
from persistence_support import SPLITS

# A moment before any other, for sorting labels that have never been used.
_EARLIEST = datetime.min.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------- the store


class FakeStore:
    """The committed state of the fake database: dicts of domain objects, held in memory.

    ``projects`` and ``catalogs`` are by ``project_id``; ``images`` is by ``project_id`` and then by image
    key, in the order the images were registered. ``numbers`` gives the numbers of annotations and masks
    (see the module docstring). The methods below the first three are for tests, to look at the state.
    The objects they return are the stored ones: look, do not change.
    """

    def __init__(self):
        self.projects: dict[int, Project] = {}
        self.catalogs: dict[int, LabelCatalog] = {}
        self.images: dict[int, dict[str, ImageTask]] = {}
        self.last_project_id = 0
        self.last_image_id = 0
        self.numbers = FakeRepository()

    def copy(self) -> "FakeStore":
        """A copy a unit of work can change freely. It shares ``numbers``: sequences are not rolled back."""
        twin = copy.copy(self)             # a shallow copy: the counters are numbers, ``numbers`` is shared
        twin.projects, twin.catalogs, twin.images = copy.deepcopy((self.projects, self.catalogs, self.images))
        return twin

    def adopt(self, other: "FakeStore") -> None:
        """Take ``other``'s state as the committed one: how a commit swaps the unit of work's copy in."""
        self.projects, self.catalogs, self.images = other.projects, other.catalogs, other.images
        self.last_project_id, self.last_image_id = other.last_project_id, other.last_image_id

    def same_as(self, other: "FakeStore") -> bool:
        """True if the two hold equal projects, catalogues and image tasks: the test "nothing was saved"."""
        return (self.projects, self.catalogs, self.images) == (other.projects, other.catalogs, other.images)

    def project(self, name: str) -> Project:
        """The stored project with exactly this name. Raises ``UnknownProject``."""
        for project in self.projects.values():
            if project.name == name:
                return project
        raise UnknownProject(name)

    def task(self, name: str, key: str) -> ImageTask:
        """The stored task of image ``key`` of the project ``name``. Raises ``UnknownProject``, ``UnknownImage``."""
        tasks = self.images.get(self.project(name).project_id, {})
        if key not in tasks:
            raise UnknownImage(key)
        return tasks[key]

    def queue_of(self, name: str) -> list[ImageTask]:
        """The stored tasks of the project's images in the order of its queue (rank, then key)."""
        tasks = self.images.get(self.project(name).project_id, {})
        return sorted(tasks.values(), key=lambda task: (task.queue_rank, task.key))


# --------------------------------------------------------------------------- the unit of work


class _FakeRepository:
    """What the three fake repositories share: the unit of work's copy of the store, and its locks."""

    def __init__(self, work: FakeStore, locked: set[int]):
        self._work = work
        self._locked = locked

    def _write_to(self, project_id: int) -> None:
        """Fail unless this unit of work holds the lock of the project (see "The lock" above)."""
        if project_id not in self._locked:
            raise AssertionError(f"the project {project_id} is written to before it is locked: a use case "
                                 f"that writes must call lock_project first (spec 4.6)")


class FakeProjectRepository(_FakeRepository):
    """The projects (port: ``ProjectRepository``)."""

    def add(self, project: Project) -> Project:
        if any(stored.name_key == project.name_key for stored in self._work.projects.values()):
            raise ProjectExists(project.name)
        self._work.last_project_id += 1
        project.project_id = self._work.last_project_id
        self._work.projects[project.project_id] = copy.deepcopy(project)
        self._work.catalogs[project.project_id] = LabelCatalog(project.project_id, [], 0)
        self._work.images[project.project_id] = {}
        self._locked.add(project.project_id)      # nobody else can see the new row: it is nobody else's to lock
        return project

    def get(self, name: str) -> Project:
        for stored in self._work.projects.values():
            if stored.name == name:
                return copy.deepcopy(stored)
        raise UnknownProject(name)

    def lock(self, name: str) -> Project:
        project = self.get(name)
        self._locked.add(project.project_id)
        return project

    def save(self, project: Project) -> None:
        self._write_to(project.project_id)
        if project.project_id not in self._work.projects:
            raise UnknownProject(project.name)
        self._work.projects[project.project_id] = copy.deepcopy(project)

    def delete(self, project: Project) -> None:
        self._write_to(project.project_id)
        if project.project_id not in self._work.projects:
            raise UnknownProject(project.name)
        for owned in (self._work.projects, self._work.catalogs, self._work.images):
            del owned[project.project_id]

    def save_queue_positions(self, project_id: int, positions: Mapping[str, QueuePosition]) -> None:
        self._write_to(project_id)
        tasks = self._work.images.get(project_id, {})
        for key, position in positions.items():
            if key in tasks:
                tasks[key].queue_group, tasks[key].queue_rank = position.group, position.rank

    # Last, because inside the class body the name "list" means this method from here on.
    def list(self, *, include_archived: bool) -> list[Project]:
        wanted = [project for project in self._work.projects.values() if include_archived or not project.archived]
        return [copy.deepcopy(project) for project in sorted(wanted, key=lambda project: project.name)]


class FakeLabelCatalogRepository(_FakeRepository):
    """The label catalogues (port: ``LabelCatalogRepository``)."""

    def get(self, project_id: int) -> LabelCatalog:
        if project_id not in self._work.catalogs:
            raise LookupError(f"there is no label catalogue for the project number {project_id}")
        return copy.deepcopy(self._work.catalogs[project_id])

    def save(self, catalog: LabelCatalog) -> None:
        self._write_to(catalog.project_id)
        if catalog.project_id not in self._work.catalogs:
            raise LookupError(f"there is no label catalogue for the project number {catalog.project_id}")
        self._work.catalogs[catalog.project_id] = copy.deepcopy(catalog)


class FakeImageTaskRepository(_FakeRepository):
    """The images of the projects and the work on them (port: ``ImageTaskRepository``)."""

    def _tasks(self, project_id: int) -> dict[str, ImageTask]:
        """The project's stored tasks by key; none for a project that is not there."""
        return self._work.images.get(project_id, {})

    def add_images(self, project_id: int, images: Sequence[NewImage]) -> None:
        self._write_to(project_id)
        tasks = self._tasks(project_id)
        for image in images:
            if image.key in tasks:
                raise ValueError(f"the project already has an image {image.key!r}")
            self._work.last_image_id += 1
            tasks[image.key] = ImageTask(
                image_id=self._work.last_image_id, key=image.key, file_name=image.file_name,
                width=image.width, height=image.height, queue_group=image.position.group,
                queue_rank=image.position.rank, file_missing=False, status="todo", annotator=None,
                opened_at=None, done_at=None, skipped_at=None, active_seconds=0.0, has_boxes=False, boxes=())

    def add_boxes(self, project_id: int, boxes: Sequence[NewBox]) -> None:
        self._write_to(project_id)
        tasks = self._tasks(project_id)
        for box in boxes:
            if box.image_key not in tasks:
                raise UnknownImage(box.image_key)         # before any is added: all or none
        for box in sorted(boxes, key=lambda box: box.position):       # an image lists its boxes in file order
            task = tasks[box.image_key]
            task.boxes = (*task.boxes, ReferenceBox(box.box_id, box.bbox))
            task.has_boxes = True

    def registered(self, project_id: int) -> dict[str, RegisteredImage]:
        tasks = sorted(self._tasks(project_id).values(), key=lambda task: (task.queue_rank, task.key))
        return {task.key: RegisteredImage(task.key, task.file_name, QueuePosition(task.queue_group, task.queue_rank),
                                          task.file_missing) for task in tasks}

    def set_file_missing(self, project_id: int, missing: Collection[str]) -> None:
        self._write_to(project_id)
        for task in self._tasks(project_id).values():
            task.file_missing = task.key in missing        # the whole answer: the others are cleared

    def get(self, project_id: int, key: str, *, has_boxes: bool) -> ImageTask:
        if key not in self._tasks(project_id):
            raise UnknownImage(key)
        task = copy.deepcopy(self._tasks(project_id)[key])
        task.has_boxes = has_boxes              # a fact of the project, which the row does not keep
        return task

    def image_of_annotation(self, project_id: int, annotation_id: int) -> str:
        for task in self._tasks(project_id).values():
            if any(annotation.annotation_id == annotation_id for annotation in task.annotations):
                return task.key
        raise UnknownAnnotation(annotation_id)

    def image_of_box(self, project_id: int, box_id: str) -> str:
        for task in self._tasks(project_id).values():
            if any(box.box_id == box_id for box in task.boxes):
                return task.key
        raise UnknownBox(box_id)

    def find_by_client_uuid(self, project_id: int, client_uuid: str) -> tuple[str, int] | None:
        for task in self._tasks(project_id).values():
            for annotation in task.annotations:
                if annotation.client_uuid == client_uuid:
                    return task.key, annotation.annotation_id
        return None

    def count_label_uses(self, project_id: int, label_id: int) -> int:
        return sum(annotation.label_id == label_id
                   for task in self._tasks(project_id).values() for annotation in task.annotations)

    def project_has_work(self, project_id: int) -> bool:
        return any(task.annotations or task.latest_decisions for task in self._tasks(project_id).values())

    def save(self, task: ImageTask) -> None:
        owners = [(project_id, key) for project_id, tasks in self._work.images.items()
                  for key, stored in tasks.items() if stored.image_id == task.image_id]
        if not owners:
            raise UnknownImage(task.key)
        project_id, key = owners[0]
        self._write_to(project_id)
        self._work.numbers.save(task)       # numbers the new annotations, a mask to each drawing, clears the notes
        self._work.images[project_id][key] = copy.deepcopy(task)


class FakeUnitOfWork:
    """One transaction on the fake store (port: ``UnitOfWork``).

    On entering it takes a copy of the committed store, and the three repositories work on that copy.
    ``commit()`` makes (a copy of) it the committed state; leaving the block without a commit, normally or
    by an error, throws it away, so a use case that fails leaves nothing saved. Like the real one, it can be
    used after a commit: what is done afterwards is lost unless it is committed again.
    """

    projects: FakeProjectRepository
    labels: FakeLabelCatalogRepository
    images: FakeImageTaskRepository

    def __init__(self, store: FakeStore):
        self._store = store
        self._work: FakeStore | None = None
        self._locked: set[int] = set()

    def __enter__(self) -> "FakeUnitOfWork":
        self._work = self._store.copy()
        self._locked = set()                    # the locks of a transaction end with it
        self.projects = FakeProjectRepository(self._work, self._locked)
        self.labels = FakeLabelCatalogRepository(self._work, self._locked)
        self.images = FakeImageTaskRepository(self._work, self._locked)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self._work = None                       # what was not committed goes with the copy

    def commit(self) -> None:
        if self._work is None:
            raise RuntimeError("the unit of work is not open: use it in a 'with' block")
        self._store.adopt(self._work.copy())    # a copy, so that what comes after a commit is not committed

    def lock_project(self, name: str) -> Project:
        return self.projects.lock(name)


# --------------------------------------------------------------------------- the queries


class FakeQueries:
    """The read queries, computed from the committed store with the domain's rules (port: ``Queries``).

    They read the store itself and not a unit of work's copy: like the real ones, they see what is committed.
    """

    def __init__(self, store: FakeStore):
        self._store = store

    def _tasks(self, project_id: int) -> list[ImageTask]:
        return list(self._store.images.get(project_id, {}).values())

    def progress(self, project_id: int) -> dict:
        tasks = self._tasks(project_id)
        boxes = [state for task in tasks for state in task.box_states()]
        return {"images_total": len(tasks), "images_done": sum(task.status == "done" for task in tasks),
                "boxes_total": len(boxes), "boxes_resolved": sum(state.resolved for state in boxes)}

    def work_queue(self, project_id: int) -> list[str]:
        return work_queue(QueueEntry(task.key, task.status, task.queue_rank, task.skipped_at)
                          for task in self._tasks(project_id))

    def review_list(self, project_id: int) -> list[dict]:
        done = sorted((task for task in self._tasks(project_id) if task.status == "done"), key=lambda task: task.key)
        done.sort(key=lambda task: task.done_at, reverse=True)       # a stable sort: ties stay in key order
        return [{"image_id": task.key, "done_at": format_time(task.done_at)} for task in done]

    def label_listing(self, project_id: int) -> list[dict]:
        catalog = self._store.catalogs.get(project_id)
        annotations = [annotation for task in self._tasks(project_id) for annotation in task.annotations]

        def uses(label):
            return [annotation for annotation in annotations if annotation.label_id == label.label_id]

        def picker_order(label):          # used most recently first, the unused last; then the newer label
            used = [annotation.updated_at for annotation in uses(label)]
            return bool(used), max(used, default=_EARLIEST), label.created_at, label.label_id

        labels = sorted(catalog.labels if catalog else [], key=picker_order, reverse=True)
        return [{"label_id": label.label_id, "name": label.name, "color": label.color, "n_uses": len(uses(label))}
                for label in labels]

    def mask_png(self, project_id: int, annotation_id: int):
        for task in self._tasks(project_id):
            for annotation in task.annotations:
                if annotation.annotation_id == annotation_id:
                    drawn = [version.new_mask for version in self._store.numbers.history(annotation)
                             if version.new_mask is not None]
                    return encode_mask_png(drawn[-1].pixels), drawn[-1].bbox
        raise UnknownAnnotation(annotation_id)

    def project_summaries(self) -> list[dict]:
        return [self._summary(project) for project in sorted(self._store.projects.values(), key=lambda p: p.name)]

    def _summary(self, project: Project) -> dict:
        tasks = self._tasks(project.project_id)
        boxes = [state for task in tasks for state in task.box_states()]
        annotations = [annotation for task in tasks for annotation in task.annotations]
        moments = [moment for task in tasks for moment in (task.opened_at, task.done_at, task.skipped_at)]
        moments += [annotation.updated_at for annotation in annotations]
        moments += [decision.decided_at for task in tasks for decision in task.latest_decisions.values()]
        return {
            "name": project.name, "archived": project.archived, "created_at": format_time(project.created_at),
            "images_dir": project.images_dir, "boxes_file": project.boxes_file, "queue_file": project.queue_file,
            "queue_order": list(project.queue_order),
            "groups": sorted(project.queue_groups),         # by name: the database cannot keep the file's order
            "images_total": len(tasks), "images_done": sum(task.status == "done" for task in tasks),
            "images_missing": sum(task.file_missing for task in tasks),
            "boxes_total": len(boxes), "boxes_resolved": sum(state.resolved for state in boxes),
            "annotations": sum(not annotation.deleted for annotation in annotations),
            "last_activity": format_time(max((moment for moment in moments if moment is not None), default=None)),
            "can_delete": not annotations and not any(task.latest_decisions for task in tasks),
        }


# --------------------------------------------------------------------------- the data folder and the clock


class FakeDataFolder:
    """The data root as dictionaries (port: ``DataFolder``). A test changes them between two calls.

    * ``images``: folder path -> its pictures, a list of ``ImageFile``. A folder that is not a key does not exist.
    * ``json_files``: file path -> its parsed content. A path that is not a key is not a file.
    * ``problems``: path -> what is wrong with it, for a folder or a file that is there but cannot be read: a
      folder in it is refused by ``scan_images`` and told by ``folder_problem``; a file in it fails
      ``read_json`` with a ``ValueError``.
    * ``scan_problems``: folder path -> the lines of problems that a scan of the folder reports (a file that is
      not a picture, two files with one key); the files they are about are simply not in ``images``.
    """

    def __init__(self, images: dict[str, list[ImageFile]], json_files: dict[str, object],
                 problems: dict[str, str] | None = None, scan_problems: dict[str, list[str]] | None = None):
        self.images = images
        self.json_files = json_files
        self.problems = {} if problems is None else problems
        self.scan_problems = {} if scan_problems is None else scan_problems

    def listing(self) -> dict:
        folders = [{"path": path, "images": len(files)} for path, files in sorted(self.images.items()) if files]
        return {"folders": folders, "json_files": sorted(self.json_files)}

    def scan_images(self, images_dir: str) -> FolderScan:
        if images_dir in self.problems:
            raise InvalidPath(self.problems[images_dir])
        if images_dir not in self.images:
            raise InvalidPath(f"{images_dir!r} is not a folder in the data folder")
        return FolderScan(images=sorted(self.images[images_dir], key=lambda image: image.key),
                          problems=list(self.scan_problems.get(images_dir, [])))

    def read_json(self, path: str) -> object:
        if path in self.problems:
            raise ValueError(self.problems[path])
        if path not in self.json_files:
            raise InvalidPath(f"{path!r} is not a file in the data folder")
        return copy.deepcopy(self.json_files[path])

    def folder_problem(self, images_dir: str) -> str | None:
        if images_dir in self.problems:
            return self.problems[images_dir]
        if images_dir not in self.images:
            return f"{images_dir!r} is not a folder in the data folder"
        return None


class FixedClock:
    """A clock that says the same moment until the test moves it (port: ``Clock``)."""

    def __init__(self, now: datetime):
        if now.tzinfo is None:
            raise ValueError("a clock's moment must know its time zone (UTC), like the real clock's")
        self._now = now

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        """Let ``seconds`` pass."""
        self._now += timedelta(seconds=seconds)


def tiny_data_folder() -> FakeDataFolder:
    """The tiny dataset of ``annotator.devdata`` as a fake data folder: ``tiny`` and ``plain``.

    ``tiny/images`` holds img_a.png, img_b.png and img_c.jpg (300 x 200 each); ``tiny/boxes.json`` has the
    three boxes and ``tiny/splits.json`` the queue (img_c first, then img_a, then img_b; no "val" group, on
    purpose). ``plain/images`` holds the same three pictures and has no JSON files.
    """
    pictures = [ImageFile(key, file_name, 300, 200) for key, file_name in FILES.items()]
    boxes_file = {key: [{"box_id": box.box_id, "xmin": box.bbox.x0, "ymin": box.bbox.y0,
                         "xmax": box.bbox.x1, "ymax": box.bbox.y1} for box in boxes]
                  for key, boxes in BOXES.items()}
    return FakeDataFolder(images={"tiny/images": list(pictures), "plain/images": list(pictures)},
                          json_files={"tiny/boxes.json": boxes_file, "tiny/splits.json": copy.deepcopy(SPLITS)},
                          problems={})


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def store() -> FakeStore:
    """An empty fake store."""
    return FakeStore()


@pytest.fixture
def data() -> FakeDataFolder:
    """The tiny data folder (``tiny_data_folder``): a test may change it."""
    return tiny_data_folder()


@pytest.fixture
def clock() -> FixedClock:
    """A fixed clock at ``domain_support.NOW`` (2026-10-11 09:00:00 UTC)."""
    return FixedClock(NOW)

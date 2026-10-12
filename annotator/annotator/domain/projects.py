"""Projects: what a project is, and the rules for its name, its data paths and its queue order.

Everything the annotator does happens inside a *project*. A project has its own images, its own
label list, its own annotations, progress and exports; nothing is shared between projects, so
the first project (CariesXrays) and a completely different one later never mix.

In the first version a project was a folder with a ``project.yaml`` in it. Now it is a row of the
database, and in the domain a ``Project`` object that holds the same few facts::

    name          CariesXrays
    images_dir    cariesxrays/images             the folder of images
    boxes_file    cariesxrays/boxes.json         optional: reference boxes to review
    queue_file    cariesxrays/splits.json        optional: the priority order
    queue_order   (test_expert_priority, test, val, train)
                                                 the queue file's groups, first to work on first
    queue_groups  {"test": ["img_c", "img_a"], ...}
                                                 the queue file's lists, as they were read
    archived      False
    created_at    when the project was made

**The name** becomes a part of a web address, so it is kept simple: 1 to 64 letters (no accents),
digits, "_" or "-" (``check_project_name``). Two names that differ only in case are the same
name, so ``CariesXrays`` and ``cariesxrays`` cannot both exist; ``name_key``, the name in lower
case, is the form the database makes unique.

**The paths** are relative to the *data root*, the one folder where the datasets live (in the
container, ``/app/data``, which is read only). A project that says ``cariesxrays/images`` does
not care where the data root is on this machine, so the data folder can be mounted somewhere
else, or copied to another computer, without editing the project. ``check_data_path`` is the
first fence around a path that comes from outside: it accepts only a plain relative path written
with "/", and refuses one that is absolute, that goes up with ``..``, or that names a hidden
file or folder (``.hidden``)::

    check_data_path("./cariesxrays/images")   "cariesxrays/images"
    check_data_path("../secrets")             InvalidPath
    check_data_path("/etc")                   InvalidPath

It looks at the text and never at the disk, so it cannot know whether the folder exists or whether
a link inside it leads somewhere else. The data folder adapter in infrastructure checks that when
it resolves the path, and refuses one that leaves the data root.

**The queue.** The images of a project are worked on in an order. The queue file groups image
keys in lists (``test_expert_priority``, ``test``, ...), and ``queue_order`` says which groups
count and which one comes first. A name in the order that the file does not have simply has no
images, and a group of the file that the order leaves out is treated as unqueued. The lists are
kept in ``queue_groups`` as they were read, so that the order can change later without reading the
file again. Turning the groups and the order into a place for each image is the job of
``queue.assign_positions``; the project only holds the facts. ``queue_order`` has no repeats and
no blank names (``InvalidQueueOrder``).

**Archived.** An archived project is hidden from the expert but loses nothing: its images,
labels and annotations stay, and ``unarchive`` brings it back. Deleting a project is a different
thing, allowed only while it has no work in it, and it is not decided here: the work belongs to
other objects, so the use case that deletes checks it, under the project's lock.

**Two ways to make a project.** ``Project.new`` is for a project that is being created: it checks
every field, starts it unarchived and without a number (the database gives that when it is saved)
and stamps it with the moment it was given. The plain constructor, ``Project(...)``, checks
nothing: it is how the repository rebuilds a project that was checked when it was created.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from annotator.domain.errors import InvalidPath, InvalidProjectName, InvalidQueueOrder

# A project name becomes part of a web address, so it is kept simple: 1 to 64 letters (no
# accents), digits, "_" or "-". fullmatch (rather than ^...$) matters: "$" would also accept a
# name followed by a line break.
_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
_NAME_RULE = "use 1 to 64 letters (A-Z, a-z), digits, '_' or '-'"


def check_project_name(name: str) -> str:
    """Return ``name`` if it is a valid project name; raise ``InvalidProjectName`` if not."""
    if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
        raise InvalidProjectName(f"invalid project name {name!r}: {_NAME_RULE}")
    return name


def check_data_path(path: str) -> str:
    """Return ``path`` cleaned if it is a plain path inside the data root; else ``InvalidPath``.

    The path must be relative, written with "/" (POSIX), not empty, and made of parts that are not
    ``..`` and do not start with a dot, so ``.hidden`` is refused too. A backslash is refused:
    it is not a separator here, and on another system it could be. A leading ``./`` is only a
    way of writing the same path and is removed; every other oddity is refused and not repaired,
    so that the path a project stores is the path it was given: ``a//b`` and ``a/b/`` are
    errors, not ``a/b``. Whether the path exists is not checked (see the module docstring).
    """
    if not isinstance(path, str):
        raise InvalidPath(f"{path!r} is not a path inside the data folder: a path is text")
    cleaned = path.removeprefix("./")
    if not cleaned:
        raise _bad_path(path, "it is empty")
    if "\\" in cleaned:
        raise _bad_path(path, "it has a backslash, and paths are written with '/'")
    if cleaned.startswith("/"):
        raise _bad_path(path, "it is absolute, and a path must be relative to the data folder")
    for part in cleaned.split("/"):
        if not part:
            raise _bad_path(path, "it has an empty part (two '/' in a row, or one at the end)")
        if part == "..":
            raise _bad_path(path, "it goes up with '..'")
        if part.startswith("."):
            raise _bad_path(path, "a part of it starts with a dot, and hidden files and folders "
                                  "are not allowed")
    return cleaned


def _bad_path(path: str, reason: str) -> InvalidPath:
    """The error for a refused path, naming the path and the reason."""
    return InvalidPath(f"{path!r} is not a path inside the data folder: {reason}")


def _check_queue_order(order: Sequence[str]) -> tuple[str, ...]:
    """The queue order as a tuple if it names groups, none blank, none twice; else an error."""
    not_a_list = "the queue order must be a list of group names, like ['test', 'train']"
    if isinstance(order, str):   # a str is a sequence of characters: "test" would become t, e, s, t
        raise InvalidQueueOrder(not_a_list)
    groups = tuple(order)
    if not all(isinstance(group, str) for group in groups):
        raise InvalidQueueOrder(not_a_list)
    if any(not group.strip() for group in groups):
        raise InvalidQueueOrder("the queue order has a blank group name")
    repeated = sorted(group for group, count in Counter(groups).items() if count > 1)
    if repeated:
        raise InvalidQueueOrder("the queue order names a group more than once: "
                                + ", ".join(repr(group) for group in repeated))
    return groups


def _copy_queue_groups(groups: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """A copy of the queue file's lists, ``{group: [image key, ...]}``; ``ValueError`` if not that.

    The project keeps its own copy, so that whoever made the dictionary cannot change the
    project's queue by changing it afterwards.
    """
    well_formed = isinstance(groups, Mapping) and all(
        isinstance(group, str) and isinstance(keys, (list, tuple))
        and all(isinstance(key, str) for key in keys)
        for group, keys in groups.items())
    if not well_formed:
        raise ValueError("queue_groups must map each group name to a list of image keys, "
                         "like {'test': ['img_a', 'img_b']}")
    return {group: list(keys) for group, keys in groups.items()}


@dataclass
class Project:
    """One annotation project: its name, where its data is, how its images are queued.

    The fields are those of the table in the module docstring. ``project_id`` is ``None`` until
    the project is saved. ``images_dir``, ``boxes_file`` and ``queue_file`` are paths relative
    to the data root (``boxes_file`` and ``queue_file`` are ``None`` when the project has none),
    ``queue_order`` is a tuple of group names and ``queue_groups`` maps each group of the queue
    file to its list of image keys. ``created_at`` is a ``datetime`` in UTC.

    A project is an aggregate root: its methods are the way to change it. The reference boxes
    are fixed when the project is created, so there is no method to change them.
    """

    project_id: int | None
    name: str
    images_dir: str
    boxes_file: str | None
    queue_file: str | None
    queue_order: tuple[str, ...]
    queue_groups: dict[str, list[str]]
    archived: bool
    created_at: datetime

    @property
    def name_key(self) -> str:
        """The name in lower case: what is unique, since ``Caries`` and ``caries`` are one name."""
        return self.name.lower()

    @property
    def has_boxes(self) -> bool:
        """True if the project has reference boxes to review."""
        return self.boxes_file is not None

    @classmethod
    def new(cls, name: str, images_dir: str, boxes_file: str | None, queue_file: str | None,
            queue_order: Sequence[str], queue_groups: Mapping[str, Sequence[str]],
            now: datetime) -> "Project":
        """Make a project that is being created: every field is checked, nothing is saved yet.

        Raises ``InvalidProjectName`` for a bad name, ``InvalidPath`` for a path that is not a
        plain path inside the data root (``images_dir`` and, when given, ``boxes_file`` and
        ``queue_file``; a leading ``./`` is removed), ``InvalidQueueOrder`` for an order that
        repeats a group or has a blank one, and ``ValueError`` for ``queue_groups`` that are not
        ``{group: [image key, ...]}``. The project keeps its own copy of the order and the groups.
        It starts unarchived, with no ``project_id``, created at ``now``.
        """
        return cls(
            project_id=None,
            name=check_project_name(name),
            images_dir=check_data_path(images_dir),
            boxes_file=None if boxes_file is None else check_data_path(boxes_file),
            queue_file=None if queue_file is None else check_data_path(queue_file),
            queue_order=_check_queue_order(queue_order),
            queue_groups=_copy_queue_groups(queue_groups),
            archived=False,
            created_at=now,
        )

    def change_queue_order(self, order: Sequence[str]) -> None:
        """Replace the queue order. Raises ``InvalidQueueOrder`` for a repeated or blank name.

        The group names are not looked up in the queue file: a name the file lacks simply has no
        images. If the order is refused, the project keeps the one it has. The images' places in
        the queue are worked out again from the new order by the use case that calls this.
        """
        self.queue_order = _check_queue_order(order)

    def replace_queue_groups(self, groups: Mapping[str, Sequence[str]]) -> None:
        """Replace the queue file's lists, as when the file has been read again (a Refresh).

        ``groups`` is ``{group: [image key, ...]}``; ``ValueError`` if it has another shape, and
        then the project keeps the lists it has. The project keeps a copy. The queue order is not
        touched.
        """
        self.queue_groups = _copy_queue_groups(groups)

    def archive(self) -> None:
        """Hide the project from the expert. Its work stays; archiving twice is the same as once."""
        self.archived = True

    def unarchive(self) -> None:
        """Show an archived project to the expert again."""
        self.archived = False

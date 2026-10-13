"""Project set-up: the use cases that check, create, change, refresh and delete projects.

What a use case is
------------------

A use case is one thing a person can ask the program to do: "create this project", "archive that one".
It is a short piece of code that stands between a request and the rules. It opens a unit of work, takes
the project's lock, loads the objects it needs, calls their methods (the rules are theirs, not the use
case's), saves them, and commits::

    with self._uow() as work:
        project = work.lock_project(name)        # nobody else changes this project meanwhile
        project.archive()                        # the rule: a method of the domain
        work.projects.save(project)
        work.commit()                            # all of it is kept, or, without this line, none

A use case does not know where the data is kept or who is asking. It is given what it needs (the unit of
work, the read queries, the data folder, the clock: ``application/ports.py``), so the same code runs
against PostgreSQL in the program and against dictionaries in its tests (``tests/fakes.py``). It does not
know about HTTP either: it takes plain values and gives back plain dictionaries (``views.py``) or raises
an error (``errors.py``, ``domain/errors.py``), and the web interface decides what the answer looks like.

What ``ProjectSetup`` does
--------------------------

These are the admin's requests about projects::

    data_sources()    the folders and JSON files the new-project form offers
    check(request)    look at a request for a new project and report; writes nothing
    create(request)   check it again and, if it has no problem, make the project
    summaries()       the list of projects, with their counts
    update(name, ...) change the queue order, or archive or unarchive
    refresh(name)     look at the data folder again: new images, missing files, the queue file
    delete(name)      remove a project that has no work in it

A request is a ``ProjectRequest``: a name, the images folder, and optionally the boxes file, the queue
file and the queue order, all paths relative to the data root. For example, the tiny project::

    setup.check(ProjectRequest("tiny", "tiny/images", "tiny/boxes.json", "tiny/splits.json"))
    {"name": "tiny", "images": 3, "boxes": 3, "groups": [...], "queue_order": [...],
     "problems": [], "warnings": []}

Check and create
----------------

``check`` looks at everything a project is made from, and writes nothing: the name, the three paths, the
pictures in the folder, the two JSON files and what is in them. It answers with a *report* (see
``views.report_view``): counts, **problems**, which block the creation, and **warnings**, which do not. It
lists every problem it finds, not only the first, because the admin fixes them in one go, and v1 stopped
at the first. Every line says what is wrong and where.

``create`` does not trust an earlier ``check``. The answer to "is this request fine?" is true only for the
moment it was given: in the minutes between a Check and a Create another admin may have made a project with
the same name, or the folder may have changed. So ``create`` examines the request again, with the very same
code (one private method serves both), and stops with ``ProjectProblems(report)`` if there is any problem.
Only then does it write, and it writes the project, its images and its boxes in **one unit of work**: if
anything fails half-way, none of it is kept, and there is never a project without its images. The disk is
read first, before the unit of work opens, because a transaction should not stay open while the program
waits for a slow disk.

The one thing a check cannot promise is the name: two requests can both find it free and both try to take
it. The database settles that with a unique rule, and the loser gets ``ProjectExists`` from the
repository, which ``create`` turns into the same report of problems as any other.

Update, refresh and delete
--------------------------

These three change a project that exists, so each takes its **lock** before it reads anything it will
change (spec 4.6): two admins pressing Refresh together run one after the other. ``refresh`` reads the disk
before taking the lock, for the reason above, and it takes only what never changes after creation (the
folder and the queue file's paths) from a first, read-only look at the project. Under the lock it adds the
new images, flags the images whose file has gone (``file_missing``), replaces the queue file's lists, and
works out every image's place in the queue again. The work done on the images is not touched: a place in the
queue is not part of it.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from annotator.application.errors import ProjectProblems
from annotator.application.ports import (
    Clock,
    DataFolder,
    ImageFile,
    NewBox,
    NewImage,
    Queries,
    RegisteredImage,
    UnitOfWork,
)
from annotator.application.views import refresh_view, report_view
from annotator.domain.errors import DomainError, InvalidPath, ProjectExists, ProjectHasWork, UnknownProject
from annotator.domain.geometry import BBox
from annotator.domain.projects import Project, check_data_path, check_project_name
from annotator.domain.queue import QueuePosition, assign_positions

# A report lists at most this many lines of one kind of problem, and then counts the rest: a boxes file
# made for the whole dataset and used for a few pictures would otherwise bring thousands of lines.
MAX_LINES = 20

# The warning about ids of the queue file that have no image names at most this many of them.
MAX_IDS_SHOWN = 5

# The four sides of a box in the boxes file, in the order the file uses.
_SIDES = ("xmin", "ymin", "xmax", "ymax")


@dataclass(frozen=True)
class ProjectRequest:
    """What the admin asks for when making a project, or when checking whether one can be made.

    ``images_dir`` is required; ``boxes_file`` and ``queue_file`` are ``None`` for a project without
    boxes or without a queue file. All three are paths relative to the data root. ``queue_order`` names
    the groups of the queue file that count, first to work on first; ``None`` means "as the file lists its
    groups", and an empty list means "none counts".
    """

    name: str
    images_dir: str
    boxes_file: str | None = None
    queue_file: str | None = None
    queue_order: list[str] | None = None


@dataclass(frozen=True)
class _Examination:
    """What looking at a request found: the report, and what ``create`` needs to write the project.

    ``project``, ``images`` and ``boxes`` are filled in only when the report has no problem; otherwise
    ``project`` is ``None`` and the lists are empty.
    """

    report: dict
    project: Project | None
    images: list[NewImage]
    boxes: list[NewBox]


class ProjectSetup:
    """The use cases of project set-up. Make one with the unit of work, the queries, the data folder, the clock.

    ``uow`` is a function that makes a new unit of work each time it is called, so that every use case is
    one transaction of its own (``infrastructure.unit_of_work.unit_of_work_factory``).
    """

    def __init__(self, uow: Callable[[], UnitOfWork], queries: Queries, data: DataFolder, clock: Clock):
        self._uow = uow
        self._queries = queries
        self._data = data
        self._clock = clock

    # ----------------------------------------------------------------------- questions

    def data_sources(self) -> dict:
        """The folders that hold pictures and the JSON files of the data root: what the form offers.

        ``{"folders": [{"path", "images"}], "json_files": [path]}``, as ``DataFolder.listing`` gives it.
        """
        return self._data.listing()

    def summaries(self) -> list[dict]:
        """Every project, archived ones included, sorted by name, with its counts (``Queries.project_summaries``)."""
        return self._queries.project_summaries()

    def check(self, request: ProjectRequest) -> dict:
        """Look at a request for a new project and report on it; nothing is written.

        The report is ``{"name", "images", "boxes", "groups", "queue_order", "problems", "warnings"}``
        (``views.report_view``). **Problems** block the creation:

        * an invalid name, or a name that is taken (ignoring case: ``Caries`` and ``caries`` are one name;
          an archived project keeps its name);
        * a path that is not a plain path inside the data root (``InvalidPath``), told for each of the three;
        * an images folder that is not there or cannot be read, that has no pictures, or whose scan reports
          problems (two files with one key, a file that is not a picture, a picture with more than 8 bits):
          at most 20 lines, and then ``"… and N more"``;
        * a boxes file or queue file that cannot be read or has the wrong shape;
        * boxes with the same id, a box that is empty or outside its image, a box for an image that is not
          in the folder;
        * a queue order that names a group twice or has a blank name (the domain's rule).

        **Warnings** do not block it: a group of the queue order that the queue file does not have (it
        simply has no images), and ids in the queue file that have no image (the count, and the first 5).

        ``groups`` has an entry for each name of the queue order, with how many images the queue puts in
        that group: an image listed in two groups belongs to the first of them, so the counts add up.
        """
        return self._examine(request).report

    # ----------------------------------------------------------------------- creating

    def create(self, request: ProjectRequest) -> dict:
        """Make the project, if the request has no problem, and return its summary.

        The request is examined again (see "Check and create" in the module docstring). Raises
        ``ProjectProblems(report)`` if there is any problem, and then nothing was written. The project, its
        images (each with its place in the queue, from ``assign_positions``) and its boxes (each with its
        position in the boxes file, counted over the whole file) are written in one unit of work.
        """
        examined = self._examine(request)
        if examined.project is None or examined.report["problems"]:
            raise ProjectProblems(examined.report)
        project = examined.project
        try:
            with self._uow() as work:
                work.projects.add(project)
                work.images.add_images(project.project_id, examined.images)
                work.images.add_boxes(project.project_id, examined.boxes)
                work.commit()
        except ProjectExists as error:      # someone made the name between the examination and the insert
            raise ProjectProblems(dict(examined.report, problems=[str(error)])) from error
        return self._summary(project.name)

    # ----------------------------------------------------------------------- changing

    def update(self, name: str, *, queue_order: list[str] | None = None, archived: bool | None = None) -> dict:
        """Change a project's queue order and/or archive or unarchive it; return its summary.

        A new ``queue_order`` replaces the old one and every image gets its place in the queue again,
        worked out from the queue file's lists *as they were stored* (the file is not read again; that is
        what ``refresh`` is for). Nothing but the places is touched: not the work done on the images.
        ``archived=True`` hides the project from the expert and ``False`` shows it again; archiving an
        archived project changes nothing. Raises ``UnknownProject``, and ``InvalidQueueOrder`` for an
        order that names a group twice or has a blank name; then nothing at all is changed.
        """
        with self._uow() as work:
            project = work.lock_project(name)
            if queue_order is not None:
                project.change_queue_order(queue_order)
                _, moved = _requeued(project, work.images.registered(project.project_id))
                work.projects.save_queue_positions(project.project_id, moved)
            if archived is True:
                project.archive()
            elif archived is False:
                project.unarchive()
            work.projects.save(project)
            work.commit()
        return self._summary(name)

    def refresh(self, name: str) -> dict:
        """Look at the images folder and the queue file again, and bring the project up to date.

        Returns ``{"added", "missing", "requeued", "problems"}`` (``views.refresh_view``), always with all
        four keys:

        * ``added``: pictures that are in the folder and were not registered;
        * ``missing``: registered images whose file is not in the folder now. They stay registered, with
          their work, in case the file comes back; a file that comes back clears the flag;
        * ``requeued``: registered images whose group or rank in the queue changed, because the queue file
          was made again, or because new images share the end of the queue with the unqueued ones;
        * ``problems``: a line for each file that was skipped because it could not be used (not a picture,
          16 bits, two files with one key, a new file whose key belongs to a registered file): at most 20
          lines, then ``"… and N more"``. It is an empty list when no file was skipped.

        Boxes are never read again. Raises ``InvalidPath`` if the images folder cannot be read (the project
        is not told that every file has gone: nothing is changed), and ``ProjectProblems`` if the queue
        file cannot be read or has the wrong shape (v1's rule: a bad file fails at once). Raises
        ``UnknownProject`` for an unknown name.
        """
        with self._uow() as work:           # a first look, without the lock: the paths never change
            looked_at = work.projects.get(name)
        scan = self._data.scan_images(looked_at.images_dir)
        groups = self._queue_groups_of(looked_at)

        with self._uow() as work:
            project = work.lock_project(name)
            registered = work.images.registered(project.project_id)
            project.replace_queue_groups(groups)
            fresh = [image for image in scan.images if image.key not in registered]
            positions, moved = _requeued(project, registered, [image.key for image in fresh])
            work.images.add_images(project.project_id, [
                NewImage(image.key, image.file_name, image.width, image.height, positions[image.key])
                for image in fresh])
            # A registered image is where it was registered: the same key AND the same file. If its key is
            # in the folder with another file name, its own file has gone and the newcomer cannot take its
            # place (the image's file name is kept as registered), so it is told.
            on_disk = {(image.key, image.file_name) for image in scan.images}
            missing = [key for key, image in registered.items() if (key, image.file_name) not in on_disk]
            shadowed = [f"{project.images_dir}/{image.file_name}: its id {image.key!r} belongs to the "
                        f"registered file {registered[image.key].file_name}, so it is not added"
                        for image in scan.images
                        if image.key in registered and registered[image.key].file_name != image.file_name]
            work.images.set_file_missing(project.project_id, missing)
            work.projects.save_queue_positions(project.project_id, moved)
            work.projects.save(project)
            work.commit()
        return refresh_view(added=len(fresh), missing=len(missing), requeued=len(moved),
                            problems=_capped([*scan.problems, *shadowed]))

    def delete(self, name: str) -> dict:
        """Remove a project that has no work in it, and return its summary as it was.

        Under the project's lock, so that nobody saves an annotation between the check and the deletion.
        Raises ``ProjectHasWork`` if the project has any annotation (a deleted one counts: it stays in
        the history) or any verdict on a box, and ``UnknownProject``. Deleting the project deletes
        what it owns: its images, boxes, labels.
        """
        with self._uow() as work:
            project = work.lock_project(name)
            if work.images.project_has_work(project.project_id):
                raise ProjectHasWork()
            summary = self._summary(name)       # before it is gone; the lock keeps it as it is
            work.projects.delete(project)
            work.commit()
        return summary

    # ----------------------------------------------------------------------- the work behind check and create

    def _examine(self, request: ProjectRequest) -> _Examination:
        """Everything ``check`` and ``create`` need: look at the request and the files, and report.

        The steps follow the form: the name, the images folder, the boxes file, the queue file, and last
        the queue order. Each step adds its problems to one list, and a step that cannot be done because an
        earlier one failed is left out (the boxes cannot be compared with the pictures if the folder cannot
        be read), so that one mistake does not bring a flood of lines about its consequences. The files are
        read while no unit of work is open.
        """
        problems: list[str] = []
        warnings: list[str] = []

        # --- the name: the domain's rule, and not taken (a name differing only in case is taken)
        name_is_valid = True
        try:
            check_project_name(request.name)
        except DomainError as error:
            name_is_valid = False
            problems.append(str(error))
        else:
            if self._name_is_taken(request.name):
                problems.append(str(ProjectExists(request.name)))

        # --- the three paths, as text; then the disk looks at them
        paths_before = len(problems)
        images_dir = _clean_path(request.images_dir, "images folder", problems)
        boxes_file = None if request.boxes_file is None else _clean_path(request.boxes_file, "boxes file", problems)
        queue_file = None if request.queue_file is None else _clean_path(request.queue_file, "queue file", problems)
        paths_are_valid = len(problems) == paths_before

        images: list[ImageFile] = []
        if images_dir is not None:
            try:
                scan = self._data.scan_images(images_dir)
            except InvalidPath as error:
                problems.append(f"images folder: {error}")
            else:
                images = scan.images
                problems += _capped(scan.problems)
                if not images:
                    problems.append(f"images folder: {images_dir!r} has no images (.png, .jpg or .jpeg)")

        boxes: list[NewBox] = []
        if boxes_file is not None:
            try:
                content = self._data.read_json(boxes_file)
            except (InvalidPath, ValueError) as error:
                problems.append(f"boxes file: {error}")
            else:
                boxes, lines = _boxes_in(boxes_file, content)
                problems += lines
                if images:          # without the pictures, every box would be "for an image that is not there"
                    problems += _boxes_against(boxes_file, boxes, {image.key: image for image in images})

        groups: dict[str, list[str]] | None = None      # the queue file's lists; None if there is no usable file
        if queue_file is not None:
            try:
                content = self._data.read_json(queue_file)
            except (InvalidPath, ValueError) as error:
                problems.append(f"queue file: {error}")
            else:
                groups, lines = _queue_groups_in(queue_file, content)
                problems += lines

        # --- the queue order: as given, or as the file lists its groups. The domain has the last word.
        order = list(request.queue_order) if request.queue_order is not None else list(groups or {})
        project = None
        if name_is_valid and paths_are_valid:
            try:
                project = Project.new(request.name, images_dir, boxes_file, queue_file, order, groups or {},
                                      self._clock.now())
            except DomainError as error:        # InvalidQueueOrder: a group twice, a blank name
                problems.append(str(error))

        order_is_text = all(isinstance(group, str) for group in order)
        positions = {}
        if order_is_text:
            positions = assign_positions((image.key for image in images), groups or {}, order)
            if queue_file is None:
                if order:
                    warnings.append("the queue order is not used: the project has no queue file")
            elif groups is not None:
                warnings += _queue_warnings(order, groups, {image.key for image in images} if images else None)
        counts = Counter(position.group for position in positions.values())

        report = report_view(
            name=request.name, images=len(images), boxes=len(boxes),
            groups=[{"name": group, "images": counts.get(group, 0)} for group in order] if order_is_text else [],
            queue_order=order if order_is_text else [], problems=problems, warnings=warnings)
        if problems or project is None:
            return _Examination(report, None, [], [])
        new_images = [NewImage(image.key, image.file_name, image.width, image.height, positions[image.key])
                      for image in images]
        return _Examination(report, project, new_images, boxes)

    def _name_is_taken(self, name: str) -> bool:
        """True if a project (archived ones too) has this name or one that differs from it only in case."""
        with self._uow() as work:
            return any(project.name_key == name.lower() for project in work.projects.list(include_archived=True))

    def _queue_groups_of(self, project: Project) -> dict[str, list[str]]:
        """The project's queue file, read again, as ``{group: [image key, ...]}``; empty if it has none.

        Raises ``ProjectProblems`` if the file cannot be read or has the wrong shape.
        """
        if project.queue_file is None:
            return {}
        try:
            content = self._data.read_json(project.queue_file)
        except (InvalidPath, ValueError) as error:
            problems = [f"queue file: {error}"]
        else:
            groups, problems = _queue_groups_in(project.queue_file, content)
            if not problems:
                return groups
        raise ProjectProblems({"name": project.name, "problems": problems, "warnings": []})

    def _summary(self, name: str) -> dict:
        """The summary of the project with this name, as the project list shows it."""
        for summary in self._queries.project_summaries():
            if summary["name"] == name:
                return summary
        raise UnknownProject(name)


# --------------------------------------------------------------------------- reading the files


def _capped(lines: list[str]) -> list[str]:
    """At most ``MAX_LINES`` of the lines, and then ``"… and N more"`` for the rest."""
    if len(lines) <= MAX_LINES:
        return list(lines)
    return lines[:MAX_LINES] + [f"… and {len(lines) - MAX_LINES} more"]


def _clean_path(path: str, what: str, problems: list[str]) -> str | None:
    """The path cleaned by the domain's rule (a leading ``./`` removed), or ``None`` after telling why not.

    ``what`` says which of the three paths it is, for the line in ``problems``.
    """
    try:
        return check_data_path(path)
    except InvalidPath as error:
        problems.append(f"{what}: {error}")
        return None


def _queue_groups_in(path: str, content: object) -> tuple[dict[str, list[str]] | None, list[str]]:
    """The queue file's lists and what is wrong with its shape: ``({group: [key, ...]}, [])`` or ``(None, lines)``.

    The shape is ``{"test": ["img_a", ...], ...}``. Every group is checked, also those that the queue order
    leaves out: the project keeps the whole file, so that the order can change later without reading it again.
    """
    if not isinstance(content, dict):
        return None, [f'{path} must be a JSON object like {{"test": ["img_a", ...]}}']
    wrong = [group for group, keys in content.items()
             if not (isinstance(keys, list) and all(isinstance(key, str) for key in keys))]
    if wrong:
        return None, _capped([f"{path}: the group {group!r} must be a list of image ids, written as text"
                              for group in wrong])
    return content, []


def _boxes_in(path: str, content: object) -> tuple[list[NewBox], list[str]]:
    """The boxes of a boxes file in the file's order, and what is wrong with the file.

    The shape is ``{"img_a": [{"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100}], ...}``:
    the boxes of each image, in the pixels of the original, ``xmax`` and ``ymax`` not included. A box that
    has a problem is told and left out. ``position`` counts the boxes over the whole file.
    """
    if not isinstance(content, dict):
        return [], [f'{path} must be a JSON object like {{"img_a": [boxes]}}']
    boxes: list[NewBox] = []
    problems: list[str] = []
    seen: set[str] = set()
    position = 0
    for image_key, listed in content.items():
        if not isinstance(listed, list):
            problems.append(f"{path}: the boxes of {image_key!r} must be a list")
            continue
        for item in listed:
            box = _box_in(path, image_key, item, seen, position)
            position += 1
            if isinstance(box, str):
                problems.append(box)
            else:
                boxes.append(box)
    return boxes, _capped(problems)


def _box_in(path: str, image_key: str, item: object, seen: set[str], position: int) -> NewBox | str:
    """The box that one entry of the boxes file describes, or the line that says what is wrong with it."""
    if not isinstance(item, dict):
        return f"{path}: a box of {image_key!r} must be an object, not {item!r}"
    box_id = item.get("box_id")
    if not isinstance(box_id, str):
        return f"{path}: a box of {image_key!r} needs a box_id, written as text"
    if box_id in seen:
        return f"{path}: the box id {box_id!r} is used twice, and box ids must be unique"
    seen.add(box_id)
    corners = [item.get(side) for side in _SIDES]
    for side, value in zip(_SIDES, corners):
        # bool is a kind of int in Python, and "true" is not a position.
        if not isinstance(value, int) or isinstance(value, bool):
            return f"{path}: {side} of the box {box_id!r} must be a whole number, not {value!r}"
    try:
        return NewBox(box_id, image_key, BBox(*corners), position)
    except ValueError:                  # BBox refuses a box with no pixel
        return f"{path}: the box {box_id!r} is empty: xmax must be larger than xmin and ymax larger than ymin"


def _boxes_against(path: str, boxes: list[NewBox], images: dict[str, ImageFile]) -> list[str]:
    """What is wrong with the boxes once the pictures are known: boxes of absent images, boxes outside theirs."""
    absent: dict[str, int] = {}
    outside: list[str] = []
    for box in boxes:
        image = images.get(box.image_key)
        corners = box.bbox
        if image is None:
            absent[box.image_key] = absent.get(box.image_key, 0) + 1
        elif corners.x0 < 0 or corners.y0 < 0 or corners.x1 > image.width or corners.y1 > image.height:
            outside.append(f"{path}: the box {box.box_id!r} is outside the image {box.image_key!r}, which is "
                           f"{image.width} x {image.height} pixels (the box is x {corners.x0} to {corners.x1}, "
                           f"y {corners.y0} to {corners.y1})")
    return (_capped([f"{path}: {count} box(es) for the image {key!r}, which is not in the images folder"
                     for key, count in absent.items()]) + _capped(outside))


def _queue_warnings(order: list[str], groups: dict[str, list[str]], known: set[str] | None) -> list[str]:
    """Warnings about the queue file: groups of the order it lacks, and ids that have no image.

    ``known`` are the keys of the pictures in the folder, or ``None`` when the folder gave none (then the
    ids cannot be compared, and the folder's own problem has been told). Only the groups of the order are
    looked at for ids: the others are never used.
    """
    warnings = [f"the queue order names the group {group!r}, which the queue file does not have"
                for group in order if group not in groups]
    if known is not None:
        without_image = list(dict.fromkeys(      # in the order of the file, each id once
            key for group in order for key in groups.get(group, []) if key not in known))
        if without_image:
            shown = ", ".join(without_image[:MAX_IDS_SHOWN])
            detail = shown if len(without_image) <= MAX_IDS_SHOWN else f"the first {MAX_IDS_SHOWN}: {shown}"
            warnings.append(f"{len(without_image)} id(s) in the queue file have no image in the folder ({detail})")
    return warnings


def _requeued(project: Project, registered: dict[str, RegisteredImage], new_keys: Sequence[str] = ()
              ) -> tuple[dict[str, QueuePosition], dict[str, QueuePosition]]:
    """Where every image stands in the project's queue, and which registered images moved.

    Returns ``(positions, moved)``: the place of each registered image and each of ``new_keys`` (the queue is
    worked out over all of them together, so that no two share a rank), and the places of the registered
    images whose group or rank is not what it was. Only those are written, and their number is
    ``requeued``.
    """
    positions = assign_positions([*registered, *new_keys], project.queue_groups, project.queue_order)
    moved = {key: positions[key] for key, image in registered.items() if positions[key] != image.position}
    return positions, moved

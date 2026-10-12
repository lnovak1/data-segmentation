"""Projects: what an annotation project is, and how it is stored on disk.

Everything the annotator does happens inside a *project*. A project has its own images, its
own label list, its own annotations, progress and exports; nothing is shared between projects,
so the first project (CariesXrays) and a completely different one later never mix.

On disk a project is a folder inside the projects root (``annotator/projects/`` by default)::

    annotator/projects/CariesXrays/
        project.yaml     the one small file that defines the project (this module reads it)
        state/           created later by the app: annotations.sqlite, instance_masks/, cache/
        backups/         created later by the backup command: one zip per backup
        export/          the default home of exports (``export_dir`` can point elsewhere)

``project.yaml`` says where the project's data lives::

    name: CariesXrays
    images_dir: ../../../data/cariesxrays/images         # required
    boxes_file: ../../../data/cariesxrays/boxes.json     # optional: reference boxes to review
    queue_file: ../../../data/cariesxrays/splits.json    # optional: priority order
    queue_order: [test_expert_priority, test, val, train]
    export_dir: ../../../data/cariesxrays/expert         # where exports are written

Why paths relative to the project folder? The images are big and live somewhere else
(``data/``), and the project folder lives in ``annotator/projects/``. With relative paths the
two can be copied to another disk or another computer *together* and nothing has to be edited.
Inside the program, though, paths are always absolute: they are made absolute when a project
is loaded, so no other module has to remember what a path was relative to. Symbolic links and
``..`` are resolved at the same time, so two paths that point to the same place compare equal.

The module offers these functions: ``create_project`` (used by the ``new-project`` command),
``load_project``, and two ways of listing the projects of a folder. ``list_projects`` is strict
and stops at the first project that cannot be loaded, which suits a command that should say so.
``iter_projects`` is tolerant and returns the broken projects as data (``BrokenProject``) next
to the healthy ones, which suits the server: one project with a typo in its ``project.yaml``
must not hide the others from the person who is about to work. ``create_project`` checks
everything *before* it writes anything, so a refused project leaves no half-made folder behind,
and what it returns is exactly what ``load_project`` will return later. ``project_folders``
finds the project folders of a projects folder without loading them.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_FILE = "project.yaml"

# The folder of a project where the app keeps what it writes: the database, the masks, the caches.
STATE_FOLDER = "state"

# A project name becomes a folder name and, later, part of a web address, so it is kept simple:
# 1 to 64 letters (no accents), digits, "_" or "-". fullmatch (rather than ^...$) matters:
# "$" would also accept a name followed by a line break.
_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
_NAME_RULE = "use 1 to 64 letters (A-Z, a-z), digits, '_' or '-'"

# Every setting a project.yaml may contain. Anything else is probably a typo ("box_file"),
# and ignoring it silently would quietly switch a feature off.
_SETTINGS = ("name", "images_dir", "boxes_file", "queue_file", "queue_order", "export_dir")

_YAML_HEADER = (
    "# Annotator project. Written by `python -m annotator new-project`; safe to edit by hand.\n"
    "# Paths are relative to the folder that contains this file.\n"
)


class ProjectError(Exception):
    """A project cannot be created, found or loaded. The message says what is wrong and where."""


@dataclass
class ProjectConfig:
    """Everything the rest of the program needs to know about one project.

    All paths are absolute. ``boxes_file`` and ``queue_file`` are ``None`` when the project
    has none: without boxes the box features are hidden, and without a queue file the images
    are queued in filename order. ``queue_order`` lists the groups of the queue file, first to
    be worked on first.
    """

    name: str
    dir: Path
    images_dir: Path
    boxes_file: Path | None
    queue_file: Path | None
    queue_order: list[str]
    export_dir: Path

    @property
    def state_dir(self) -> Path:
        """Where the app keeps what it writes for this project: database, masks and caches."""
        return self.dir / STATE_FOLDER


@dataclass(frozen=True)
class BrokenProject:
    """A folder with a ``project.yaml`` that could not be loaded, as ``iter_projects`` reports it.

    ``name`` is the name of the folder and ``error`` is the message of the ``ProjectError`` (it
    says which file and what is wrong), so a screen can show both.
    """

    name: str
    error: str


def load_project(project_dir: Path) -> ProjectConfig:
    """Read ``<project_dir>/project.yaml`` and return the project's configuration.

    Paths in the file are relative to the project folder. Raises ``ProjectError`` (naming the
    file) if the folder has no ``project.yaml``, if the YAML is invalid, if a setting has the
    wrong form, or if ``images_dir`` (or a declared ``boxes_file`` / ``queue_file``) does not
    exist. A declared file that has gone missing is an error rather than "no boxes", because
    quietly dropping the boxes would make the expert think the box review is finished.

    A file or folder that is there but that the operating system will not let the program look
    at or read ("permission denied") is a ``ProjectError`` as well, with what the system said,
    and not the ``OSError`` itself: for whoever goes through all the projects, as the server does,
    that is one project that cannot be used, and it has to be told apart from a bug.
    """
    project_dir = Path(project_dir).resolve()
    yaml_path = project_dir / PROJECT_FILE
    try:
        has_yaml = yaml_path.is_file()
    except OSError as error:        # the project's folder itself cannot be looked into
        raise ProjectError(f"{yaml_path} cannot be read: {error}") from error
    if not has_yaml:
        raise ProjectError(f"{project_dir} is not a project: it has no {PROJECT_FILE}")

    try:
        # Passing the open file (not its text) lets YAML name the file in its error messages.
        with yaml_path.open("rb") as stream:
            settings = yaml.safe_load(stream)
    except OSError as error:
        raise ProjectError(f"{yaml_path} cannot be read: {error}") from error
    except yaml.YAMLError as error:
        raise ProjectError(f"{yaml_path} is not valid YAML: {error}") from error
    if not isinstance(settings, dict):
        raise ProjectError(f'{yaml_path} must contain settings written as "key: value" lines')

    try:
        return _build_config(project_dir, settings)
    except ProjectError as error:
        raise ProjectError(f"{yaml_path}: {error}") from error
    except OSError as error:        # images_dir, boxes_file or queue_file is out of reach
        raise ProjectError(f"{yaml_path}: cannot look at a file or folder it names: "
                           f"{error}") from error


def create_project(
    root: Path,
    name: str,
    images: Path,
    boxes: Path | None = None,
    queue: Path | None = None,
    queue_order: list[str] | None = None,
    export_dir: Path | None = None,
) -> ProjectConfig:
    """Create the project folder ``<root>/<name>/`` with its ``project.yaml``.

    ``images`` is the folder of images; ``boxes`` and ``queue`` are the optional boxes and
    queue files; ``queue_order`` lists the groups of the queue file, first to work on first;
    ``export_dir`` is where exports go (default: ``<project>/export``). Paths may be given
    relative to the current folder; they are written to the YAML relative to the project
    folder. ``export_dir`` does not need to exist yet, the other inputs do.

    Raises ``ProjectError`` if the name is not allowed, if anything exists at
    ``<root>/<name>`` already (even a folder without a ``project.yaml``: it may hold old
    state that a new project must not silently adopt), if an input does not exist, or if
    ``export_dir`` is a folder that an export must not replace (the folder or the data of a
    project, a folder with files of its own...: ``annotator.export.check_export_dir``, which the
    export runs again each time). Nothing is created in that case. Returns the configuration,
    equal to what ``load_project`` returns.
    """
    # Imported here, not at the top: annotator.export imports this module, so importing it at the
    # top of both would make each wait for the other.
    from annotator.export import check_export_dir

    _check_name(name)
    project_dir = Path(root).resolve() / name
    if project_dir.exists():
        raise ProjectError(f"project {name!r} already exists: {project_dir}")

    settings: dict = {"name": name, "images_dir": _relative(images, project_dir)}
    if boxes is not None:
        settings["boxes_file"] = _relative(boxes, project_dir)
    if queue is not None:
        settings["queue_file"] = _relative(queue, project_dir)
    if queue_order:
        settings["queue_order"] = list(queue_order)
    settings["export_dir"] = "export" if export_dir is None else _relative(export_dir, project_dir)

    # Validate the settings exactly as load_project will, before touching the disk; and the export
    # folder as the export will, so that a mistyped --export fails now and not at the first export.
    config = _build_config(project_dir, settings)
    check_export_dir(config)

    project_dir.mkdir(parents=True)
    (project_dir / PROJECT_FILE).write_text(_YAML_HEADER + _dump_settings(settings),
                                            encoding="utf-8")
    return config


def list_projects(root: Path) -> list[ProjectConfig]:
    """Return every project found in ``root``, sorted by name.

    Entries without a ``project.yaml`` are skipped: plain files (the server's ``.secret`` lives
    in this folder) and folders that are not projects. A missing ``root`` simply has no
    projects. A project that *is* there but cannot be loaded raises ``ProjectError`` instead
    of being left out: a project that vanishes from the list without a word is worse than an
    error that says which one is broken. (``iter_projects`` is the listing that does not stop.)
    """
    projects = [load_project(folder) for folder in project_folders(root)]
    return sorted(projects, key=lambda project: project.name)


def iter_projects(root: Path) -> list[ProjectConfig | BrokenProject]:
    """Return every project found in ``root``, sorted by name, whether it can be loaded or not.

    It finds the same folders as ``list_projects`` (a folder with a ``project.yaml``, in a ``root``
    that may not exist) but never stops at a bad one: a project that raises ``ProjectError`` is
    returned as ``BrokenProject(name, error)`` in its place in the list, and the others are
    loaded as usual. Only ``ProjectError`` is caught: it is how this module says "this project is
    wrong" (``load_project`` also says it for a file that the system refuses to open), while any
    other exception means a bug and still shows. The name of a broken project is its folder's,
    which may not even be an allowed project name (that is one of the reasons it can be broken).
    """
    found: list[ProjectConfig | BrokenProject] = []
    for folder in project_folders(root):
        try:
            found.append(load_project(folder))
        except ProjectError as error:
            found.append(BrokenProject(name=folder.name, error=str(error)))
    return sorted(found, key=lambda project: project.name)


def project_folders(root: Path) -> list[Path]:
    """The folders of ``root`` that have a ``project.yaml`` (none if ``root`` does not exist).

    Plain files (the server's ``.secret``) and folders without a ``project.yaml`` are not
    projects and are left out. The folders are not loaded, so a broken project is listed too:
    its folder may still hold work (``annotator.export`` keeps its exports away from them all).
    """
    root = Path(root)
    if not root.is_dir():
        return []
    return [folder for folder in root.iterdir() if _has_project_file(folder)]


def _has_project_file(folder: Path) -> bool:
    """True if the folder has a ``project.yaml``, and also if that cannot be told.

    A folder that the program is not allowed to look into may very well be a project. It is
    counted as one, so that ``load_project`` says what is wrong with it; the other choices are
    to leave it out of the list without a word, or to stop with an ``OSError``.
    """
    try:
        return (folder / PROJECT_FILE).is_file()
    except OSError:
        return True


def _check_name(name: str) -> None:
    """Raise ``ProjectError`` unless ``name`` is a valid project name."""
    if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
        raise ProjectError(f"invalid project name {name!r}: {_NAME_RULE}")


def _relative(target: Path, project_dir: Path) -> str:
    """Write ``target`` as a path relative to ``project_dir``, for the YAML.

    ``target`` may itself be relative; that means relative to the current folder, which is how
    paths typed on the command line behave.
    """
    return os.path.relpath(Path(target).resolve(), project_dir)


class _SettingsDumper(yaml.SafeDumper):
    """A YAML writer whose lists come out on one line, like ``[a, b, c]``."""


def _represent_list_on_one_line(dumper: yaml.SafeDumper, items: list) -> yaml.SequenceNode:
    """Tell the writer to use the short ``[a, b, c]`` form for a list."""
    return dumper.represent_sequence("tag:yaml.org,2002:seq", items, flow_style=True)


_SettingsDumper.add_representer(list, _represent_list_on_one_line)


def _dump_settings(settings: dict) -> str:
    """Write the settings as YAML laid out like the example at the top of this file.

    One setting per line, in the order given, with the list as ``[a, b, c]``. PyYAML's
    default would write ``{name: x, images_dir: y}`` on a single line whenever every value is
    plain text, and would fold a long path over two lines; this file is meant to be opened and
    edited by hand, so both are avoided (``default_flow_style=False``, a very wide ``width``).
    PyYAML still takes care of quoting where it is needed, for example for a name like
    ``null`` or ``123`` that would otherwise be read back as something other than text.
    """
    return yaml.dump(settings, Dumper=_SettingsDumper, sort_keys=False,
                     default_flow_style=False, allow_unicode=True, width=10_000)


def _path_setting(settings: dict, key: str, project_dir: Path) -> Path | None:
    """Read one path setting: ``None`` if it is absent, else an absolute path.

    A relative path starts from the project folder (an absolute one is used as it is).
    """
    value = settings.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ProjectError(f"{key} must be a path written as text, not {value!r}")
    return (project_dir / value).resolve()


def _build_config(project_dir: Path, settings: dict) -> ProjectConfig:
    """Check the settings of a ``project.yaml`` and turn them into a ``ProjectConfig``.

    ``project_dir`` must be absolute. Both ``load_project`` (settings read from the file) and
    ``create_project`` (settings about to be written) come through here, which is what
    guarantees that a project that can be created can also be loaded again.
    """
    folder_name = project_dir.name
    _check_name(folder_name)

    unknown = sorted(str(key) for key in settings if key not in _SETTINGS)
    if unknown:
        raise ProjectError(f"unknown setting(s): {', '.join(unknown)} "
                           f"(the settings are: {', '.join(_SETTINGS)})")

    # The folder name is what identifies the project (it is unique on disk and is the name used
    # in web addresses). A copied folder keeping the old name inside would otherwise give two
    # projects with the same name.
    name = settings.get("name", folder_name)
    if name != folder_name:
        raise ProjectError(f"name {name!r} must match the folder name {folder_name!r}")

    images_dir = _path_setting(settings, "images_dir", project_dir)
    if images_dir is None:
        raise ProjectError("images_dir is required: it says where the images are")
    if not images_dir.is_dir():
        raise ProjectError(f"images_dir does not exist (or is not a folder): {images_dir}")

    boxes_file = _path_setting(settings, "boxes_file", project_dir)
    queue_file = _path_setting(settings, "queue_file", project_dir)
    for key, path in (("boxes_file", boxes_file), ("queue_file", queue_file)):
        if path is not None and not path.is_file():
            raise ProjectError(f"{key} does not exist (or is not a file): {path}")

    queue_order = settings.get("queue_order")
    if queue_order is None:
        queue_order = []
    if not isinstance(queue_order, list) or not all(isinstance(g, str) for g in queue_order):
        raise ProjectError("queue_order must be a list of group names, for example [test, train]")

    export_dir = _path_setting(settings, "export_dir", project_dir)
    if export_dir is None:
        export_dir = (project_dir / "export").resolve()

    return ProjectConfig(
        name=folder_name,
        dir=project_dir,
        images_dir=images_dir,
        boxes_file=boxes_file,
        queue_file=queue_file,
        queue_order=list(queue_order),
        export_dir=export_dir,
    )

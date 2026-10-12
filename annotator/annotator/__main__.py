"""Command line of the annotator: ``python -m annotator <command> ...``.

Python runs this file when the package is started with ``-m``. Each command is a small
function that takes the parsed arguments and returns the exit status (0 = success), and is
registered in ``build_parser``. To add a command: give it a sub-parser (its name, arguments
and help text) and point ``set_defaults(handler=...)`` at its function. ``main`` does the
rest: it parses the arguments, runs the handler, and turns a ``ProjectError`` into a one-line
message instead of a traceback.

The commands are::

    python -m annotator new-project NAME --images DIR [--boxes FILE] [--queue FILE]
                                    [--queue-order a,b,c] [--export DIR] [--root DIR]
    python -m annotator export NAME [--root DIR]
    python -m annotator backup NAME [--root DIR]
    python -m annotator serve [--root DIR] [--host ADDRESS] [--port PORT] [--passcode CODE]

Every path is read relative to the folder the command is run from (normally the repository
root), so ``--images data/cariesxrays/images`` does what it looks like. The project folder is
created inside ``--root``, which defaults to ``annotator/projects``; the other commands look for
``NAME`` there. For example::

    python -m annotator new-project CariesXrays --images data/cariesxrays/images \\
        --boxes data/cariesxrays/boxes.json --queue data/cariesxrays/splits.json \\
        --queue-order test_expert_priority,test,val,train --export data/cariesxrays/expert

``export`` writes the project's annotations in the shared format into its ``export_dir`` (the
format is described in ``annotator.export``), and ``backup`` writes a zip of the database and the
masks into ``<project>/backups/`` (``annotator.backup``). Both are safe to run while the server is
running.

``serve`` starts the server that the iPad connects to (``annotator.server``). It reads the projects
of ``--root``, makes an automatic backup of each one that works (``annotator.backup.auto_backup``:
``backups/auto-<time>.zip``, the newest ten kept; a backup that fails is one warning line and
does not stop the server), prints the passcode to type on the iPad (a random six-digit one unless
``--passcode`` gives one), the addresses to open, a QR code of the first of them and, under each
project, when its last backup was (``annotator.banner``), and then runs until Ctrl+C. The projects
are read when it starts: after making a project, or adding images to one, start it again.
"""

import argparse
import logging
import secrets
import sys
from contextlib import closing
from pathlib import Path

from annotator.backup import auto_backup, backup_project, last_backup
from annotator.db import open_db
from annotator.export import export_project
from annotator.project import ProjectConfig, ProjectError, create_project, load_project

logger = logging.getLogger(__name__)

DEFAULT_ROOT = "annotator/projects"
DEFAULT_HOST = "0.0.0.0"        # all the addresses of this computer: the iPad is another device
DEFAULT_PORT = 8765


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one sub-parser per command."""
    parser = argparse.ArgumentParser(
        prog="python -m annotator",
        description="Annotator for drawing labelled masks on images with an iPad and Apple Pencil.",
    )
    # No metavar: argparse then lists the commands in the usage line, so running the program
    # without one shows what is available.
    commands = parser.add_subparsers(dest="command", required=True)

    new_project = commands.add_parser(
        "new-project",
        help="create a project (a folder with a project.yaml)",
        description="Create a project folder inside the projects root and write its project.yaml. "
                    "Only --images is required.",
    )
    new_project.add_argument("name", metavar="NAME",
                             help="project name: 1 to 64 letters (A-Z, a-z), digits, '_' or '-'")
    new_project.add_argument("--images", required=True, type=Path, metavar="DIR",
                             help="folder with the images to annotate")
    new_project.add_argument("--boxes", type=Path, metavar="FILE",
                             help="boxes.json with reference boxes to review; "
                                  "without it the box features are hidden")
    new_project.add_argument("--queue", type=Path, metavar="FILE",
                             help="splits.json giving the priority order; "
                                  "without it images are queued in filename order")
    new_project.add_argument("--queue-order", type=_comma_list, metavar="a,b,c",
                             help="groups of the --queue file, first to work on first "
                                  "(--queue has no effect without it)")
    new_project.add_argument("--export", type=Path, metavar="DIR",
                             help="where exports are written (default: <project>/export)")
    _add_root_option(new_project)
    new_project.set_defaults(handler=_new_project)

    export = commands.add_parser(
        "export",
        help="write the annotations in the shared format, for the training code",
        description="Write labels.json, manifest.csv and the semantic and instance masks of the "
                    "project into its export_dir, replacing the previous export as a whole. "
                    "The format is described in annotator/export.py. Safe to run while the "
                    "server is running.",
    )
    export.add_argument("name", metavar="NAME", help="name of the project (a folder in --root)")
    _add_root_option(export)
    export.set_defaults(handler=_export)

    backup = commands.add_parser(
        "backup",
        help="zip the database and the masks into <project>/backups/",
        description="Write <project>/backups/<YYYYmmdd-HHMMSS>.zip with the database, the mask "
                    "files and project.yaml. Safe to run while the server is running; copy the "
                    "zips to another disk.",
    )
    backup.add_argument("name", metavar="NAME", help="name of the project (a folder in --root)")
    _add_root_option(backup)
    backup.set_defaults(handler=_backup)

    serve = commands.add_parser(
        "serve",
        help="start the server that the iPad connects to",
        description="Start the server. It backs up every project first (backups/auto-*.zip, "
                    "the newest 10 kept), prints the passcode to type on the iPad, the addresses "
                    "to open there and a QR code of the first one, then runs until Ctrl+C. "
                    "The projects are read when it starts.",
    )
    serve.add_argument("--host", default=DEFAULT_HOST, metavar="ADDRESS",
                       help=f"address to listen on (default: {DEFAULT_HOST}, every address of this "
                            "computer, so that the iPad can reach it; 127.0.0.1 is this computer "
                            "only)")
    serve.add_argument("--port", type=_port, default=DEFAULT_PORT, metavar="PORT",
                       help=f"port to listen on (default: {DEFAULT_PORT})")
    serve.add_argument("--passcode", type=_passcode, metavar="CODE",
                       help="the passcode to ask the iPad for (default: a random six-digit one)")
    _add_root_option(serve)
    serve.set_defaults(handler=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command named in ``argv`` (default: ``sys.argv[1:]``) and return its exit status.

    A usage mistake (unknown command, missing argument) makes argparse print the usage and
    exit with status 2. A ``ProjectError`` is printed as ``error: ...`` and returns 1.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except ProjectError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _add_root_option(parser: argparse.ArgumentParser) -> None:
    """Give a command the ``--root`` option: the folder that holds the projects."""
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT), metavar="DIR",
                        help=f"folder that holds the projects (default: {DEFAULT_ROOT}, "
                             "relative to the current folder)")


def _port(text: str) -> int:
    """Read a port number for ``--port``: a whole number from 1 to 65535."""
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"{text!r} is not a port number (1 to 65535)")
    return port


def _passcode(text: str) -> str:
    """Read a passcode for ``--passcode``: any text that is not blank, without the spaces around it.

    (The server drops them anyway, from this and from what the iPad sends, so that a space
    that a keyboard adds cannot lock anybody out; here it is dropped so that the banner shows the
    passcode as it will be asked for.)
    """
    if not text.strip():
        raise argparse.ArgumentTypeError("the passcode must not be blank")
    return text.strip()


def _comma_list(text: str) -> list[str]:
    """Split ``"a, b,c"`` into ``["a", "b", "c"]``; stray spaces and empty items are dropped."""
    return [item.strip() for item in text.split(",") if item.strip()]


def _new_project(args: argparse.Namespace) -> int:
    """The ``new-project`` command: create the project and say what was made."""
    cfg = create_project(
        args.root, args.name,
        images=args.images, boxes=args.boxes, queue=args.queue,
        queue_order=args.queue_order, export_dir=args.export,
    )

    if cfg.boxes_file is None:
        boxes = "(none: the box features stay hidden)"
    else:
        boxes = str(cfg.boxes_file)
    if cfg.queue_file is None:
        queue = "(none: images are queued in filename order)"
    elif cfg.queue_order:
        queue = f"{cfg.queue_file}  (groups, first to last: {', '.join(cfg.queue_order)})"
    else:
        queue = f"{cfg.queue_file}  (no --queue-order given: without it the file has no effect)"

    print(f"Created project {cfg.name!r} in {cfg.dir}")
    print(f"  images: {cfg.images_dir}")
    print(f"  boxes:  {boxes}")
    print(f"  queue:  {queue}")
    print(f"  export: {cfg.export_dir}")
    return 0


def _export(args: argparse.Namespace) -> int:
    """The ``export`` command: write the export of the project and say what it holds."""
    cfg = load_project(args.root / args.name)
    with closing(open_db(cfg)) as conn:
        counts = export_project(conn, cfg)

    print(f"Exported project {cfg.name!r} to {cfg.export_dir}")
    print(f"  labels:      {counts['labels']}")
    print(f"  images:      {counts['images_exported']} with masks ({counts['images_done']} done), "
          f"{counts['images_total']} in the project")
    print(f"  annotations: {counts['annotations']}")
    return 0


def _backup(args: argparse.Namespace) -> int:
    """The ``backup`` command: write the backup zip of the project and say where it is."""
    cfg = load_project(args.root / args.name)
    zip_path = backup_project(cfg)

    print(f"Backed up project {cfg.name!r} to {zip_path}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    """The ``serve`` command: load the projects, print how to connect, run the server.

    The web server and the web framework are imported here and not at the top of the file, so
    that the other commands do not wait for them to load.
    """
    import uvicorn

    from annotator.auth import load_or_create_secret
    from annotator.banner import print_banner
    from annotator.server import create_app, describe_projects

    # A folder that is not there is more likely a typo than a wish for a server with nothing to
    # serve, and the secret must not be written to a folder that was made by mistake.
    if not args.root.is_dir():
        raise ProjectError(f"the projects folder {args.root} does not exist; make a project "
                           f"first: python -m annotator new-project NAME --images DIR")
    passcode = args.passcode if args.passcode is not None else f"{secrets.randbelow(10 ** 6):06d}"

    app = create_app(args.root, passcode, load_or_create_secret(args.root))
    _back_up_at_start(app.state.projects)
    # The banner shows when each project's newest backup was: the one just made, if it worked.
    listing = [{**entry, "last_backup": last_backup(args.root / entry["name"])}
               for entry in describe_projects(app.state.projects)]
    print_banner(passcode=passcode, host=args.host, port=args.port, projects=listing)
    try:
        # "warning": the console is for the banner. Problems (errors in a request, a port that
        # is taken) are still printed; a line for every request is not.
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    except KeyboardInterrupt:       # Ctrl+C: uvicorn finishes the requests under way, then this
        pass
    print("Stopped.")
    return 0


def _back_up_at_start(projects: dict) -> None:
    """Make the automatic backup of every project that works, as ``serve`` starts.

    ``projects`` is the app's ``{name: ProjectConfig | BrokenProject}``; a broken project is left
    alone (its files are what is wrong with it). A backup can fail (a full disk, a folder that
    cannot be written): that is one warning line, and the server starts all the same, because the
    expert must be able to work; the banner's "último backup" then shows an older date, or
    "nenhum". Any exception counts as such a failure, not only the expected ``OSError`` and
    ``sqlite3.Error``, for the same reason.
    """
    for project in projects.values():
        if not isinstance(project, ProjectConfig):
            continue
        try:
            auto_backup(project)
        except Exception as error:      # see the docstring: never a reason not to start
            logger.warning("the automatic backup of the project %r did not work: %s",
                           project.name, " ".join(f"{type(error).__name__}: {error}".split()))


if __name__ == "__main__":
    sys.exit(main())

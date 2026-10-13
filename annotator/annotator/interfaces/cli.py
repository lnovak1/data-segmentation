"""The command line: the commands of ``python -m annotator``, and what each one does.

The program has one way in, the command line. In the stack, Docker starts the server with it (the image runs
``python -m annotator serve``: see the Dockerfile), and a person runs the other commands inside the server's
container, or in a fresh one when the server must be stopped::

    docker compose exec annotator python -m annotator export CariesXrays
    docker compose exec annotator python -m annotator backup
    docker compose run --rm annotator restore backups/manual-20261012-181500Z.dump

The commands (spec, section 7.4)::

    serve                                   start the server that the iPad and the admin screen talk to
    export PROJECT [--include-unfinished]   write the project's COCO file and print its path
    backup                                  back the database up now and print the file's path
    restore FILE [--yes]                    put a backup back in place of the database

``backup`` and ``restore`` come with a later step of the rebuild. They are named here already, with their
arguments, so that the help and the documents show what is coming; until then each one says that it is not
available yet, and fails.

How a command is made
---------------------

A command is a function ``handler(args, runtime) -> int``. It is given the parsed arguments and the ``Runtime`` (the
settings, the use cases, and a way to make the web app), and it returns the exit status: 0 when it did what it was
asked. ``build_parser`` names the commands, their arguments and their help, and points each one at its function
with ``set_defaults(handler=...)``. To add a command: a sub-parser in ``build_parser`` and a function.

Why the commands do not make what they use
------------------------------------------

This module is part of the interface layer. It may call the use cases, but it must not know how they are made:
which database, which folders. That is the composition root's job (``annotator/bootstrap.py``). So the commands are
handed a ``Runtime`` that ``__main__.py`` builds, and this module never imports ``annotator.infrastructure``
(``tests/test_architecture.py`` checks it). The same is what lets a test run ``serve`` over a stand-in, with a
``run`` that only notes down what it was asked instead of starting a web server.

What ``export`` does
--------------------

``export CariesXrays`` makes the project's COCO file (``application/export.py``) and prints its path, on a line of
its own and nothing else, so that a script can take it (``path=$(docker compose exec ... export CariesXrays)``)::

    /app/exports/CariesXrays/CariesXrays-coco-20261020-101500Z.json

The path is the one the program sees. In the container the folder ``/app/exports`` is the ``exports`` folder of
the repository on the Mac (``compose.yaml``), so this file is ``exports/CariesXrays/CariesXrays-coco-...json`` there,
which is the name the training config gives. Only the images that are done are in the file, unless
``--include-unfinished`` asks for every image. The command is safe while the server runs: it reads the database in
one moment and never overwrites a file. A project that does not exist, or a folder that cannot be written, is one line
on stderr and status 1, like every other refusal.

What ``serve`` does
-------------------

By the time ``serve`` runs, ``__main__`` has read the settings, waited for PostgreSQL and built the tables. ``serve``
makes the web app, prints the banner (``banner.py``), and hands the app to uvicorn, the web server, which runs it
until the server is stopped (``docker compose stop``, or Ctrl+C outside Docker). It listens where the settings say
(``ANNOTATOR_HOST`` and ``ANNOTATOR_PORT``), which is by default ``0.0.0.0``, every address of the container,
because Docker forwards the port to the container's own address, and port 8765. uvicorn runs the app in this one
process, with one worker: the app object is handed over, and uvicorn can only start more workers from an import
path.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass

import uvicorn
from fastapi import FastAPI

from annotator.application.services import Services
from annotator.interfaces.banner import print_banner
from annotator.settings import Settings


@dataclass(frozen=True)
class Runtime:
    """What a command works with. ``__main__`` makes one when the program starts, through the composition root.

    ``settings`` are the program's settings and ``services`` its use cases (``application/services.py``).
    ``make_app`` makes the web app over them. It is a function, called only by the command that needs the app
    (``serve``), because making the app reads the key that signs the session cookies from the database, which the
    other commands have no use for.
    """

    settings: Settings
    services: Services
    make_app: Callable[[], FastAPI]


def build_parser() -> argparse.ArgumentParser:
    """The argument parser, with one sub-parser for each command, each pointing at its handler."""
    parser = argparse.ArgumentParser(
        prog="python -m annotator",
        description="Annotator for drawing labelled masks on images with an iPad and an Apple Pencil. "
                    "In the stack, run a command inside the server's container: "
                    "docker compose exec annotator python -m annotator COMMAND.",
    )
    # No metavar: argparse then lists the commands in the usage line, so running the program
    # without one shows what is available.
    commands = parser.add_subparsers(dest="command", required=True)

    serve_command = commands.add_parser(
        "serve",
        help="start the server (the command the image runs)",
        description="Wait for the database, build its tables the first time, print the banner (the iPad's "
                    "address and its QR code, the admin screen, the projects), and serve the iPad and the admin "
                    "screen on port 8765 until the server is stopped. The settings come from the environment "
                    "(.env, through Docker Compose).",
    )
    serve_command.set_defaults(handler=serve)

    export_command = commands.add_parser(
        "export",
        help="write a project's COCO file and print its path",
        description="Write the project's annotations as one COCO JSON file into exports/PROJECT/ and print its "
                    "path. Only the images that are done, unless --include-unfinished. Safe while the server runs: "
                    "it reads the database in one moment, and never overwrites an earlier file.",
    )
    export_command.add_argument("project", metavar="PROJECT", help="the project's name, as the admin screen shows it")
    export_command.add_argument("--include-unfinished", action="store_true",
                                help="also export the images that are not done yet")
    export_command.set_defaults(handler=export)

    backup = commands.add_parser(
        "backup",
        help="back the database up now and print the file's path (not available yet)",
        description="Write a backup of the whole database into backups/ and print its path. "
                    "Safe while the server runs.",
    )
    backup.set_defaults(handler=not_available_yet)

    restore = commands.add_parser(
        "restore",
        help="put a backup back in place of the database (not available yet)",
        description="Replace the database with a backup from backups/, after a backup of what is there now. "
                    "The server must be stopped: docker compose stop annotator, then "
                    "docker compose run --rm annotator restore backups/FILE.",
    )
    restore.add_argument("file", metavar="FILE", help="the backup, e.g. backups/manual-20261012-181500Z.dump")
    restore.add_argument("--yes", action="store_true", help="do not ask to type RESTORE first")
    restore.set_defaults(handler=not_available_yet)
    return parser


def serve(args: argparse.Namespace, runtime: Runtime, *, run: Callable[..., None] = uvicorn.run) -> int:
    """The ``serve`` command: make the app, print the banner, and run the web server until it is stopped.

    ``run`` is the web server, uvicorn's ``run``; a test hands in one that only notes its call down. The banner is
    printed before the server runs, so that it is in the log as soon as the server answers.
    """
    settings = runtime.settings
    app = runtime.make_app()
    print_banner(public_url=settings.public_url, port=settings.port, projects=runtime.services.work.projects(),
                 last_backup=None)          # no backups yet: they come with a later step of the rebuild
    try:
        # "warning": the log is for the banner. Problems (an error in a request, a port that is taken) are still
        # printed; a line for every request is not.
        run(app, host=settings.host, port=settings.port, log_level="warning")
    except KeyboardInterrupt:       # Ctrl+C outside Docker: uvicorn finishes the requests under way, then this
        pass
    print("Stopped.")
    return 0


def export(args: argparse.Namespace, runtime: Runtime) -> int:
    """The ``export`` command: write the project's COCO file and print its path, and nothing else, on stdout.

    The use case answers with the file's name; the path is asked of it too (``Exports.path``), so that the command
    prints the place the program really wrote to. A project that does not exist (``UnknownProject``) and a folder
    that cannot be written (``ExportFailed``) are raised, and ``__main__`` turns them into one line and status 1.
    """
    exports = runtime.services.exports
    made = exports.export(args.project, include_unfinished=args.include_unfinished)
    print(exports.path(args.project, made["file"]))
    return 0


def not_available_yet(args: argparse.Namespace, runtime: Runtime) -> int:
    """The handler of the commands whose step of the rebuild has not come yet: say so on stderr, and fail."""
    print(f"error: the command '{args.command}' is not available yet: it comes with a later step of the rebuild",
          file=sys.stderr)
    return 1

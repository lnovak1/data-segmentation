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

The first line of the table is the stack's own command; the others are run by a person, inside the container of the
server (or in a fresh one, for ``restore``).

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

What ``backup`` does
--------------------

``backup`` copies the whole database into ``backups/manual-<YYYYmmdd-HHMMSS>Z.dump`` (UTC) and prints the path, on a
line of its own and nothing else, like ``export``::

    /app/backups/manual-20261012-181500Z.dump

It is safe while the server runs: ``pg_dump`` reads one consistent snapshot and no save waits for it. The path is the
one the program sees (inside the container ``/app/backups`` is the ``backups`` folder of the repository on the Mac), and
``restore`` accepts it as it is. A backup that cannot be made (``pg_dump`` fails, the folder cannot be written) is one
line on stderr and status 1.

What ``restore`` does
---------------------

``restore FILE`` puts a backup back in place of the database. It replaces every table, so it is careful, in this order
(spec 8.3)::

    1. no server is running                   the server holds a lock on the database; if it is taken, "stop it first"
    2. the file is a backup of the folder     not a file somewhere else, and not just any file
    3. the person types RESTORE               unless --yes
    4. a pre-restore backup is made of what is there now
    5. the backup is restored, all of it or none of it (one transaction)
    6. it says what to do next: docker compose start annotator

The first two checks come *before* the person is asked anything (``Backups.check_restore``): being asked to confirm
what cannot be done is no help. Anything but ``RESTORE`` at the prompt, an empty line, Ctrl+D or Ctrl+C, stops with
status 1 and changes nothing. The server must be stopped, so the command runs in a fresh container of the service::

    docker compose stop annotator
    docker compose run --rm annotator restore backups/manual-20261012-181500Z.dump
    docker compose start annotator

``FILE`` is the name of a backup (``manual-20261012-181500Z.dump``), its path from where the program runs
(``backups/manual-20261012-181500Z.dump``) or its full path (what ``backup`` prints).

What ``serve`` does
-------------------

By the time ``serve`` runs, ``__main__`` has read the settings, waited for PostgreSQL and built the tables. ``serve``
then takes the server's lock on the database, makes the automatic backup, makes the web app, prints the banner
(``banner.py``), and hands the app to uvicorn, the web server, which runs it until the server is stopped
(``docker compose stop``, or Ctrl+C outside Docker)::

    take the lock     a second server on the same database, or a restore, finds it taken; it is held until serve ends
    auto backup       one warning in the log if it fails, and the server starts all the same (spec 2.4, step 5);
                      skipped, with one line in the log, while the database holds no project yet
    the banner        with the date of the last backup, or "nenhum"
    serve             on ``ANNOTATOR_HOST`` and ``ANNOTATOR_PORT``

The lock comes first so that nothing else is done to a database that another server is working on: if it is taken,
``serve`` prints one line and stops with status 2 ("the program could not start"). It listens where the settings
say, which is by default ``0.0.0.0``, every address of the container, because Docker forwards the port to the
container's own address, and port 8765. uvicorn runs the app in this one process, with one worker: the app object is
handed over, and uvicorn can only start more workers from an import path.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass

import uvicorn
from fastapi import FastAPI

from annotator.application.services import Services
from annotator.interfaces.banner import backup_time_text, print_banner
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
        description="Wait for the database, build its tables the first time, take the server's lock, make an "
                    "automatic backup (not while the database holds no project yet), print the banner (the iPad's "
                    "address and its QR code, the admin screen, the projects, the last backup), and serve the iPad "
                    "and the admin screen on port 8765 until the server is stopped. The settings come from the "
                    "environment (.env, through Docker Compose).",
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

    backup_command = commands.add_parser(
        "backup",
        help="back the database up now and print the file's path",
        description="Write a backup of the whole database into backups/ (manual-<time>.dump, UTC) and print its "
                    "path. Safe while the server runs.",
    )
    backup_command.set_defaults(handler=backup)

    restore_command = commands.add_parser(
        "restore",
        help="put a backup back in place of the database",
        description="Replace the database with a backup from backups/, after a backup of what is there now "
                    "(pre-restore-<time>.dump). It asks you to type RESTORE, unless --yes. The server must be "
                    "stopped: docker compose stop annotator, then docker compose run --rm annotator restore "
                    "backups/FILE, then docker compose start annotator.",
    )
    restore_command.add_argument("file", metavar="FILE",
                                 help="the backup: its name, or its path, e.g. backups/manual-20261012-181500Z.dump")
    restore_command.add_argument("--yes", action="store_true", help="do not ask to type RESTORE first")
    restore_command.set_defaults(handler=restore)
    return parser


def serve(args: argparse.Namespace, runtime: Runtime, *, run: Callable[..., None] = uvicorn.run) -> int:
    """The ``serve`` command: hold the server's lock, make the automatic backup, print the banner, and run the web server.

    ``run`` is the web server, uvicorn's ``run``; a test hands in one that only notes its call down. The lock is held
    for the whole life of the server (the ``with`` ends when the server stops, by Ctrl+C or by an error), and the
    banner is printed before the server runs, so that it is in the log as soon as the server answers. If the lock is
    taken, nothing else is done: one line on stderr and status 2.
    """
    settings = runtime.settings
    backups = runtime.services.backups
    with backups.hold_server_lock() as taken:
        if not taken:
            print("error: another annotator server (or a restore) is already using this database: "
                  "stop it first with docker compose stop annotator", file=sys.stderr)
            return 2
        backups.auto_backup()                       # a failure is one warning in the log; the server starts all the same
        app = runtime.make_app()
        print_banner(public_url=settings.public_url, port=settings.port, projects=runtime.services.work.projects(),
                     last_backup=backup_time_text(backups.last_backup()))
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


def backup(args: argparse.Namespace, runtime: Runtime) -> int:
    """The ``backup`` command: make a manual backup and print its path, and nothing else, on stdout.

    The path is asked of the use case (``Backups.path``), as ``export`` asks for its own, so that the command prints the
    place the program really wrote to. A backup that cannot be made (``BackupFailed``) is raised, and ``__main__`` turns
    it into one line and status 1.
    """
    backups = runtime.services.backups
    made = backups.backup("manual")
    print(backups.path(made["file"]))
    return 0


def restore(args: argparse.Namespace, runtime: Runtime, *, ask: Callable[[str], str] = input) -> int:
    """The ``restore`` command: check, ask the person to type ``RESTORE``, make the safety backup, restore, say what next.

    ``ask`` is the function that asks a question and returns the answer, ``input`` for a person at a terminal; a test
    hands in its own. The checks that can refuse (``ServerRunning``, ``UnknownBackup``) come first, before anybody is
    asked, and are raised for ``__main__`` to turn into one line and status 1. Anything but ``RESTORE`` at the prompt
    (an empty line, end of input, Ctrl+C too) is status 1 and nothing is changed. With ``--yes`` nobody is asked.
    """
    backups = runtime.services.backups
    chosen = backups.check_restore(args.file)
    if not args.yes:
        print(f"This puts the backup {chosen['file']} (made {backup_time_text(chosen['created_at'])}) in place of "
              "everything in the database.")
        print("What is there now is saved first, as a pre-restore backup in the same folder.")
        if not _typed_restore(ask):
            print("error: not restored: RESTORE was not typed, and nothing was changed", file=sys.stderr)
            return 1
    done = backups.restore(args.file)
    print(f"Restored {done['restored']}.")
    print(f"The database as it was before is saved as {backups.path(done['pre_restore']['file'])}.")
    print("Now start the server again: docker compose start annotator")
    return 0


def _typed_restore(ask: Callable[[str], str]) -> bool:
    """Whether the person typed ``RESTORE`` (the blanks around it do not count). Nothing typed, ever, is a no."""
    try:
        return ask("Type RESTORE to continue: ").strip() == "RESTORE"
    except (EOFError, KeyboardInterrupt):               # standard input closed (a script, ``run -T``), or Ctrl+C
        return False

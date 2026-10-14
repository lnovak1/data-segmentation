"""The program's front door: ``python -m annotator <command>``, and the order in which it starts.

When a package is run with ``python -m``, Python runs its ``__main__.py``. The image starts the server this way
(``ENTRYPOINT ["python", "-m", "annotator"]`` and ``CMD ["serve"]`` in the Dockerfile), and a person runs the other
commands this way inside the container::

    docker compose exec annotator python -m annotator --help

The commands themselves are in ``interfaces/cli.py``. That module belongs to the interface layer, which may use the
use cases but must not know how they are made. This file makes them, through the composition root
(``bootstrap.py``), and hands them over in a ``Runtime``. So it is, with ``bootstrap.py``, one of the two modules
that import every layer.

The start-up
------------

``main`` first reads the command line, before anything else, so that ``python -m annotator --help`` works anywhere,
without a single setting and without a database. Then come the steps of the start-up (spec, section 2.4)::

    1. read and check the settings              annotator.settings.load_settings, from the environment
    2. connect to PostgreSQL, trying for 30 s   bootstrap.prepare_database
    3. build the tables, the first time         bootstrap.prepare_database (alembic upgrade head)
       ... build the use cases over the database and the folders, and run the command ...
    4. take the server's lock                   cli.serve (exits with 2 if another server holds it)
    5. make an automatic backup                 cli.serve (a failure is one warning; the server starts all the same;
                                                skipped while the database holds no project yet)
    6. print the banner                         cli.serve
    7. serve on 0.0.0.0:8765, one worker        cli.serve, with a thread beside it that makes the automatic backup
                                                of step 5 again every 24 hours, by the same rules, while it runs

Steps 1 to 3 are the same for every command: each one needs the settings and a database with its tables. Steps 4 to 7
are ``serve``'s own. The lock, taken in step 4 and held until the server stops, is what lets a restore know that a
server is running (``restore`` refuses while it is held, and holds it itself while it works).

What goes wrong is one line
---------------------------

A person reads what the program says when it stops (on the terminal, or in ``docker compose logs annotator``), so
an expected failure is one line on stderr that says what to fix, never a traceback. The exit status says how it
went::

    0   the command did what it was asked
    1   the command was refused: a rule said no (a project that does not exist, ...): a DomainError or an
        ApplicationError
    2   the program could not start: a setting is missing or breaks a rule (SettingsError), or the database
        did not answer in time (DatabaseUnavailable). argparse uses 2 too, for a command line it cannot read.

A problem nobody expected (a bug, a disk that fails) is not caught: its traceback is what a person needs to fix it.
The settings may hold several problems at once, one per line; they are joined into the one line with "; ". Their
messages never repeat a passcode (``annotator.settings``), and the database's never holds its password.
"""

import os
import sys

from annotator.application.errors import ApplicationError
from annotator.bootstrap import build_app, build_services, prepare_database
from annotator.domain.errors import DomainError
from annotator.infrastructure.database import DatabaseUnavailable
from annotator.infrastructure.secrets import read_secret
from annotator.interfaces.cli import Runtime, build_parser
from annotator.settings import SettingsError, load_settings


def main(argv: list[str] | None = None) -> int:
    """Run the command that ``argv`` names (the program's own arguments when ``None``); return the exit status."""
    args = build_parser().parse_args(argv)          # --help and a command line it cannot read stop here

    try:
        settings = load_settings(os.environ)
        engine = prepare_database(settings)
    except (SettingsError, DatabaseUnavailable) as error:
        _say(error)
        return 2

    try:
        services = build_services(settings, engine)
        runtime = Runtime(settings=settings, services=services,
                          make_app=lambda: build_app(settings, services, read_secret(engine)))
        return args.handler(args, runtime)
    except (DomainError, ApplicationError) as error:
        _say(error)
        return 1
    finally:
        engine.dispose()        # close the database connections that are still open


def _say(error: Exception) -> None:
    """Write ``error`` on stderr as one line: ``error: <what is wrong>``."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    print("error: " + "; ".join(lines), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())

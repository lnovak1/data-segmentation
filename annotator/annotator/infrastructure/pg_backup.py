"""The backups' runner: ``pg_dump`` and ``pg_restore`` for the copies, and an advisory lock for the server.

The application decides what a backup is (``application/backups.py``: the names, how many are kept, the order of a
restore) and asks this module, through the port ``BackupRunner``, for the three things that need the outside world:
to copy the database into a file, to put a copy back, and to say whether a server is using the database.

``pg_dump`` and its custom format
---------------------------------

``pg_dump`` is the tool that PostgreSQL itself comes with for copying a database, and the image has it
(``postgresql-client-18``, the same major version as the server, which ``pg_dump`` insists on). This module runs it
like this::

    pg_dump --format=custom --file=<temporary file> --host=db --port=5432 --username=annotator --dbname=annotator

*Custom format* means a single compressed file that holds the whole database: the definition of every table, every row
(the expert's masks among them, as bytes), and the state of the numbering of the ids. It is not SQL text that can
be read in an editor; ``pg_restore`` reads it. It is much smaller than the text, and ``pg_restore`` can choose what to
restore from it. ``pg_dump`` reads one *snapshot* of the database, the way a transaction sees it from its first
statement to its last, whatever is saved meanwhile (PostgreSQL keeps the old versions of rows for it, ``MVCC``), and it
takes only the lightest of table locks, which no save waits for. So a backup can be made while the expert works, and it
shows the database as it was at one moment: a drawing is in it whole or not at all.

``pg_restore`` and ``--single-transaction``
-------------------------------------------

To put a copy back this module runs::

    pg_restore --clean --if-exists --single-transaction --no-owner --host=db ... --dbname=annotator <backup file>

* ``--clean --if-exists`` drops each table (and index, and so on) before it makes it again from the copy; ``IF EXISTS``
  makes that work on a database that has nothing yet, which is what a new volume is after ``docker compose down -v``.
* ``--single-transaction`` wraps all of it in one ``BEGIN ... COMMIT``. A transaction is all or nothing: if any
  statement fails (a table that something depends on cannot be dropped, the file is cut short), PostgreSQL undoes
  everything that was done, and the database is exactly as it was. Without it, a restore that failed in the middle
  would leave some tables new and some old, which is worse than either.
* ``--no-owner`` does not try to give the objects to the user who owned them when the copy was made.

The password never goes on a command line
-----------------------------------------

Both tools are given the password in their environment (``PGPASSWORD``), never in their arguments. The arguments of a
running program can be read by every user of the computer (``ps``), and the environment of a process only by that
process. The other ``PG...`` variables of the surroundings are not passed on, so that nothing sends the tools to
another server than the program's. ``--no-password`` makes a wrong password fail at once instead of asking for one.
What a tool says when it fails is turned into ``BackupFailed`` (its last line that says ``error``, without the path
of the container); a password does not come out, since no tool prints it.

The file appears whole
----------------------

``pg_dump`` takes seconds, and a backup must never be seen half written (the admin screen lists the folder; the banner
reads it). So the dump is written to a hidden temporary file beside the target and given its real name only when
``pg_dump`` has finished with success, by a hard link, which makes the name appear on a file that is already complete
(``files.write_then_publish``; ``files.py`` explains how, why an existing backup is never overwritten, and the one case,
a folder that cannot make hard links, where the name shows empty for the length of one rename). The temporary file is
created before ``pg_dump`` starts, so a folder that cannot be written is told in the operating system's own words
(``Permission denied``) and not in ``pg_dump``'s, which repeat a path of the container. ``pg_dump`` syncs its output
file to the disk itself before it exits.

The server's lock
-----------------

A restore replaces every table, and must not run under a server that is working on them. How does it know a server is
running, when the server is in another container? Through the one thing they share, the database. PostgreSQL has
*advisory locks*: a lock that is not on a table or a row but on a number, which means whatever the programs that use it
agree it means. Here the number is ``SERVER_LOCK_KEY`` (8765001, a decision of the plan) and it means "a server is using
this database". ``python -m annotator serve`` takes it before it does anything else and holds it for as long as it lives;
a second server, and a restore, find it taken::

    SELECT pg_try_advisory_lock(8765001)       -- true: now it is ours. false: somebody else's.

The lock belongs to a *session* (a connection), and PostgreSQL lets it go when the session ends, however it ends. That
is why the lock is held on a connection of its own, opened for this and kept outside the pool of connections the program
uses for its work: a connection of the pool is lent, given back and kept open, with its locks, and a lock that outlived
the server would make every later restore refuse. A server that is killed, or whose container is removed, loses its
connection and with it the lock; nobody has to clean up. (A database that restarts also drops it, and a server that
runs on through that restart no longer holds it: the lock guards against a mistake, it is not a proof.)

``server_running`` only *looks*: it reads the list of locks that PostgreSQL keeps (``pg_locks``) and takes nothing, so a
server that starts at the same moment does not find the lock taken by the question.

Is there anything to back up?
-----------------------------

``holds_a_project`` is one more look, and a cheap one: ``SELECT EXISTS (SELECT 1 FROM projects)``, through the program's own
connections. The automatic backup asks it before it dumps (``application/backups.py`` says why an empty database is not
backed up automatically: after ``docker compose down -v`` ten starts of the empty stack would otherwise delete every good
automatic backup). It lives here because this class is the one that has the engine for such questions; the application
sees only the question, in the words of the domain, and the rows of a table are no business of its own.
"""

import errno
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from sqlalchemy import Engine, select, text

from annotator.application.errors import BackupFailed
from annotator.infrastructure.data_folder import why
from annotator.infrastructure.files import write_then_publish
from annotator.infrastructure.orm import ProjectRow
from annotator.settings import Settings

# The number of the server's advisory lock (plan decision 11). Anything that agrees on it can take part.
SERVER_LOCK_KEY = 8765001

# How long a dump may take, in seconds, before it is stopped and the backup is a failure. The automatic backup at start
# is made before the server serves, so a dump that hangs (a lock that is never let go) must not hold the server up for
# ever (nor the later ones, every 24 hours, their thread). A database of this program's size is dumped in seconds; this
# is far above any real time.
DUMP_TIMEOUT = 30 * 60

# How long a tool waits to connect, in seconds (``PGCONNECT_TIMEOUT``): a wrong address fails instead of hanging.
CONNECT_TIMEOUT = 10

# Whether any session holds the advisory lock with the key :key in this database. ``pg_locks`` shows a lock on one
# bigint number as ``classid`` (its high 32 bits) and ``objid`` (its low 32 bits), with ``objsubid`` 1 (the lock on two
# 32-bit numbers has 2). An advisory lock belongs to one database, so only this database's rows count.
_LOCK_IS_HELD = text("""
    SELECT EXISTS (
        SELECT 1 FROM pg_locks
        WHERE locktype = 'advisory' AND granted AND objsubid = 1
          AND database = (SELECT oid FROM pg_database WHERE datname = current_database())
          AND ((classid::bigint << 32) | objid::bigint) = :key)
""")


class PgBackupRunner:
    """Copies the database with ``pg_dump`` and ``pg_restore`` and holds the server's lock (port: ``BackupRunner``).

    ``settings`` say where the database is and how to log in (the host, port, user, name and password of the database):
    the tools and the connection of the lock use them. ``engine`` is the program's own way into the same database;
    ``server_running`` asks through it. Making a runner connects to nothing.
    """

    SERVER_LOCK_KEY = SERVER_LOCK_KEY       # also as an attribute: whoever has the runner can say which lock it holds

    def __init__(self, settings: Settings, engine: Engine):
        self._settings = settings
        self._engine = engine

    # ----------------------------------------------------------------------- the copies

    def dump(self, target: Path) -> None:
        """Write the database to the file ``target`` with ``pg_dump``; the file appears whole (see ``files.py``).

        Raises ``FileExistsError`` if ``target`` exists (nothing is run then, and the file is not touched), and
        ``BackupFailed`` for everything else that goes wrong: the folder cannot be made or written, ``pg_dump`` is not
        installed, does not finish, or fails (its message ends the sentence). Then nothing is left in the folder.
        """
        target = Path(target)
        if os.path.lexists(target):                                 # no dump for a name that is taken
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), target.name)
        try:
            write_then_publish(target.parent, [target.name], self._dump_into)
        except FileExistsError as error:
            if os.path.lexists(target):
                raise                                               # taken while pg_dump ran: the caller takes another name
            raise BackupFailed(f"the backup could not be written: {why(error)}") from error     # e.g. the folder is a file
        except OSError as error:
            raise BackupFailed(f"the backup could not be written: {why(error)}") from error

    def _dump_into(self, temporary: Path) -> None:
        """The writer ``write_then_publish`` calls: fill the temporary file by running ``pg_dump`` on it."""
        command = ["pg_dump", "--format=custom", f"--file={temporary}", *self._connection_options()]
        self._run(command, failure="the backup could not be made", folder=temporary.parent, timeout=DUMP_TIMEOUT)

    def restore(self, source: Path) -> None:
        """Replace everything in the database with the copy in ``source``, with ``pg_restore``, all of it or none.

        Raises ``BackupFailed`` when ``pg_restore`` is not installed or fails (its message ends the sentence); the
        database is then as it was (the restore is one transaction).
        """
        source = Path(source)
        command = ["pg_restore", "--clean", "--if-exists", "--single-transaction", "--no-owner",
                   *self._connection_options(), str(source)]
        self._run(command, failure="the backup could not be put back", folder=source.parent, timeout=None)

    # ----------------------------------------------------------------------- running a tool

    def _connection_options(self) -> list[str]:
        """Where the database is, as options of the tools: everything but the password (see the module docstring)."""
        settings = self._settings
        return [f"--host={settings.db_host}", f"--port={settings.db_port}", f"--username={settings.db_user}",
                f"--dbname={settings.db_name}", "--no-password"]

    def _environment(self) -> dict[str, str]:
        """The environment of a tool: that of the program without its ``PG...`` variables, and the password."""
        environment = {name: value for name, value in os.environ.items() if not name.startswith("PG")}
        environment["PGPASSWORD"] = self._settings.db_password
        environment["PGCONNECT_TIMEOUT"] = str(CONNECT_TIMEOUT)
        return environment

    def _run(self, command: list[str], *, failure: str, folder: Path, timeout: float | None) -> None:
        """Run a tool to the end. Raises ``BackupFailed`` (``failure``, then the reason) if it does not do its work.

        Nothing is typed to it (``stdin`` is closed), its output is kept to find the line that says why, and ``folder``
        is the one it works in, whose path is taken out of that line.
        """
        tool = command[0]
        try:
            result = subprocess.run(command, env=self._environment(), stdin=subprocess.DEVNULL, capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
        except FileNotFoundError as error:
            raise BackupFailed(f"{failure}: {tool} could not be started: it is not installed") from error
        except OSError as error:
            raise BackupFailed(f"{failure}: {tool} could not be started: {why(error)}") from error
        except subprocess.TimeoutExpired as error:
            raise BackupFailed(f"{failure}: {tool} did not finish in {int(timeout // 60)} minutes") from error
        if result.returncode != 0:
            raise BackupFailed(f"{failure}: {_reason(tool, result, folder)}")

    # ----------------------------------------------------------------------- the server's lock

    @contextmanager
    def hold_server_lock(self) -> Iterator[bool]:
        """Try to take the server's lock for the length of the ``with`` block; the block is given whether it was taken.

        The lock is held on a connection opened here and closed at the end of the block (also when the block fails),
        outside the pool: see "The server's lock" in the module docstring. A refused try holds nothing.
        """
        settings = self._settings
        connection = psycopg.connect(host=settings.db_host, port=settings.db_port, dbname=settings.db_name,
                                     user=settings.db_user, password=settings.db_password,
                                     connect_timeout=CONNECT_TIMEOUT, autocommit=True)
        try:
            taken = connection.execute("SELECT pg_try_advisory_lock(%s::bigint)", (SERVER_LOCK_KEY,)).fetchone()[0]
            yield taken
        finally:
            connection.close()                  # the session ends, and PostgreSQL lets its locks go

    def server_running(self) -> bool:
        """Whether some program holds the server's lock right now. It only looks: it takes nothing."""
        with self._engine.connect() as connection:
            return bool(connection.execute(_LOCK_IS_HELD, {"key": SERVER_LOCK_KEY}).scalar_one())

    def holds_a_project(self) -> bool:
        """Whether the database has a row in ``projects``, archived or not. It only looks: it changes and takes nothing."""
        with self._engine.connect() as connection:
            return bool(connection.execute(select(select(ProjectRow.project_id).exists())).scalar_one())


def _reason(tool: str, result: subprocess.CompletedProcess, folder: Path) -> str:
    """The line of a tool's complaint that says what went wrong, as one line and without the path of the container.

    ``pg_dump`` and ``pg_restore`` write their complaints to the standard error, often with lines after the one
    that matters (``pg_restore: error: ...`` and then ``Command was: DROP TABLE ...``, which can run to many lines of SQL).
    The last line that begins ``<tool>: error:`` is the one; if there is none, the last line there is; if the tool said
    nothing, its exit status. The folder is taken out of the paths in the line (``/app/backups/.x.tmp`` is shown as
    ``.x.tmp``): it is where the container keeps the backups. Only the folder *and its separator* are taken out: the
    folder of a bare file name is ``.``, and taking out a lone dot would take out every dot of an address.
    """
    lines = [" ".join(line.split()) for line in result.stderr.splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith(f"{tool}: error:")]
    line = errors[-1] if errors else lines[-1] if lines else f"{tool} failed with exit status {result.returncode}"
    for prefix in (f"{folder}{os.sep}", f"{folder.resolve()}{os.sep}"):      # as given, and as the system spells it
        line = line.replace(prefix, "")
    return line

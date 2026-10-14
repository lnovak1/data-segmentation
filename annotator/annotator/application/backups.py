"""Backups: the use cases that copy the whole database into a file, list the copies, and put one back.

Why there are backups
---------------------

The expert's annotations live in one place: the database, in the Docker volume ``pgdata``. ``docker compose down -v``
deletes that volume, a disk can fail, and a restore can be a mistake. A *backup* is a file that holds a complete copy of
the database (every project, label, annotation and mask), in the ``backups/`` folder of the Mac, so that the volume is
not the only place the expert's work exists::

    backups = Backups(runner, backups_dir, clock)
    backups.backup()                       # {"file": "manual-20261012-181500Z.dump", "kind": "manual",
                                           #  "created_at": "2026-10-12T18:15:00.000+00:00", "bytes": 1893224}
    backups.list()                         # the backups, newest first
    backups.restore("manual-20261012-181500Z.dump")

The copy itself is the runner's (``BackupRunner``: ``pg_dump`` and ``pg_restore``; ``infrastructure/pg_backup.py``).
This module is the program's own part of it: the names, how many files are kept, what the screens say, and the order
of a restore.

The three kinds, and the names
------------------------------

The kind of a backup is the prefix of its file name, and the name carries the UTC moment it was made::

    auto-20261012-181500Z.dump           made when the server starts, and every 24 hours while it runs (``auto_backup``)
    manual-20261012-181500Z.dump         made by the "Back up now" button or the ``backup`` command
    pre-restore-20261012-190000Z.dump    made by ``restore`` before it changes anything: the way back from a mistake

A name that is taken gets ``-2``, ``-3``... before the extension, and an existing file is never overwritten (two
backups in the same second, say). The moment in the name is what the list shows as ``created_at`` and what decides
which backup is the newest: nothing here reads the modification time of a file, which a copy to another disk changes.

When the automatic backups are made
-----------------------------------

When the server starts (spec 2.4, step 5), and then every ``AUTO_BACKUP_INTERVAL`` (24 hours) for as long as it runs
(ruling R35). The first version of the annotator was started by hand for each session of work, so "a backup at every
start" meant a backup per session. This one is not: the stack runs under ``restart: unless-stopped``, Docker Desktop
starts it again at login, and the server can run for weeks without a restart. With a backup only at start, the work of
those weeks would be in the database alone, and the copy of ``backups/`` that the README asks for at the end of each
working day would copy nothing new. So ``serve`` keeps a thread that makes the automatic backup again every day
(``interfaces/cli.py``). It calls ``auto_backup``, so every rule of this module holds for it exactly as at start: an
empty database is skipped, a failure is one warning, and the retention below. ``pg_dump`` reads a consistent snapshot
while the expert works, so the server does not have to stop for it.

Retention, and why the newest file is never pruned
--------------------------------------------------

The server makes an automatic backup when it starts and every 24 hours while it runs, so left alone they would fill
the disk. After each *automatic* backup the newest ``AUTO_KEEP`` (10) automatic backups are kept and the older ones are
deleted. Manual backups and the safety backups of a restore are never deleted by the program: somebody made them on
purpose.

"The newest" is decided by the moment in the name. That is the trap of the first version: with the clock set back (a
wrong date after a power cut, a virtual machine restored from a snapshot) the backup just made has a name that sorts
among the *oldest*, and a program that keeps "the ten newest names" deletes the one file it has just written. Here the
file just made is always kept, whatever its name sorts as, so the folder may hold eleven for a while. A backup that
cannot be pruned (the folder lets it be written and not deleted) is still a backup: pruning only warns.

A restore
---------

``restore`` puts a backup back in place of the database. It is a dangerous command, so it is done in this order
(spec 8.3)::

    1. no server is running         (``ServerRunning`` otherwise)
    2. the file is a backup of the folder   (``UnknownBackup`` otherwise)
    3. a pre-restore backup is made of what is there now
    4. the backup is restored, all of it or none of it

and the lock that says "a server is running" is *held* by the restore from step 1 to the end, so that no server
starts in the middle of it either. The person who types the command is asked to confirm in between (the command line
does that: ``interfaces/cli.py``); ``check_restore`` makes the first two checks alone, so that he hears about a server
that is running before he is asked anything.

The automatic backup cannot stop the server
-------------------------------------------

``auto_backup`` is called when the server starts, and then every day by the thread of ``serve``. A server that does not
start, or that stops, because a backup failed is worse than one that goes on without a backup (the expert waits, and
the work is not saved either way), so whatever goes wrong there is one warning in the log and ``None``. The banner,
printed at start, then shows the date of the last backup that did work, and an old date is the sign that the automatic
backups have stopped; while the server runs, each failed one is a warning in its log, and the admin screen lists the
backups that were made.

An empty database is not backed up automatically
------------------------------------------------

``docker compose down -v`` deletes the database but not ``backups/``: the stack then starts with no project at all,
and the good backups are the only copy of the expert's work. Every start makes an automatic backup, and only the newest
ten are kept, so ten starts of the empty stack (or a few minutes of a crash loop under ``restart: unless-stopped``, or
ten days of the empty stack left running) would delete every good automatic backup and leave ten copies of nothing. So
``auto_backup`` first asks the runner whether the database holds a project (``holds_a_project``: an archived project
counts, it keeps its annotations) and, if it holds none, **skips**: nothing is dumped and nothing is pruned, and the log
says so in one line, at start and every day after. The banner goes on showing the newest backup that exists, or
``nenhum``. The rule is about the automatic backups only: a manual backup, and the safety backup that ``restore``
makes, are made whatever the database holds, because somebody asked.
It protects while the database is empty. A project made again before the restore ends the protection (the automatic
backups start again, now of a nearly empty database), which is why the README says to restore first.

This module imports the standard library, the domain and the application only. ``pg_dump`` and ``subprocess`` are
the runner's, in the infrastructure layer.
"""

import logging
import os
import re
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from annotator.application.errors import BackupFailed, ServerRunning, UnknownBackup
from annotator.application.ports import BackupRunner, Clock
from annotator.application.views import format_time

logger = logging.getLogger(__name__)

# How many automatic backups are kept after each automatic backup (spec 8.2). The newest, by the moment in the name.
AUTO_KEEP = 10

# How long the server waits between two automatic backups while it runs, in seconds: 24 hours (ruling R35; "When the
# automatic backups are made", above). The thread of ``serve`` that waits it out is in ``interfaces/cli.py``.
AUTO_BACKUP_INTERVAL = 24 * 3600

Kind = Literal["manual", "auto", "pre-restore"]
KINDS = ("manual", "auto", "pre-restore")

# The name of a backup: ``<kind>-<YYYYmmdd-HHMMSS>Z.dump``, with ``-2``, ``-3``... when the name was taken. The digits
# are written [0-9], not \d: \d would take the digits of any alphabet. A name is matched whole (fullmatch).
_NAME = re.compile(r"(?P<kind>auto|manual|pre-restore)-(?P<stamp>[0-9]{8}-[0-9]{6})Z(?:-(?P<number>[0-9]+))?\.dump")
_STAMP_FORMAT = "%Y%m%d-%H%M%S"

# The most names tried for one second. A name that is taken costs one look, so the bound is never near; it is there so
# that a runner that says "that name exists" for every name cannot keep the server from starting for ever.
_MOST_NAMES_TRIED = 1000


@dataclass(frozen=True)
class _Found:
    """A backup in the folder: its name, its kind, its size, and the moment and number in its name (the order it was made in)."""

    name: str
    kind: str
    size: int
    moment: datetime
    number: int


def _moment_of(stamp: str) -> datetime | None:
    """The UTC moment written in a name (``20261012-181500``), or ``None`` for digits that are no time (``999999``)."""
    try:
        return datetime.strptime(stamp, _STAMP_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _reason(error: OSError) -> str:
    """What the operating system said, without the path it repeats (``Permission denied``, ``No space left on device``).

    ``str()`` of an ``OSError`` repeats the path of this computer, which is a path of the container and no business of
    the person who reads the message. (``infrastructure/data_folder.py`` has the same two lines as ``why``: the
    application layer cannot import it.)
    """
    return error.strerror if error.strerror else str(error)


def _one_line(error: Exception) -> str:
    """The message of an error as one line: the warning of a failed automatic backup is one line of the log."""
    return " ".join(str(error).split())


class Backups:
    """The use cases of the backups. Make one with the runner, the folder of the backups and the clock.

    ``runner`` does the copying and holds the server's lock (``BackupRunner``), ``backups_dir`` is the folder the files
    are in (``/app/backups`` in the container, ``./backups`` on the Mac) and ``clock`` says what time it is.
    """

    def __init__(self, runner: BackupRunner, backups_dir: Path, clock: Clock):
        self._runner = runner
        self._dir = Path(backups_dir)
        self._clock = clock

    # ----------------------------------------------------------------------- making a backup

    def backup(self, kind: Kind = "manual") -> dict:
        """Back the database up now, as a file of ``kind``, and answer ``{"file", "kind", "created_at", "bytes"}``.

        ``file`` is the name among the backups (not a path: ``path`` gives that), ``created_at`` the UTC second in it,
        as a JSON time, ``bytes`` the size of the file. The name is the kind and the UTC second of the clock, with
        ``-2``, ``-3``... when that name is taken. After an ``auto`` backup the older automatic backups are pruned
        (see the module docstring). It is safe while the server runs: the runner reads a consistent snapshot.

        Raises ``BackupFailed`` (the message ends with the reason) if the copy cannot be made or written, and then
        nothing is left in the folder. ``ValueError`` for a kind that is none of the three: that is a mistake of the
        program, not of a person.
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
        moment = self._clock.now().astimezone(timezone.utc).replace(microsecond=0)
        target = self._dump_under_a_free_name(f"{kind}-{moment.strftime(_STAMP_FORMAT)}Z")
        try:
            size = target.stat().st_size
        except OSError as error:
            raise BackupFailed(f"the backup could not be read back after it was written: {_reason(error)}") from error
        if kind == "auto":
            self._prune(keep=target.name)
        return {"file": target.name, "kind": kind, "created_at": format_time(moment), "bytes": size}

    def auto_backup(self) -> dict | None:
        """The automatic backup: ``backup("auto")``, or one warning in the log and ``None``.

        The server asks for it when it starts, and every ``AUTO_BACKUP_INTERVAL`` while it runs (a thread of ``serve``),
        and each time it follows the rules below (see "When the automatic backups are made" in the module docstring).

        It is skipped, with the line ``the automatic backup was skipped because the database holds no project yet``
        in the log and ``None`` as the answer, while the database holds no project at all (see "An empty database is
        not backed up automatically" in the module docstring): nothing is dumped and nothing is pruned. It is a
        warning, and not an information, so that the default logging of the container shows it: it is normal at the
        very first start, and it is what a person who has just lost the database must see.

        It never raises. The server starts, and goes on serving, whether this worked or not (spec 2.4, step 5), also
        when the failure is a bug and not a disk, and also when the question whether there is a project cannot be
        answered: the warning says what it was.
        """
        try:
            if not self._runner.holds_a_project():
                logger.warning("the automatic backup was skipped because the database holds no project yet")
                return None
            return self.backup("auto")
        except BackupFailed as error:
            logger.warning("the automatic backup failed, and the server goes on without it (%s)", _one_line(error))
        except Exception as error:      # anything at all: the server must start, and go on serving
            logger.warning("the automatic backup failed, and the server goes on without it (%s: %s)",
                           type(error).__name__, _one_line(error))
        return None

    def _dump_under_a_free_name(self, stem: str) -> Path:
        """Ask the runner for a dump named ``stem.dump``, or ``stem-2.dump``, ``stem-3.dump``... if that is taken.

        A name that exists is skipped without running the dump (a dump takes seconds). A name that is taken meanwhile,
        by another backup of the same second, is the runner's ``FileExistsError`` and the next one is tried: looking and
        then writing leave a gap, and the runner's write is the step that cannot be taken twice.
        """
        try:
            for number in range(1, _MOST_NAMES_TRIED + 1):
                target = self._dir / (f"{stem}.dump" if number == 1 else f"{stem}-{number}.dump")
                if os.path.lexists(target):
                    continue
                try:
                    self._runner.dump(target)
                except FileExistsError:
                    continue
                return target
        except BackupFailed:
            raise
        except OSError as error:        # a runner that lets the disk's error through
            raise BackupFailed(f"the backup could not be written: {_reason(error)}") from error
        raise BackupFailed(f"the backup could not be written: {_MOST_NAMES_TRIED} names for one second are taken")

    def _prune(self, keep: str) -> None:
        """Delete the automatic backups beyond the newest ``AUTO_KEEP``, except the one named ``keep``.

        Whatever goes wrong is one warning and the pruning stops: the backup that was just made is safe, and a folder
        that cannot be cleaned will say so at every automatic backup.
        """
        try:
            automatic = [item for item in self._found() if item.kind == "auto"]          # newest first
            for item in automatic[AUTO_KEEP:]:
                if item.name != keep:
                    (self._dir / item.name).unlink(missing_ok=True)
        except BackupFailed as error:
            logger.warning("%s; the old automatic backups were not pruned", error)
        except OSError as error:
            logger.warning("an old automatic backup could not be deleted (%s); the others were not pruned", _reason(error))

    # ----------------------------------------------------------------------- looking at the backups

    def last_backup(self) -> str | None:
        """When the newest backup of any kind was made, as a JSON time, or ``None`` if there is none to tell of.

        That is the banner's "último backup". A folder that cannot be read is also ``None``: the banner is printed
        when the server starts, the server must start, and the automatic backup has already said what is wrong.
        """
        try:
            found = self._found()
        except BackupFailed:
            return None
        return format_time(found[0].moment) if found else None

    def path(self, file: str) -> Path:
        """The place of one of the backups, to be read or restored. Raises ``UnknownBackup``.

        ``file`` is a bare name (``manual-20261012-181500Z.dump``, as the admin screen lists them), or a path to the file
        from the folder the program runs in (``backups/manual-20261012-181500Z.dump``, as the README writes it) or in full
        (``/app/backups/...``, as ``backup`` prints it). It is a backup only if its name is one of the program's names, the
        file is directly in the backups folder (not in a folder inside it, not beside it), and it is a regular file of the
        folder's listing: a link, a folder with a backup's name, or a copy somewhere else is not.
        """
        return self._dir / self._find(file).name

    def _find(self, file: str) -> _Found:
        """The backup of the folder that ``file`` names (see ``path``). Raises ``UnknownBackup``."""
        given = Path(file)
        name = given.name
        if _NAME.fullmatch(name) is None:                       # not even the shape of a name: the disk is not asked
            raise UnknownBackup(file)
        place = self._dir / name if given.parent == Path(".") else given
        try:
            inside = place.parent.resolve() == self._dir.resolve()
        except (OSError, RuntimeError, ValueError):             # a link that loops, a name the system refuses
            inside = False
        found = next((item for item in self._found() if item.name == name), None) if inside else None
        if found is None:
            raise UnknownBackup(file)
        return found

    def _found(self) -> list[_Found]:
        """The backups in the folder, newest first. A folder that is not there holds none.

        Only regular files (a link, a folder, a hidden temporary file, a note somebody left there are not backups)
        whose name is a backup's, with a moment that exists. Ordered by the moment, then the number, so ``-10`` is
        after ``-9``. Raises ``BackupFailed`` if the folder cannot be read.
        """
        found: list[_Found] = []
        try:
            with os.scandir(self._dir) as entries:
                for entry in entries:
                    parts = _NAME.fullmatch(entry.name)
                    moment = None if parts is None else _moment_of(parts["stamp"])
                    if moment is None or not entry.is_file(follow_symlinks=False):
                        continue
                    try:
                        size = entry.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:                    # deleted since the listing: not there any more
                        continue
                    found.append(_Found(entry.name, parts["kind"], size, moment, int(parts["number"] or 1)))
        except FileNotFoundError:
            return []
        except OSError as error:
            raise BackupFailed(f"the backups could not be read: {_reason(error)}") from error
        return sorted(found, key=lambda item: (item.moment, item.number, item.name), reverse=True)

    # ----------------------------------------------------------------------- restoring

    def check_restore(self, file: str) -> dict:
        """The first two checks of a restore, alone: no server is running, and ``file`` is a backup of the folder.

        Returns the backup that would be restored, as ``list`` shows it (``{"file", "kind", "created_at", "bytes"}``),
        for the command to say which it is before it asks. Raises ``ServerRunning``, then ``UnknownBackup``: the server
        comes first because a person who has not stopped it should hear that before anything else (spec 8.3). Nothing is
        changed.
        """
        if self._runner.server_running():
            raise ServerRunning()
        return self._view(self._find(file))

    def restore(self, file: str) -> dict:
        """Put the backup ``file`` back in place of the database; answer ``{"restored", "pre_restore"}``.

        The order is the one in the module docstring, with the server's lock held from the first check to the end.
        ``restored`` is the name of the backup that was put back, and ``pre_restore`` is the safety backup that was
        made of the database as it was, in the form ``backup`` answers with. Raises ``ServerRunning``,
        ``UnknownBackup`` or ``BackupFailed``; in every case the database is as it was (a restore that fails changes
        nothing), and the safety backup, if it was made, stays.
        """
        with self._runner.hold_server_lock() as taken:
            if not taken:
                raise ServerRunning()
            source = self.path(file)
            pre_restore = self.backup("pre-restore")
            self._runner.restore(source)
        return {"restored": source.name, "pre_restore": pre_restore}

    def hold_server_lock(self) -> AbstractContextManager[bool]:
        """The server's lock, for ``serve`` to hold for as long as it runs: ``with backups.hold_server_lock() as taken:``.

        The runner's (``BackupRunner.hold_server_lock``): ``True`` if it was taken, ``False`` if another server (or a
        restore) holds it. It is here so that the command line reaches the lock through the use cases, as it reaches
        everything.
        """
        return self._runner.hold_server_lock()

    @staticmethod
    def _view(item: _Found) -> dict:
        """A backup as the screens and the commands see it: ``{"file", "kind", "created_at", "bytes"}``."""
        return {"file": item.name, "kind": item.kind, "created_at": format_time(item.moment), "bytes": item.size}

    # Last, because inside the class body the name "list" means this method from here on.
    def list(self) -> list[dict]:
        """The backups, newest first: ``[{"file", "kind", "created_at", "bytes"}]``.

        ``kind`` is the prefix of the file name and ``created_at`` the UTC second in it, as a JSON time. Only the
        files that are backups (a hidden file being written, a note, a link and a folder are not). A folder that is
        not there has none. Raises ``BackupFailed`` if the folder cannot be read.
        """
        return [self._view(item) for item in self._found()]

"""Files that appear whole, under a name nobody had: the one way the program writes files that people read.

Two features write files into folders that a person looks at while the server runs: the COCO export (``coco.py``,
into ``exports/<project>/``) and the database backup (``pg_backup.py``, into ``backups/``). Both make the same two
promises. A promise kept in two places ends up kept differently in them, so it is kept here, once, by
``write_then_publish``::

    write_then_publish(folder, numbered_names("manual-20261012-181500Z", ".dump"), write)
    # -> folder/manual-20261012-181500Z.dump, or ...Z-2.dump if that name was taken, or ...Z-3.dump, and so on

**Promise 1: a reader never sees half a file.** The bytes are written under a *hidden temporary name* in the same
folder (``.manual-20261012-181500Z.dump.<random>.tmp``). The real name is given to the file only when it is
complete. A person (or the admin screen's list of backups) who looks at the folder meanwhile sees either no file or
the whole one. The temporary name starts with a dot so that a listing skips it, and it is in the same folder
because giving a name to a file only works inside one file system.

**Promise 2: nothing is ever overwritten.** The training study names the exact export file it read, and a backup is
the only copy of the expert's work that exists when something has gone wrong: neither may be replaced by a newer
file that happens to have the same name (two exports in the same second, say). The caller offers the names it would
accept, in order, and the file takes the first that is free. "Free" is decided by the operating system in the same
step that takes the name, never by looking first and using it afterwards: between a look and a use another writer (the
button and the command, two clicks) could take the same name.

How the name is given
---------------------

A file on a Unix system is two things: its content, and one or more *names* (entries in folders) that lead to it. A
*hard link* adds one more name to a content that already exists. ``os.link(temporary, final)`` does exactly that, in a
single step of the operating system, and it fails with ``FileExistsError`` when ``final`` exists. That is everything
the two promises ask for::

    os.link(".x.tmp", "x.dump")     # "x.dump" now leads to the finished content; it cannot have been seen half-written
    os.unlink(".x.tmp")             # the temporary name is no longer needed; the content stays under "x.dump"

so the file is *complete at birth*: there is no moment at which ``x.dump`` exists and is not whole.

Some file systems refuse hard links (a folder shared with a virtual machine, a USB stick, some network drives): the
link fails with ``EPERM``, ``EXDEV`` or ``ENOTSUP`` (``EOPNOTSUPP``, the same number on Linux, another on macOS). Only
there, the name is *claimed* instead: it is created empty with the flag that fails if it exists (``O_EXCL``), and the
finished file is renamed over it with ``os.replace``, which is also one step. This is just as safe against two writers,
but it has a flaw that the link does not: **for the length of that rename, the name exists and is empty.** A reader that
finds an empty file with the name of an export or a backup has met that moment; the file is whole a moment later (and
after a crash right there, it stays empty, and the export or the backup has to be made again). Any other failure of the
link (``EACCES``, ``ENOSPC``, ``EIO``: the folder cannot be written, the disk is full) is not a reason to try the
claim, which would fail the same way: it goes up as it is.

Other decisions
---------------

* **The temporary file is created before the writer runs.** A folder that cannot be written is found out here, in the
  operating system's own words, instead of in the words of a program the writer starts (``pg_dump`` would say
  ``could not open output file "/app/backups/.x.tmp"``, with a path of the container). The writer is handed a
  path that exists, empty, and fills it: ``Path.write_bytes`` does, and so does ``pg_dump --file=``.
* **The mode is 644** (readable by everyone, whatever the umask leaves of it), not the 600 that a private temporary
  file usually has: the server runs as one user in its container and the person who reads the files is another, the
  one who owns the folder on the host.
* **Nothing is forced to the disk (no ``fsync``) here.** An export can be made again from the database. A backup is
  written by ``pg_dump``, which syncs its own output file before it exits.
* **Whatever fails, the temporary name and any claimed name are removed**, also for Ctrl+C, so a failed write leaves
  the folder as it was.
* **A writer that dies leaves its temporary file, and the next write sweeps it away.** `docker compose stop` sends
  SIGTERM and, ten seconds later, SIGKILL; a power cut sends nothing. A backup being written then leaves a hidden file
  as big as the database, which nothing would ever remove, and the folder is a place nobody looks into (the file
  is hidden). So every write first removes the temporary files of the folder that are older than an hour
  (``STALE_AFTER``): no write takes an hour (a dump is stopped after thirty minutes), so such a file belongs to a
  writer that is gone. Only files with the shape of the names this module makes (``.<name>.<32 hex digits>.tmp``)
  are touched.
"""

import errno
import os
import re
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from itertools import chain, count
from pathlib import Path

# The mode of a new file: readable by everyone (the umask of the process still takes its share away).
FILE_MODE = 0o644

# A temporary file older than this, in seconds, was left by a writer that died (see "A writer that dies" above).
STALE_AFTER = 3600.0

# The name of a temporary file as ``write_then_publish`` makes it: ``.<first name>.<uuid4 hex>.tmp``.
_TEMPORARY = re.compile(r"\..+\.[0-9a-f]{32}\.tmp")

# The errors that mean "this file system makes no hard links", as opposed to "this write failed". ENOTSUP and
# EOPNOTSUPP are the same number on Linux and two numbers on macOS; the set holds one or two values accordingly.
_NO_HARD_LINKS = frozenset({errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP})


def numbered_names(stem: str, suffix: str) -> Iterator[str]:
    """The names a file may take: ``stem + suffix``, then ``stem-2 + suffix``, ``stem-3 + suffix`` and so on, without end.

    A name that is taken gets ``-2``, ``-3``... appended before the extension (the rule of spec 8.1 and 8.2)::

        numbered_names("x-coco-20261012-153000Z", ".json")
        # "x-coco-20261012-153000Z.json", "x-coco-20261012-153000Z-2.json", "x-coco-20261012-153000Z-3.json", ...
    """
    yield f"{stem}{suffix}"
    for number in count(2):
        yield f"{stem}-{number}{suffix}"


def write_then_publish(folder: Path, names: Iterable[str], write: Callable[[Path], None]) -> Path:
    """Write a file in ``folder`` and give it the first of ``names`` that is free; return its path.

    ``write(temporary)`` is called once, with the path of a hidden temporary file in ``folder`` that exists and is
    empty, and must put the whole content into it (``temporary.write_bytes(data)``, or a program that writes to the
    path it is given). Then the file is published under the first free name of ``names`` (the module docstring says
    how). ``names`` may be endless (``numbered_names``) or a single name: the writer runs once, whatever the number of
    names that are taken.

    The folder, with its parents, is made if it is not there. Raises ``FileExistsError`` when every name offered is
    taken (the file was written, and is thrown away), ``ValueError`` when no name is offered, and whatever ``OSError``
    the disk gives (a folder that cannot be written is a ``PermissionError``; a full disk is ``ENOSPC``) or the writer
    raises. Whatever happens, nothing is left in the folder but what was there before, and an existing file is never
    changed.
    """
    folder = Path(folder)
    candidates = iter(names)
    try:
        first = next(candidates)
    except StopIteration:
        raise ValueError("there is no name to give the file: `names` is empty") from None

    folder.mkdir(parents=True, exist_ok=True)
    _sweep_leftovers(folder)
    temporary = folder / f".{first}.{uuid.uuid4().hex}.tmp"
    try:
        os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE))
        write(temporary)
        taken: FileExistsError | None = None
        for name in chain([first], candidates):
            try:
                _publish(temporary, folder / name)
            except FileExistsError as error:
                taken = error                       # not this one: the next name
                continue
            return folder / name
        raise taken                                 # every name was taken (the loop ran at least once)
    finally:
        # After a link the temporary name is not needed any more (the content stays under the real one); after a
        # rename it is gone already; after a failure it is the half-made file. Removing it is right in all three.
        _remove(temporary)


def _sweep_leftovers(folder: Path) -> None:
    """Remove the temporary files of ``folder`` that a writer that died left behind (older than ``STALE_AFTER``).

    It is a courtesy and never an error: a folder or a file it cannot look at is left alone, and the write that
    follows says what is wrong with the folder, if anything is.
    """
    too_old = time.time() - STALE_AFTER
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if _TEMPORARY.fullmatch(entry.name) and entry.is_file(follow_symlinks=False):
                    if entry.stat(follow_symlinks=False).st_mtime < too_old:
                        _remove(Path(entry.path))
    except OSError:
        pass


def _publish(temporary: Path, final: Path) -> None:
    """Give the finished ``temporary`` file the name ``final``, or raise ``FileExistsError`` if ``final`` exists.

    First by a hard link (whole at birth). Where the file system says it makes none, by claiming the name and
    renaming the file over it. Any other error goes up.
    """
    try:
        os.link(temporary, final)                   # atomic; FileExistsError if ``final`` exists
    except OSError as error:
        if error.errno not in _NO_HARD_LINKS:
            raise                                   # FileExistsError among them: the name is taken, or the disk said no
        _claim_then_replace(temporary, final)


def _claim_then_replace(temporary: Path, final: Path) -> None:
    """The way for file systems without hard links: create ``final`` empty (``O_EXCL``), then rename over it."""
    os.close(os.open(final, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE))       # FileExistsError if taken
    try:
        os.replace(temporary, final)
    except BaseException:
        _remove(final)                              # the name we claimed and did not use
        raise


def _remove(path: Path) -> None:
    """Remove a file we made if it is there; say nothing if we cannot. It is cleaning up after a failure, and the
    failure that made us clean is the one to report."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass

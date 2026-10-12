"""Backup: a zip with everything that cannot be made again, to keep somewhere else.

``backup_project`` writes ``<project>/backups/<YYYYmmdd-HHMMSS>.zip``. It is meant to be run
often (once a day is a good habit) and its zips copied to another disk, because the annotations
exist nowhere else. The zip holds the three things that the expert's work is made of::

    annotations.sqlite       the database: labels, annotations, their whole history, box verdicts
    instance_masks/          every mask file, of every version of every annotation
    project.yaml             the project's settings

and leaves out what the program makes again by itself: the display images in ``state/cache/``,
earlier backups, and the exports (``python -m annotator export`` writes those afresh from this).

**To restore**, make a new project folder, unzip ``project.yaml`` into it, and unzip
``annotations.sqlite`` and ``instance_masks/`` into its ``state/`` folder. Image files are not in
the backup (they are the data the project reads, not something the program writes), so
``images_dir`` must still be there.

**Why the database is not simply copied.** The database runs in WAL mode (see ``annotator.db``):
the latest saves sit in a side file, ``annotations.sqlite-wal``, until SQLite moves them into the
main file at its own pace. Copying ``annotations.sqlite`` as a plain file, or zipping it, would
lose them (a young database would even lose its tables: the copy opens as an empty file).
SQLite's own ``Connection.backup`` copies a consistent snapshot of the database as it is now,
saves still in the side file included, even while the server is writing. It copies into a
*database* file, so the copy is made in a temporary file next to the zip, zipped, and removed.
The copy is switched from WAL mode to the plain ``DELETE`` mode before it is zipped, so that it
is one self-contained file that opens anywhere, also from a place that cannot be written to.

**Why the database goes first.** A mask file is written before the save that points to it is
committed, and is never changed or removed afterwards. So every file that the database copy
points to exists by the time the copy is finished, and the masks listed *after* it include all
of them (and maybe a few more, from saves that came in meanwhile, which does no harm). Listing
the masks first could miss a file that a save, committed in the meantime, points to.

**The zip itself** is written under a temporary name and renamed when complete (``os.replace``),
so a backup folder never holds a half-written zip. Its name is the Mac's clock, local time,
because people pick a backup by looking at the wall clock (the database itself stores UTC). A
backup never replaces an earlier one: in the unlikely case that the name is taken (two backups
within the same second) ``-2``, ``-3`` and so on is added.

**Automatic backups.** A daily backup by hand is easy to forget, and the expert's work is
irreplaceable, so ``serve`` also makes one each time it starts: ``auto_backup`` writes
``auto-<YYYYmmdd-HHMMSS>.zip`` next to the others and then deletes the oldest automatic ones
beyond the newest ``AUTO_KEEP`` (10). Only zips named like that are ever deleted: a backup made
with the ``backup`` command is kept for good. ``last_backup`` says when the newest backup of
either kind was made, which the start-up banner shows.
"""

import os
import re
import sqlite3
import tempfile
import uuid
import zipfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

from annotator.annotations import MASK_FOLDER
from annotator.db import DB_FILE, open_db
from annotator.project import PROJECT_FILE, ProjectConfig

# Where the zips go, inside the project folder.
BACKUP_FOLDER = "backups"

# The start of the name of an automatic backup, and how many of them are kept.
AUTO_PREFIX = "auto-"
AUTO_KEEP = 10

# The name of a backup zip: "auto-" for an automatic one, the time it was made, and "-2", "-3"...
# for the second, third... zip of the same second.
_ZIP_NAME = re.compile(r"(?P<auto>auto-)?(?P<stamp>\d{8}-\d{6})(?:-(?P<number>\d+))?\.zip")
_STAMP = "%Y%m%d-%H%M%S"


def backup_project(cfg: ProjectConfig, prefix: str = "") -> Path:
    """Write a backup zip of the project and return its path.

    The zip is ``<project>/backups/<prefix><YYYYmmdd-HHMMSS>.zip`` and holds
    ``annotations.sqlite``, ``instance_masks/`` and ``project.yaml``; see the top of this module.
    ``prefix`` is ``"auto-"`` for an automatic backup (``auto_backup``) and nothing for one made by
    hand. A project that has never been opened has no database yet, so an empty one is made (as
    opening it would). Raises ``FileNotFoundError`` if ``project.yaml`` is missing. Nothing but the
    finished zip is left in the backups folder, whether the backup works or not.
    """
    folder = cfg.dir / BACKUP_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    final = _unused_name(folder, prefix + _now().strftime(_STAMP))
    unfinished = final.with_name(f".{final.name}.{uuid.uuid4().hex}.tmp")
    try:
        # The scratch folder holds the database copy and goes away with it, whatever happens.
        with tempfile.TemporaryDirectory(dir=folder, prefix=".database-") as scratch:
            database_copy = Path(scratch) / DB_FILE
            _copy_database(cfg, database_copy)          # first: see "Why the database goes first"
            with zipfile.ZipFile(unfinished, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.write(database_copy, DB_FILE)
                _add_masks(archive, cfg)
                archive.write(cfg.dir / PROJECT_FILE, PROJECT_FILE)
        os.replace(unfinished, final)
    except BaseException:
        unfinished.unlink(missing_ok=True)
        raise
    return final


def auto_backup(cfg: ProjectConfig, keep: int = AUTO_KEEP) -> Path:
    """Make the automatic backup of a project that ``serve`` makes at each start; return its path.

    It is ``backup_project`` with the name ``auto-<YYYYmmdd-HHMMSS>.zip``. Then the automatic
    backups beyond the newest ``keep`` are deleted, the oldest first, so that starting the server
    every day does not fill the disk. No other zip is ever deleted, nor anything that is not named
    exactly like an automatic backup. Raises what ``backup_project`` raises (the old zips are
    then left alone), and ``OSError`` if an old one cannot be deleted.
    """
    made = backup_project(cfg, prefix=AUTO_PREFIX)
    automatic = sorted((_order(match), path) for path, match in _backup_zips(cfg.dir)
                       if match["auto"])
    for _, old in automatic[:max(0, len(automatic) - keep)]:     # oldest first
        old.unlink(missing_ok=True)
    return made


def last_backup(project_dir: Path) -> datetime | None:
    """When the newest backup of the project in ``project_dir`` was made, or ``None`` if none was.

    Every backup zip counts, automatic or made by hand; the time is the one in its name, which is
    when it was made (the Mac's clock). A file whose name is not a backup's is not looked at.
    """
    found = [match for _, match in _backup_zips(project_dir)]
    if not found:
        return None
    return datetime.strptime(max(found, key=_order)["stamp"], _STAMP)


def _backup_zips(project_dir: Path) -> list[tuple[Path, re.Match]]:
    """The backup zips of a project, as ``(path, the match of its name)``: none without the folder."""
    folder = Path(project_dir) / BACKUP_FOLDER
    if not folder.is_dir():
        return []
    return [(path, match) for path in folder.iterdir()
            if (match := _ZIP_NAME.fullmatch(path.name))]


def _order(match: re.Match) -> tuple[str, int]:
    """Where a zip comes in time: its time, then its number in that second (none counts as 1)."""
    return match["stamp"], int(match["number"] or 1)


def _now() -> datetime:
    """The current local time (a function of its own so that tests can set the clock)."""
    return datetime.now()


def _unused_name(folder: Path, stamp: str) -> Path:
    """``<folder>/<stamp>.zip``, or ``<stamp>-2.zip``, ``<stamp>-3.zip`` ... if that is taken."""
    candidate = folder / f"{stamp}.zip"
    number = 2
    while candidate.exists():
        candidate = folder / f"{stamp}-{number}.zip"
        number += 1
    return candidate


def _copy_database(cfg: ProjectConfig, target: Path) -> None:
    """Copy the project's database into the new file ``target``, as one plain file.

    ``Connection.backup`` copies every page in one step, which is one consistent snapshot, with
    the saves that are still in the write-ahead log. The copy comes out in WAL mode too (that
    is recorded in the file); switching it to ``DELETE`` folds it into a single file.
    """
    with closing(open_db(cfg)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
        copy.execute("PRAGMA journal_mode = DELETE")


def _add_masks(archive: zipfile.ZipFile, cfg: ProjectConfig) -> None:
    """Add every mask file to the zip, as ``instance_masks/<name>``.

    The server may be saving while this runs, which leaves two kinds of file that are not worth
    keeping, and both may be gone by the time they would be added. The temporary files that
    ``annotator.images.save_png_atomic`` makes while it writes have names that end in ``.tmp``
    and are skipped. A mask written by a save that then fails is removed again (see
    ``annotator.annotations``); no saved annotation points to it, so if it vanishes after the
    folder was listed it is skipped too.
    """
    masks = cfg.state_dir / MASK_FOLDER
    if not masks.is_dir():
        return
    for path in sorted(masks.iterdir()):
        if path.suffix == ".tmp" or not path.is_file():
            continue
        try:
            archive.write(path, f"{MASK_FOLDER}/{path.name}")
        except FileNotFoundError:
            continue

"""The project's database: one SQLite file per project, and the tables inside it.

Everything the annotator remembers about a project, apart from the mask images and the
project's settings, is kept in one SQLite file::

    annotator/projects/CariesXrays/state/annotations.sqlite

SQLite suits this program. The database is a single file that Python opens without installing
or starting anything, it copes with the several requests the server handles at the same time,
and a project can be moved by copying files. Every project has its own file, which is what
keeps the labels and annotations of one project out of sight of another.

The file holds six tables::

    labels               the project's label list. A label's number is also its pixel value in
                         the exported masks; ``norm_name`` is its name in a form that makes
                         "Cárie" and "carie" the same name (see annotator.labels).
    images               one row per image: its place in the queue, its status (todo,
                         in_progress, done or skipped), who worked on it and for how long.
    annotations          one row per annotation, holding its *current* state: label, flags,
                         the file with its mask, and ``version``, how many times it was saved.
                         ``deleted`` marks a soft delete: the row stays. ``client_uuid`` is
                         unique, so an upload the iPad repeats cannot be saved twice.
    annotation_versions  every version ever saved of every annotation (the history), so that
                         nothing the expert did is lost.
    box_links            which reference boxes an annotation covers (many to many).
    box_decisions        the expert's verdicts on reference boxes ("wrong box" or "cleared");
                         the latest verdict on a box is the one that counts.

``open_db`` opens a project's database and, the first time, creates the ``state/`` folder, the
file and the tables. The tables are made with ``CREATE TABLE IF NOT EXISTS``, so opening an
existing database applies the schema again and leaves its data alone. That also means a table
that already exists is never altered: if a column is added to ``SCHEMA`` later, the databases
that exist already must be changed by hand.

Three things are set on every connection:

* ``journal_mode=WAL``. By default a writer locks the whole file and everyone else waits. In
  WAL mode ("write-ahead log") changes go to a side file first, so readers and the writer do
  not hold each other up; the iPad can send a heartbeat while a mask is being saved. While
  the server runs, that side file sits next to the database, so a backup must not just copy
  ``annotations.sqlite``: SQLite's own ``Connection.backup`` makes a consistent copy.
* ``foreign_keys=ON``. SQLite accepts the ``REFERENCES`` clauses of the schema but does not
  enforce them unless this is switched on, once for each connection. With it, a row cannot
  point to an image or a label that does not exist.
* ``row_factory=sqlite3.Row``. Rows can be read by column name, ``row["name"]``, which is
  clearer than ``row[1]``, and still behave like tuples.

A connection can only be used by the thread that opened it (Python's ``sqlite3`` checks). Code
that runs on several threads opens a connection where it needs one and closes it when done.

Every time stored in the database (``created_at``, ``updated_at``, ``opened_at``, ``done_at``,
``skipped_at``, ``saved_at``, ``decided_at``) is written by ``utc_now``, in one single form. The
database compares times as text, in ``ORDER BY`` and ``MAX``, and that gives the right answer
only if every time has the same form.

The modules that write (``annotator.labels``, ``annotator.images``, ``annotator.annotations`` and
``annotator.boxes``) run their changes inside ``write_transaction``, so that the rule about
locking lives in this one place: see its docstring.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

from annotator.project import ProjectConfig

DB_FILE = "annotations.sqlite"

SCHEMA = """
-- The project's label list.
CREATE TABLE IF NOT EXISTS labels(label_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, norm_name TEXT NOT NULL UNIQUE,
  color TEXT NOT NULL, created_by TEXT, created_at TEXT NOT NULL, renamed_from TEXT NOT NULL DEFAULT '[]');

-- One row per image of the queue.
CREATE TABLE IF NOT EXISTS images(image_id TEXT PRIMARY KEY, file_name TEXT NOT NULL, queue_group TEXT NOT NULL, queue_rank INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'todo' CHECK(status IN ('todo','in_progress','done','skipped')), annotator TEXT,
  opened_at TEXT, done_at TEXT, skipped_at TEXT, active_seconds REAL NOT NULL DEFAULT 0);

-- One row per annotation: its current state.
CREATE TABLE IF NOT EXISTS annotations(annotation_id INTEGER PRIMARY KEY AUTOINCREMENT, client_uuid TEXT UNIQUE,
  image_id TEXT NOT NULL REFERENCES images, label_id INTEGER NOT NULL REFERENCES labels, annotator TEXT, source TEXT,
  unsure INTEGER NOT NULL DEFAULT 0, deleted INTEGER NOT NULL DEFAULT 0, links_manual INTEGER NOT NULL DEFAULT 0,
  mask_path TEXT NOT NULL, x0 INTEGER, y0 INTEGER, x1 INTEGER, y1 INTEGER, area INTEGER NOT NULL,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, active_seconds REAL NOT NULL DEFAULT 0,
  stroke_count INTEGER NOT NULL DEFAULT 0, version INTEGER NOT NULL);

-- The history: one row per saved version of an annotation.
CREATE TABLE IF NOT EXISTS annotation_versions(annotation_id INTEGER NOT NULL REFERENCES annotations, version INTEGER NOT NULL,
  label_id INTEGER NOT NULL, unsure INTEGER NOT NULL, deleted INTEGER NOT NULL, mask_path TEXT NOT NULL,
  x0 INTEGER, y0 INTEGER, x1 INTEGER, y1 INTEGER, area INTEGER NOT NULL, linked_boxes TEXT NOT NULL,
  annotator TEXT, saved_at TEXT NOT NULL, active_seconds REAL NOT NULL, stroke_count INTEGER NOT NULL,
  PRIMARY KEY(annotation_id, version));

-- Which reference boxes an annotation covers.
CREATE TABLE IF NOT EXISTS box_links(box_id TEXT NOT NULL, annotation_id INTEGER NOT NULL REFERENCES annotations,
  PRIMARY KEY(box_id, annotation_id));

-- The expert's verdicts on reference boxes.
CREATE TABLE IF NOT EXISTS box_decisions(row_id INTEGER PRIMARY KEY AUTOINCREMENT, box_id TEXT NOT NULL, image_id TEXT NOT NULL,
  annotator TEXT, decision TEXT NOT NULL CHECK(decision IN ('wrong_box','cleared')), reason TEXT, decided_at TEXT NOT NULL);
"""


def open_db(cfg: ProjectConfig) -> sqlite3.Connection:
    """Open the project's database and return a new connection to it.

    Creates ``<project>/state/`` and ``annotations.sqlite`` if they do not exist, sets
    ``journal_mode=WAL``, ``foreign_keys=ON`` and ``row_factory=sqlite3.Row`` on the
    connection, and applies ``SCHEMA`` (which is harmless on a database that already has the
    tables). It can be called as often as needed; every call returns a connection of its own,
    and the caller closes it.
    """
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(cfg.state_dir / DB_FILE)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """Run a block that looks and then writes as one transaction that holds the write lock.

    Use it as ``with write_transaction(conn): ...``. It is for code that first looks at the
    tables and then writes on what it saw: ``create_label`` looks at the existing labels (is the
    name taken? are there too many?) and ``sync_images`` looks at the registered images, and
    both then write. If two requests did that at the same moment, both would look, both would
    see the same thing, and the second would write on a picture that the first has just made
    out of date; for a label it would fail on the database's UNIQUE rule. ``BEGIN IMMEDIATE``
    takes the write lock *before* the first look: the second request waits (up to the
    connection's timeout) until the first has committed, and then looks at what the first wrote.

    The transaction is committed when the block ends and undone if the block raises, which also
    lets go of the lock. That matters even for a block that writes nothing: an ``UPDATE`` that
    finds no row still opens a transaction, and that holds the lock until it ends.

    **If the caller already has a transaction open** (``conn.in_transaction``), the block takes
    part in it instead. It takes no lock of its own, and it neither commits nor undoes anything,
    not even when it raises: that is left to the caller, and what the block wrote stays pending
    in the caller's transaction. It also means that the guarantee above only holds if the caller
    took the write lock when it began its transaction, by writing or with ``BEGIN IMMEDIATE``.
    """
    if conn.in_transaction:
        yield
        return
    conn.execute("BEGIN IMMEDIATE")
    with conn:  # commits when the block ends, rolls back if it raises
        yield


def utc_now() -> str:
    """The current time as UTC text, like ``2026-10-11T14:03:22.123+00:00``.

    This is the single timestamp format for the whole database: every column that holds a
    time is written with this function and no other. The text has a fixed length, always in UTC
    (``+00:00``), with the milliseconds always there, and the most significant part first.
    Comparing two such texts as text, which is what ``ORDER BY``, ``MAX`` and ``<`` do, then
    puts them in time order. A time written in any other form (another offset, no milliseconds,
    a different separator) would be put in the wrong place by those comparisons without any
    error being raised.
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

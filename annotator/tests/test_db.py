"""Tests for annotator.db: opening a project's database, and the schema inside it.

``open_db`` is called here the way the server calls it: with the project's configuration and
nothing else. The checks cover the file it creates, the settings it puts on the connection and
the six tables. The schema is shared by the image queue, the annotations, the export and the
labels, so a slip in a column name or a default would only show up much later, in another module.
The last two groups check ``write_transaction``, the helper every writer uses to run its changes as
one transaction, and ``utc_now``, the one function that writes the database's timestamps.

Rows are written with plain SQL on purpose: these tests must not depend on the modules that
come after this one.
"""

import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest

from annotator.db import DB_FILE, open_db, utc_now, write_transaction

# The columns of every table, in order. This is the schema written a second time, by hand, so
# that a slip in either copy is noticed.
COLUMNS = {
    "labels": ["label_id", "name", "norm_name", "color", "created_by", "created_at",
               "renamed_from"],
    "images": ["image_id", "file_name", "queue_group", "queue_rank", "status", "annotator",
               "opened_at", "done_at", "skipped_at", "active_seconds"],
    "annotations": ["annotation_id", "client_uuid", "image_id", "label_id", "annotator",
                    "source", "unsure", "deleted", "links_manual", "mask_path", "x0", "y0",
                    "x1", "y1", "area", "created_at", "updated_at", "active_seconds",
                    "stroke_count", "version"],
    "annotation_versions": ["annotation_id", "version", "label_id", "unsure", "deleted",
                            "mask_path", "x0", "y0", "x1", "y1", "area", "linked_boxes",
                            "annotator", "saved_at", "active_seconds", "stroke_count"],
    "box_links": ["box_id", "annotation_id"],
    "box_decisions": ["row_id", "box_id", "image_id", "annotator", "decision", "reason",
                      "decided_at"],
}


def add_image(conn, image_id="img_a"):
    """Insert an image row with only the columns that have no default."""
    conn.execute("INSERT INTO images(image_id, file_name, queue_group, queue_rank) "
                 "VALUES (?, ?, 'test', 0)", (image_id, f"{image_id}.png"))


def add_label(conn, name="Cárie", norm_name="carie"):
    """Insert a label row with only the columns that have no default; return its label_id."""
    cursor = conn.execute("INSERT INTO labels(name, norm_name, color, created_at) "
                          "VALUES (?, ?, '#e6194b', '2026-10-11T09:00:00')", (name, norm_name))
    return cursor.lastrowid


def add_annotation(conn, image_id, label_id, client_uuid=None):
    """Insert an annotation row with only the columns that have no default."""
    conn.execute("INSERT INTO annotations(client_uuid, image_id, label_id, mask_path, area, "
                 "created_at, updated_at, version) VALUES (?, ?, ?, '1_v1.png', 5, 't', 't', 1)",
                 (client_uuid, image_id, label_id))


# --------------------------------------------------------------------------- the file


def test_open_db_creates_the_state_folder_and_the_database_file(tiny_project):
    assert not tiny_project.state_dir.exists()  # a new project has no state yet
    open_db(tiny_project).close()
    assert DB_FILE == "annotations.sqlite"
    assert (tiny_project.state_dir / DB_FILE).is_file()


def test_open_db_works_when_the_state_folder_already_exists(tiny_project):
    tiny_project.state_dir.mkdir()
    open_db(tiny_project).close()
    assert (tiny_project.state_dir / DB_FILE).is_file()


def test_connection_settings(conn):
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.row_factory is sqlite3.Row


def test_every_connection_gets_the_settings(tiny_project, conn):
    # foreign_keys is a per-connection switch, so it must be turned on each time, not once.
    second = open_db(tiny_project)
    try:
        assert second.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        second.close()


def test_opening_again_keeps_the_data(tiny_project):
    first = open_db(tiny_project)
    add_label(first)
    first.commit()
    first.close()

    second = open_db(tiny_project)  # applies the schema again: it must leave the rows alone
    try:
        assert [row["name"] for row in second.execute("SELECT name FROM labels")] == ["Cárie"]
    finally:
        second.close()


# --------------------------------------------------------------------------- the schema


def test_the_six_tables_exist_with_their_columns(conn):
    tables = [row["name"] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    assert sorted(tables) == sorted(COLUMNS)
    for table, expected in COLUMNS.items():
        found = [column["name"] for column in conn.execute(f"PRAGMA table_info({table})")]
        assert found == expected, table


def test_defaults_that_the_other_modules_rely_on(conn):
    add_image(conn)
    label_id = add_label(conn)
    add_annotation(conn, "img_a", label_id)
    conn.execute("INSERT INTO box_decisions(box_id, image_id, decision, decided_at) "
                 "VALUES ('img_a_b00', 'img_a', 'wrong_box', 't')")

    image = conn.execute("SELECT * FROM images").fetchone()
    assert (image["status"], image["active_seconds"]) == ("todo", 0)
    assert image["annotator"] is None and image["done_at"] is None

    assert conn.execute("SELECT renamed_from FROM labels").fetchone()[0] == "[]"

    annotation = conn.execute("SELECT * FROM annotations").fetchone()
    assert (annotation["unsure"], annotation["deleted"], annotation["links_manual"]) == (0, 0, 0)
    assert (annotation["active_seconds"], annotation["stroke_count"]) == (0, 0)
    assert annotation["annotation_id"] == 1  # numbered from 1 by the database

    assert conn.execute("SELECT row_id FROM box_decisions").fetchone()[0] == 1


def test_foreign_keys_are_enforced(conn):
    add_image(conn)
    label_id = add_label(conn)
    with pytest.raises(sqlite3.IntegrityError):
        add_annotation(conn, "img_missing", label_id)
    with pytest.raises(sqlite3.IntegrityError):
        add_annotation(conn, "img_a", label_id + 1)
    add_annotation(conn, "img_a", label_id)  # the same row is fine when both exist
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO box_links(box_id, annotation_id) VALUES ('b', 99)")


def test_image_status_takes_one_of_four_values(conn):
    add_image(conn)
    for status in ("in_progress", "done", "skipped", "todo"):
        conn.execute("UPDATE images SET status = ?", (status,))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE images SET status = 'finished'")


def test_box_decision_is_wrong_box_or_cleared(conn):
    for decision in ("wrong_box", "cleared"):
        conn.execute("INSERT INTO box_decisions(box_id, image_id, decision, decided_at) "
                     "VALUES ('b', 'img_a', ?, 't')", (decision,))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO box_decisions(box_id, image_id, decision, decided_at) "
                     "VALUES ('b', 'img_a', 'maybe', 't')")


def test_a_client_uuid_can_be_saved_only_once(conn):
    # The iPad sends the same uuid again when it retries an upload; the database must refuse
    # the second copy. Annotations without a uuid (older ones) do not collide with each other.
    add_image(conn)
    label_id = add_label(conn)
    add_annotation(conn, "img_a", label_id, client_uuid="u-1")
    with pytest.raises(sqlite3.IntegrityError):
        add_annotation(conn, "img_a", label_id, client_uuid="u-1")
    add_annotation(conn, "img_a", label_id)
    add_annotation(conn, "img_a", label_id)
    assert conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 3


def test_a_label_name_can_be_saved_only_once_in_its_normalised_form(conn):
    add_label(conn, "Cárie", "carie")
    with pytest.raises(sqlite3.IntegrityError):
        add_label(conn, "carie", "carie")
    add_label(conn, "Cáries", "caries")


# --------------------------------------------------------------------------- transactions


def test_write_transaction_commits_when_the_block_ends(tiny_project, conn):
    with write_transaction(conn):
        add_image(conn)
    assert not conn.in_transaction
    second = open_db(tiny_project)  # a connection of its own sees only what was committed
    try:
        assert second.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1
    finally:
        second.close()


def test_write_transaction_undoes_the_block_if_it_raises(tiny_project, conn):
    with pytest.raises(RuntimeError, match="stop"):
        with write_transaction(conn):
            add_image(conn)
            raise RuntimeError("stop")
    assert not conn.in_transaction
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0

    second = open_db(tiny_project)  # and the write lock is free again
    try:
        second.execute("PRAGMA busy_timeout = 0")  # fail now instead of waiting for the lock
        add_image(second)
        second.commit()
    finally:
        second.close()


def test_write_transaction_takes_the_write_lock_before_the_block_does_anything(tiny_project,
                                                                               conn):
    # The block has not read or written anything yet, and no other connection can write already.
    # That is what lets a block look at the tables and then write on what it saw.
    with write_transaction(conn):
        second = open_db(tiny_project)
        try:
            second.execute("PRAGMA busy_timeout = 0")  # fail now instead of waiting for the lock
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                add_image(second)
        finally:
            second.close()


def test_write_transaction_leaves_a_callers_transaction_to_the_caller(conn):
    add_image(conn, "img_a")  # the caller has written a row and has not committed it
    assert conn.in_transaction
    with write_transaction(conn):
        add_image(conn, "img_b")
    with pytest.raises(RuntimeError, match="stop"):
        with write_transaction(conn):
            raise RuntimeError("stop")
    assert conn.in_transaction  # neither block committed anything, and neither undid anything
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 2

    conn.rollback()  # what happens to the caller's work is up to the caller
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0


# --------------------------------------------------------------------------- timestamps


def test_utc_now_is_utc_text_with_milliseconds():
    stamp = utc_now()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", stamp)
    moment = datetime.fromisoformat(stamp)
    assert moment.utcoffset() == timedelta(0)
    assert abs(datetime.now(timezone.utc) - moment) < timedelta(minutes=1)


def test_utc_now_text_sorts_in_time_order():
    # Every time in the database is compared as text (ORDER BY, MAX, <). That is only right
    # while all the texts have the same length and the same offset, which is what utc_now gives.
    earlier = utc_now()
    time.sleep(0.01)
    later = utc_now()
    assert earlier < later

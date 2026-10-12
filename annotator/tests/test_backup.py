"""Tests for annotator.backup: the zip with the database, the mask files and project.yaml.

A backup is only worth having if it can be read again, so most tests open the zip and look inside
it: the database with ``sqlite3``, the masks as bytes. The tiny project is used, with its three
images registered and one label, "L1".

The tests are grouped by what they check: what the zip contains, that the database inside is a
complete and plain copy (also of what the live database still keeps in its write-ahead log), the
file name, that a backup never leaves anything but the zip behind, and the automatic backups that
``serve`` makes when it starts (which ones are kept, and when the last backup was). The test that
the plan names is marked with a comment.
"""

import sqlite3
import zipfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from annotator import backup
from annotator.annotations import update_annotation
from annotator.backup import auto_backup, backup_project, last_backup
from annotator.images import sync_images
from annotator.labels import create_label


@pytest.fixture
def l1(tiny_project, conn):
    """The tiny project with its three images registered, and one label, "L1" (returned)."""
    sync_images(conn, tiny_project)
    return create_label(conn, "L1", "pai")


def names_in(zip_path) -> list[str]:
    """The names of the files in a zip, sorted."""
    with zipfile.ZipFile(zip_path) as archive:
        return sorted(archive.namelist())


def extract(zip_path, folder):
    """Unzip into ``folder`` (a new, empty folder) and return it."""
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(folder)
    return folder


# --------------------------------------------------------------------------- what is in the zip


# The plan's test.
def test_backup_zip_contains_readable_db(tiny_project, conn, l1, draw, tmp_path):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    draw(conn, tiny_project, l1, 100, 120, 120, 140)

    zip_path = backup_project(tiny_project)

    assert zip_path.parent == tiny_project.dir / "backups" and zip_path.suffix == ".zip"
    restored = extract(zip_path, tmp_path / "restored")
    with closing(sqlite3.connect(restored / "annotations.sqlite")) as database:
        assert database.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert database.execute("SELECT name FROM labels").fetchall() == [("L1",)]
        assert database.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 2
        assert database.execute("SELECT COUNT(*) FROM annotation_versions").fetchone()[0] == 2
        assert database.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 3
    for name in ("1_v1.png", "2_v1.png"):                       # the mask files are there
        assert (restored / "instance_masks" / name).read_bytes() == (
            tiny_project.state_dir / "instance_masks" / name).read_bytes()


def test_backup_has_exactly_the_database_the_masks_and_project_yaml(
        tiny_project, conn, l1, draw, png_of):
    first = draw(conn, tiny_project, l1, 50, 50, 90, 90)
    draw(conn, tiny_project, l1, 100, 120, 120, 140)
    update_annotation(conn, tiny_project, first["annotation_id"], 1, "pai",
                      mask_png=png_of(np.ones((5, 5), dtype=bool)), offset_xy=(10, 10))
    # Things that live in state/ but are not worth keeping: they can be made again.
    cache = tiny_project.state_dir / "cache" / "display"
    cache.mkdir(parents=True)
    (cache / "img_a.png").write_bytes(b"cached")
    (tiny_project.state_dir / "instance_masks" / "9_v1.png.abc123.tmp").write_bytes(b"half")

    zip_path = backup_project(tiny_project)

    # The old version of a drawing is kept too (1_v1), next to the new one (1_v2).
    assert names_in(zip_path) == [
        "annotations.sqlite", "instance_masks/1_v1.png", "instance_masks/1_v2.png",
        "instance_masks/2_v1.png", "project.yaml"]
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.read("project.yaml") == (tiny_project.dir / "project.yaml").read_bytes()
        assert archive.read("instance_masks/1_v1.png") == (
            tiny_project.state_dir / "instance_masks" / "1_v1.png").read_bytes()


def test_backup_of_a_project_that_was_never_used(tiny_project):
    zip_path = backup_project(tiny_project)       # no database yet, no masks

    assert names_in(zip_path) == ["annotations.sqlite", "project.yaml"]


def test_a_mask_file_that_vanishes_while_the_backup_runs_is_skipped(
        tiny_project, conn, l1, draw, monkeypatch):
    # A save that fails removes the mask file it has just written (see annotator.annotations).
    # The backup may have listed the folder just before, and the file is then gone when it comes
    # to add it. No saved annotation points to such a file, so the backup carries on without it.
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    draw(conn, tiny_project, l1, 100, 120, 120, 140)
    real_write = zipfile.ZipFile.write

    def write_unless_gone(archive, filename, *args, **kwargs):
        if Path(filename).name == "2_v1.png":
            raise FileNotFoundError(filename)
        return real_write(archive, filename, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "write", write_unless_gone)
    zip_path = backup_project(tiny_project)

    assert names_in(zip_path) == ["annotations.sqlite", "instance_masks/1_v1.png", "project.yaml"]


def test_backups_do_not_contain_earlier_backups(tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    backup_project(tiny_project)

    second = backup_project(tiny_project)

    assert not any(name.endswith(".zip") for name in names_in(second))


# --------------------------------------------------------------------------- the database copy


def test_backup_includes_changes_that_are_still_in_the_write_ahead_log(
        tiny_project, conn, l1, draw, tmp_path):
    # The database runs in WAL mode: a save goes to a side file first and reaches the main file
    # only at a checkpoint. Copying annotations.sqlite as a plain file would lose such saves,
    # and a backup that has lost the latest work is the worst kind. So the premise first: the
    # main file alone has not got the work.
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    plain_copy = tmp_path / "plain_copy.sqlite"
    plain_copy.write_bytes((tiny_project.state_dir / "annotations.sqlite").read_bytes())
    with closing(sqlite3.connect(plain_copy)) as database, pytest.raises(sqlite3.OperationalError):
        database.execute("SELECT COUNT(*) FROM annotations")

    zip_path = backup_project(tiny_project)

    restored = extract(zip_path, tmp_path / "restored")
    with closing(sqlite3.connect(restored / "annotations.sqlite")) as database:
        assert database.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1


def test_the_database_in_the_zip_is_one_plain_file(tiny_project, conn, l1, draw, tmp_path):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    restored = extract(backup_project(tiny_project), tmp_path / "restored")

    with closing(sqlite3.connect(restored / "annotations.sqlite")) as database:
        # Not in WAL mode: it can be opened from a read-only place without side files.
        assert database.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        database.execute("SELECT COUNT(*) FROM annotations").fetchone()
    assert sorted(path.name for path in restored.iterdir()) == [
        "annotations.sqlite", "instance_masks", "project.yaml"]


def test_the_backup_does_not_disturb_the_live_database(tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)

    backup_project(tiny_project)
    draw(conn, tiny_project, l1, 100, 120, 120, 140)       # the open connection still works

    assert conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 2
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


# --------------------------------------------------------------------------- the file name


def test_backup_name_is_the_time_as_year_month_day_hour_minute_second(
        tiny_project, monkeypatch):
    monkeypatch.setattr(backup, "_now", lambda: datetime(2026, 10, 11, 19, 30, 5))

    assert backup_project(tiny_project).name == "20261011-193005.zip"


def test_two_backups_in_the_same_second_both_survive(tiny_project, conn, l1, draw, monkeypatch):
    monkeypatch.setattr(backup, "_now", lambda: datetime(2026, 10, 11, 19, 30, 5))
    first = backup_project(tiny_project)
    first_bytes = first.read_bytes()
    draw(conn, tiny_project, l1, 50, 50, 90, 90)

    second = backup_project(tiny_project)

    assert (first.name, second.name) == ("20261011-193005.zip", "20261011-193005-2.zip")
    assert first.read_bytes() == first_bytes                   # the first one was not touched
    assert "instance_masks/1_v1.png" in names_in(second)


# --------------------------------------------------------------------------- nothing else is left


def test_a_backup_leaves_only_the_zip_in_the_backups_folder(tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)

    zip_path = backup_project(tiny_project)

    assert [path.name for path in (tiny_project.dir / "backups").iterdir()] == [zip_path.name]


def test_the_zip_gets_its_name_only_when_it_is_complete(
        tiny_project, conn, l1, draw, monkeypatch):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    zips_seen_while_writing = []
    real_write = zipfile.ZipFile.write

    def look_at_the_folder_then_write(archive, *args, **kwargs):
        zips_seen_while_writing.append(
            sorted(path.name for path in (tiny_project.dir / "backups").glob("*.zip")))
        return real_write(archive, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "write", look_at_the_folder_then_write)
    zip_path = backup_project(tiny_project)

    # While files were being added there was no zip under a name that looks like a backup.
    assert len(zips_seen_while_writing) == 3 and not any(zips_seen_while_writing)
    assert [path.name for path in (tiny_project.dir / "backups").glob("*.zip")] == [zip_path.name]


def test_a_failed_backup_leaves_nothing_behind(tiny_project, conn, l1, draw):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    (tiny_project.dir / "project.yaml").unlink()          # the last thing the backup adds

    with pytest.raises(FileNotFoundError):
        backup_project(tiny_project)

    assert list((tiny_project.dir / "backups").iterdir()) == []


# --------------------------------------------------------------------------- the automatic backups


def make_zips(folder, names):
    """Empty files with these names in ``folder`` (made if missing): stand-ins for earlier zips."""
    folder.mkdir(exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")


def test_an_automatic_backup_is_a_backup_whose_name_starts_with_auto(tiny_project, conn, l1, draw,
                                                                       monkeypatch):
    draw(conn, tiny_project, l1, 50, 50, 90, 90)
    monkeypatch.setattr(backup, "_now", lambda: datetime(2026, 10, 12, 8, 5, 9))

    made = auto_backup(tiny_project)

    assert made == tiny_project.dir / "backups" / "auto-20261012-080509.zip"
    assert names_in(made) == ["annotations.sqlite", "instance_masks/1_v1.png", "project.yaml"]


def test_the_newest_ten_automatic_backups_are_kept_and_no_other_zip_is_touched(tiny_project,
                                                                               monkeypatch):
    folder = tiny_project.dir / "backups"
    older = [f"auto-202610{day:02d}-120000.zip" for day in range(1, 13)]     # 12 earlier starts
    by_hand = ["20260901-090000.zip", "20261001-100000-2.zip"]               # python -m ... backup
    others = ["auto-before-the-move.zip", "notes.txt"]                       # not made by a start
    make_zips(folder, older + by_hand + others)
    monkeypatch.setattr(backup, "_now", lambda: datetime(2026, 10, 20, 8, 0, 0))

    made = auto_backup(tiny_project)

    assert sorted(path.name for path in folder.iterdir()) == sorted(
        [*older[3:], made.name, *by_hand, *others])                         # 9 + the new one
    assert len(list(folder.glob("auto-2*.zip"))) == 10


def test_of_two_automatic_backups_of_the_same_second_the_second_is_the_newer(tiny_project,
                                                                              monkeypatch):
    # "-2" is the second zip of a second (see _unused_name), so it is the one to keep.
    folder = tiny_project.dir / "backups"
    make_zips(folder, ["auto-20261001-120000.zip", "auto-20261001-120000-2.zip",
                       *(f"auto-202610{day:02d}-120000.zip" for day in range(2, 10))])
    monkeypatch.setattr(backup, "_now", lambda: datetime(2026, 10, 20, 8, 0, 0))

    auto_backup(tiny_project)

    assert not (folder / "auto-20261001-120000.zip").exists()
    assert (folder / "auto-20261001-120000-2.zip").exists()
    assert len(list(folder.glob("auto-*.zip"))) == 10


def test_the_last_backup_is_the_newest_zip_of_either_kind(tiny_project):
    assert last_backup(tiny_project.dir) is None                         # no backups folder yet
    make_zips(tiny_project.dir / "backups", [])
    assert last_backup(tiny_project.dir) is None                         # an empty one

    make_zips(tiny_project.dir / "backups", [
        "auto-20261010-080000.zip", "20261011-193005.zip", "20261011-193005-2.zip",
        "auto-20261009-235959.zip", "notes.txt", "my copy.zip"])

    assert last_backup(tiny_project.dir) == datetime(2026, 10, 11, 19, 30, 5)

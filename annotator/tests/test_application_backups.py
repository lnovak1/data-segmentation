"""Tests for annotator.application.backups: the use cases of the backups, over a fake runner and a real folder.

``Backups`` is the program's own part of a backup: the names of the files, how many are kept, what the admin screen
and the banner say about them, and the order of a restore. The copying itself (``pg_dump``, ``pg_restore``) and the
lock that tells a restore the server is running are the runner's; here the runner is ``FakeBackupRunner``
(``fakes.py``), which writes a few bytes where it is told and notes what it is asked. The backups folder is a real one
in ``tmp_path``, since what is checked is what ends up in it. What is checked:

* **The names.** UTC, with the kind in front, and a name that is taken is never used again: ``-2``, ``-3``...
* **Retention.** The newest 10 automatic backups are kept after each automatic backup, every other kind is kept
  for ever, and the backup just made is never the one that is thrown away, also when the clock has gone back and
  its name sorts among the oldest (the v1 residual that spec 8.2 says is gone).
* **The automatic backup cannot stop the server.** A failure is one warning and ``None``.
* **An empty database is not backed up automatically** (ruling R33). After ``docker compose down -v`` the stack starts with
  no project, and the good backups are in ``backups/``: an automatic backup of nothing, at every start, would push the good
  automatic ones out (only the newest ten are kept). So while the database holds no project at all, archived ones included,
  the automatic backup is skipped: nothing is dumped and nothing is pruned, and the log says so in one line. A manual
  backup and the safety backup of a restore are made whatever the database holds.
* **A restore.** It refuses while the server runs, takes only a file that is in the backups folder, makes the safety
  backup before it changes anything, and holds the server's lock all the way through.
* **A disk that says no.** A folder that cannot be written is ``BackupFailed`` with the system's words and no path,
  and nothing is left behind.

The real runner, the real lock and ``pg_dump`` are tested in ``test_infrastructure_pg_backup.py``, the routes in
``test_web_admin_backups.py`` and the commands in ``test_cli.py``.
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from annotator.application.backups import Backups
from annotator.application.errors import BackupFailed, ServerRunning, UnknownBackup

from fakes import FakeBackupRunner, FixedClock

# 18:15:00 UTC on 12 October 2026, the moment the examples of the spec use.
MOMENT = datetime(2026, 10, 12, 18, 15, 0, tzinfo=timezone.utc)
NAME = "manual-20261012-181500Z.dump"


@pytest.fixture
def folder(tmp_path) -> Path:
    """The backups folder. It is not made: the first backup makes it (the real one is a mounted folder that exists)."""
    return tmp_path / "backups"


@pytest.fixture
def runner() -> FakeBackupRunner:
    return FakeBackupRunner()


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(MOMENT)


@pytest.fixture
def backups(runner, folder, clock) -> Backups:
    return Backups(runner, folder, clock)


def touch(folder: Path, name: str, content: bytes = b"x") -> Path:
    """A file of the folder, made by hand (a backup of an earlier run, or something that is not one)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    return path


def names_in(folder: Path) -> list[str]:
    """Everything in the folder, hidden files included, sorted."""
    return sorted(path.name for path in folder.iterdir())


def warnings_in(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


# --------------------------------------------------------------------------- backup: the names


def test_names_are_utc_with_kind_prefix_and_never_collide(runner, folder):
    # 15:15 at three hours behind UTC is 18:15 UTC: the name says UTC, whatever the zone of the clock.
    in_sao_paulo = MOMENT.replace(hour=15).replace(tzinfo=timezone(timedelta(hours=-3))) + timedelta(microseconds=999999)
    backups = Backups(runner, folder, FixedClock(in_sao_paulo))

    files = [backups.backup()["file"], backups.backup()["file"], backups.backup("manual")["file"],
             backups.backup("auto")["file"], backups.backup("pre-restore")["file"], backups.backup("auto")["file"]]

    assert files == [
        "manual-20261012-181500Z.dump", "manual-20261012-181500Z-2.dump", "manual-20261012-181500Z-3.dump",
        "auto-20261012-181500Z.dump", "pre-restore-20261012-181500Z.dump", "auto-20261012-181500Z-2.dump"]
    assert names_in(folder) == sorted(files)                       # one file for each, and nothing else


def test_a_backup_is_answered_with_its_file_kind_time_and_size(backups, folder):
    made = backups.backup("manual")

    assert made == {"file": NAME, "kind": "manual", "created_at": "2026-10-12T18:15:00.000+00:00",
                    "bytes": len(FakeBackupRunner().content)}
    assert (folder / NAME).stat().st_size == made["bytes"]
    assert backups.list() == [made]                                 # the list says the same of the file


def test_a_backup_of_an_earlier_run_is_never_overwritten(backups, runner, folder):
    touch(folder, NAME, b"the backup of an earlier run")

    made = backups.backup("manual")

    assert made["file"] == "manual-20261012-181500Z-2.dump"
    assert (folder / NAME).read_bytes() == b"the backup of an earlier run"
    assert runner.events == ["dump manual-20261012-181500Z-2.dump"]        # a name that is taken costs no dump


def test_a_name_taken_between_the_look_and_the_write_goes_to_the_next_number(backups, runner, folder):
    # Two backups in the same second (a double click, or the button and the command): the name looked free to this
    # one, and the other took it before it was written. The runner says so (FileExistsError) and the next name is tried.
    taken = []

    def somebody_else_is_faster(target: Path) -> None:
        if not taken:
            taken.append(target)
            target.write_bytes(b"the other backup")

    runner.before_dump = somebody_else_is_faster

    made = backups.backup("manual")

    assert made["file"] == "manual-20261012-181500Z-2.dump"
    assert (folder / NAME).read_bytes() == b"the other backup"        # not overwritten
    assert runner.dumped == [folder / "manual-20261012-181500Z-2.dump"]


def test_a_kind_that_is_not_one_of_the_three_is_a_mistake_of_the_caller(backups, folder):
    with pytest.raises(ValueError, match="kind"):
        backups.backup("weekly")

    assert not folder.exists()


# --------------------------------------------------------------------------- backup: retention


def test_retention_keeps_ten_auto_backups_and_every_manual_one(backups, clock, folder):
    autos, others = [], []
    for number in range(12):
        clock.advance(60)
        autos.append(backups.backup("auto")["file"])
        if number % 4 == 0:                                         # a manual and a pre-restore, now and then
            others += [backups.backup("manual")["file"], backups.backup("pre-restore")["file"]]

    kept = names_in(folder)

    assert [name for name in kept if name.startswith("auto-")] == sorted(autos[2:])      # the two oldest are gone
    assert autos[0] not in kept and autos[1] not in kept
    assert sorted(name for name in kept if not name.startswith("auto-")) == sorted(others)   # all 6 are kept
    assert len(others) == 6 and len(autos[2:]) == 10


def test_nothing_is_pruned_by_a_backup_that_is_not_automatic(backups, folder):
    for number in range(12):
        touch(folder, f"auto-202610{number + 1:02d}-090000Z.dump")

    backups.backup("manual")
    backups.backup("pre-restore")

    assert len([name for name in names_in(folder) if name.startswith("auto-")]) == 12


def test_the_backup_just_made_is_never_pruned(backups, folder):
    # The clock has gone back (a wrong date, a machine that was restored): ten automatic backups already have names
    # later than the one this backup gets, so by name it is the eleventh. The v1 residual was to delete it.
    later = [f"auto-20271001-0900{number:02d}Z.dump" for number in range(10)]
    for name in later:
        touch(folder, name)

    made = backups.backup("auto")

    assert made["file"] == "auto-20261012-181500Z.dump"
    assert sorted(names_in(folder)) == sorted([*later, made["file"]])             # the new one stays, and so do the rest


def test_pruning_goes_on_with_the_others_when_the_new_backup_is_not_among_the_newest(backups, folder):
    later = [f"auto-20271001-0900{number:02d}Z.dump" for number in range(12)]
    for name in later:
        touch(folder, name)

    made = backups.backup("auto")

    # the newest 10 of the others, and the new one: the two oldest of the later names are thrown away
    assert names_in(folder) == sorted([*later[2:], made["file"]])


def test_retention_counts_same_second_backups_by_their_number_not_their_text(backups, folder):
    # "-10" sorts before "-9" as text and is made after it: the newest ten are decided by the moment and the number.
    stem = "auto-20261012-181500Z"
    for name in (f"{stem}.dump", *(f"{stem}-{number}.dump" for number in range(2, 13))):            # 12 of one second
        touch(folder, name)

    made = backups.backup("auto")                                  # the 13th of that second

    assert made["file"] == f"{stem}-13.dump"
    assert names_in(folder) == sorted(f"{stem}-{number}.dump" for number in range(4, 14))      # the newest ten: -4 to -13


def test_a_backup_that_cannot_prune_is_still_a_backup(backups, folder, monkeypatch, caplog):
    for number in range(11):
        touch(folder, f"auto-202610{number + 1:02d}-090000Z.dump")
    real_unlink = Path.unlink

    def refuse(self, *arguments, **keywords):
        if self.name.startswith("auto-"):
            raise PermissionError(13, "Permission denied", str(self))
        return real_unlink(self, *arguments, **keywords)

    monkeypatch.setattr(Path, "unlink", refuse)

    with caplog.at_level(logging.WARNING):
        made = backups.backup("auto")

    assert made["file"] == "auto-20261012-181500Z.dump" and (folder / made["file"]).is_file()
    assert len(warnings_in(caplog)) == 1 and "Permission denied" in warnings_in(caplog)[0]
    assert str(folder) not in warnings_in(caplog)[0]


# --------------------------------------------------------------------------- auto_backup


def test_auto_backup_makes_an_automatic_backup(backups, folder):
    made = backups.auto_backup()

    assert made is not None and made["kind"] == "auto" and made["file"] == "auto-20261012-181500Z.dump"
    assert names_in(folder) == [made["file"]]


@pytest.mark.parametrize("failure", [
    BackupFailed("the backup could not be made: pg_dump: error: connection to server failed"),
    RuntimeError("a bug, whatever it is"),
    RuntimeError("a bug\nthat says it\n  on several lines"),
], ids=["a backup that failed", "a bug", "a bug on several lines"])
def test_auto_backup_failure_is_a_warning_not_an_error(backups, runner, folder, caplog, failure):
    # The server starts all the same (spec 2.4, step 5): whatever goes wrong here is told, once, and that is all.
    runner.dump_failure = failure

    with caplog.at_level(logging.WARNING):
        made = backups.auto_backup()

    assert made is None
    [warning] = warnings_in(caplog)
    assert "\n" not in warning and " ".join(str(failure).split()).split(": ")[-1] in warning   # one line, and why
    assert not folder.exists() or names_in(folder) == []


def test_auto_backup_that_works_says_nothing(backups, caplog):
    with caplog.at_level(logging.WARNING):
        backups.auto_backup()

    assert warnings_in(caplog) == []


# --------------------------------------------------------------------------- an empty database is not backed up (R33)

SKIPPED = "the automatic backup was skipped because the database holds no project yet"


def test_auto_backup_is_skipped_while_the_database_holds_no_project_and_says_so_in_one_line(
        backups, runner, folder, caplog):
    runner.has_project = False

    with caplog.at_level(logging.WARNING):
        made = backups.auto_backup()

    assert made is None
    assert warnings_in(caplog) == [SKIPPED]                          # one plain line, which says why
    assert runner.events == [] and runner.dumped == []               # nothing was dumped
    assert not folder.exists()                                       # and nothing was made, not even the folder


def test_a_database_with_a_project_is_backed_up_automatically_as_before(backups, runner, folder, caplog):
    runner.has_project = True

    with caplog.at_level(logging.WARNING):
        made = backups.auto_backup()

    assert made["kind"] == "auto" and (folder / made["file"]).is_file()
    assert warnings_in(caplog) == []


def test_ten_automatic_starts_on_an_empty_database_leave_the_ten_good_backups_alone(backups, runner, clock, folder):
    # `docker compose down -v` and then the stack is started again and again (or a crash loop under
    # `restart: unless-stopped`): without the rule, the tenth start would have deleted every good automatic backup.
    good = []
    for _ in range(10):
        clock.advance(3600)
        good.append(backups.auto_backup()["file"])
    runner.has_project = False                                       # the empty database after `down -v`

    for _ in range(10):
        clock.advance(60)
        assert backups.auto_backup() is None

    assert names_in(folder) == sorted(good)                          # all ten, and nothing else


def test_the_backups_come_back_as_soon_as_the_database_holds_a_project_again(backups, runner, clock, folder):
    runner.has_project = False
    assert backups.auto_backup() is None
    runner.has_project = True                                        # the first project is made

    clock.advance(60)
    made = backups.auto_backup()

    assert made is not None and names_in(folder) == [made["file"]]


@pytest.mark.parametrize("kind", ["manual", "pre-restore"])
def test_a_backup_that_is_not_automatic_is_made_whatever_the_database_holds(backups, runner, folder, kind):
    # The rule is about the automatic backup at start. A person who presses Back up now, or a restore that saves what is
    # there first, asked for the file.
    runner.has_project = False

    made = backups.backup(kind)

    assert made["kind"] == kind and (folder / made["file"]).is_file()


def test_restore_still_makes_its_safety_backup_when_the_database_holds_no_project(backups, runner, folder):
    # After `down -v` the database is empty and the backup to restore is in the folder: the restore must go on.
    touch(folder, NAME)
    runner.has_project = False

    done = backups.restore(NAME)

    assert done["pre_restore"]["kind"] == "pre-restore" and runner.restored == [folder / NAME]


def test_auto_backup_that_cannot_tell_whether_there_is_a_project_is_a_warning_like_any_other_failure(
        backups, runner, folder, caplog):
    # A question that fails is a failure of the automatic backup: one warning, no exception, the server starts.
    runner.project_check_failure = OSError("the database does not answer")

    with caplog.at_level(logging.WARNING):
        made = backups.auto_backup()

    assert made is None
    [warning] = warnings_in(caplog)
    assert "the database does not answer" in warning and "\n" not in warning
    assert not folder.exists()


def test_a_skipped_automatic_backup_prunes_nothing_and_the_banner_still_has_the_last_backup(
        backups, runner, folder):
    for number in range(12):                                         # twelve good ones: two more than are kept
        touch(folder, f"auto-202610{number + 1:02d}-090000Z.dump")
    runner.has_project = False

    assert backups.auto_backup() is None

    assert len(names_in(folder)) == 12                               # nothing was pruned
    assert backups.last_backup() == "2026-10-12T09:00:00.000+00:00"  # and the newest existing one is still the last


# --------------------------------------------------------------------------- a disk that says no


def test_an_unwritable_backups_folder_is_backup_failed_and_leaves_nothing(backups, folder, unwritable, tmp_path):
    touch(folder, "manual-20261011-100000Z.dump")                    # an earlier backup is there
    unwritable(folder)

    with pytest.raises(BackupFailed) as caught:
        backups.backup("manual")

    assert "Permission denied" in str(caught.value)
    assert str(tmp_path) not in str(caught.value)                    # the system's words, never a path of this computer
    assert names_in(folder) == ["manual-20261011-100000Z.dump"]


def test_a_backups_folder_that_cannot_be_made_is_backup_failed_too(runner, clock, tmp_path, unwritable):
    parent = tmp_path / "mounted"
    parent.mkdir()
    unwritable(parent)
    backups = Backups(runner, parent / "backups", clock)

    with pytest.raises(BackupFailed, match="Permission denied") as caught:
        backups.backup("auto")

    assert str(tmp_path) not in str(caught.value) and names_in(parent) == []


def test_auto_backup_into_an_unwritable_folder_is_a_warning(backups, folder, unwritable, caplog):
    folder.mkdir()
    unwritable(folder)

    with caplog.at_level(logging.WARNING):
        assert backups.auto_backup() is None

    assert len(warnings_in(caplog)) == 1 and "Permission denied" in warnings_in(caplog)[0]


# --------------------------------------------------------------------------- list, last_backup, path


def test_the_list_is_newest_first_with_the_kind_of_the_prefix_and_the_time_and_size_of_each(backups, folder):
    touch(folder, "auto-20261012-090000Z.dump", b"1")
    touch(folder, "manual-20261012-100000Z.dump", b"22")
    touch(folder, "pre-restore-20261011-230000Z.dump", b"333")

    assert backups.list() == [
        {"file": "manual-20261012-100000Z.dump", "kind": "manual", "created_at": "2026-10-12T10:00:00.000+00:00",
         "bytes": 2},
        {"file": "auto-20261012-090000Z.dump", "kind": "auto", "created_at": "2026-10-12T09:00:00.000+00:00",
         "bytes": 1},
        {"file": "pre-restore-20261011-230000Z.dump", "kind": "pre-restore",
         "created_at": "2026-10-11T23:00:00.000+00:00", "bytes": 3},
    ]


def test_the_list_puts_a_later_number_of_the_same_second_first(backups, folder):
    for name in ("manual-20261012-100000Z.dump", "manual-20261012-100000Z-2.dump", "manual-20261012-100000Z-9.dump",
                 "manual-20261012-100000Z-10.dump"):
        touch(folder, name)

    assert [item["file"] for item in backups.list()] == [
        "manual-20261012-100000Z-10.dump", "manual-20261012-100000Z-9.dump", "manual-20261012-100000Z-2.dump",
        "manual-20261012-100000Z.dump"]


def test_the_list_has_only_the_backups_of_the_folder(backups, folder, tmp_path):
    touch(folder, "manual-20261012-100000Z.dump")
    touch(folder, ".manual-20261012-110000Z.dump.0123abcd.tmp")             # a backup being written
    touch(folder, "notes.txt")
    touch(folder, "manual-20261012-100000Z.dump.bak")
    touch(folder, "manual-2026-10-12.dump")
    touch(folder, "AUTO-20261012-100000Z.dump")
    touch(folder, "auto-20261012-100000Z.DUMP")
    touch(folder, "weekly-20261012-100000Z.dump")
    touch(folder, "manual-20261012-999999Z.dump")                            # the digits of a time that does not exist
    (folder / "manual-20261012-120000Z.dump").mkdir()                        # a folder
    elsewhere = touch(tmp_path, "elsewhere.dump")
    (folder / "manual-20261012-130000Z.dump").symlink_to(elsewhere)          # a link out

    assert [item["file"] for item in backups.list()] == ["manual-20261012-100000Z.dump"]


def test_the_list_of_a_folder_that_is_not_there_is_empty(backups):
    assert backups.list() == []


def test_a_folder_that_cannot_be_read_is_backup_failed_with_the_systems_words(backups, folder, unreadable, tmp_path):
    touch(folder, NAME)
    unreadable(folder)

    with pytest.raises(BackupFailed, match="Permission denied") as caught:
        backups.list()

    assert str(tmp_path) not in str(caught.value)


def test_last_backup_is_the_time_of_the_newest_backup_of_any_kind(backups, folder):
    assert backups.last_backup() is None                                    # no backup yet

    touch(folder, "auto-20261012-090000Z.dump")
    touch(folder, "pre-restore-20261012-100000Z.dump")
    touch(folder, "manual-20261011-100000Z.dump")

    assert backups.last_backup() == "2026-10-12T10:00:00.000+00:00"


def test_last_backup_is_nothing_to_tell_of_for_a_folder_that_cannot_be_read(backups, folder, unreadable):
    # The banner asks, and the server starts all the same; the automatic backup has said why it could not be made.
    touch(folder, NAME)
    unreadable(folder)

    assert backups.last_backup() is None


def test_the_path_of_a_backup_is_its_file_in_the_folder(backups, folder):
    touch(folder, NAME)

    assert backups.path(NAME) == folder / NAME


# --------------------------------------------------------------------------- restore


def test_restore_refuses_while_the_server_runs(backups, runner, folder):
    touch(folder, NAME)
    runner.running = True

    with pytest.raises(ServerRunning, match="docker compose stop annotator"):
        backups.restore(NAME)

    assert runner.dumped == [] and runner.restored == []                    # nothing was touched, not even by a safety backup
    assert names_in(folder) == [NAME]


def test_restore_makes_a_pre_restore_backup_first(backups, runner, folder):
    touch(folder, "manual-20261012-100000Z.dump")

    done = backups.restore("manual-20261012-100000Z.dump")

    assert runner.events == ["lock", "dump pre-restore-20261012-181500Z.dump",
                             "restore manual-20261012-100000Z.dump", "unlock"]
    assert done["restored"] == "manual-20261012-100000Z.dump"
    assert done["pre_restore"]["file"] == "pre-restore-20261012-181500Z.dump"
    assert done["pre_restore"]["kind"] == "pre-restore"
    assert (folder / done["pre_restore"]["file"]).is_file()                 # the way back, if the restore was a mistake
    assert runner.restored == [folder / "manual-20261012-100000Z.dump"]


def test_restore_holds_the_server_lock_from_its_checks_to_its_end(backups, runner, folder):
    # So that no server can start in the middle of it: the lock is taken before the file is looked at, and let go only
    # after the restore, and a refusal (no such file) lets it go too.
    touch(folder, NAME)

    backups.restore(NAME)
    with pytest.raises(UnknownBackup):
        backups.restore("manual-20261012-140000Z.dump")

    assert runner.events == ["lock", "dump pre-restore-20261012-181500Z.dump", f"restore {NAME}", "unlock",
                             "lock", "unlock"]


def test_restore_does_not_restore_when_the_safety_backup_cannot_be_made(backups, runner, folder):
    touch(folder, NAME)
    runner.dump_failure = BackupFailed("the backup could not be made: No space left on device")

    with pytest.raises(BackupFailed, match="No space left"):
        backups.restore(NAME)

    assert runner.restored == []
    assert runner.events[-1] == "unlock"                                    # the lock is let go all the same


def test_a_restore_that_fails_says_so_and_the_safety_backup_stays(backups, runner, folder):
    touch(folder, NAME)
    runner.restore_failure = BackupFailed("the backup could not be put back: pg_restore: error: out of memory")

    with pytest.raises(BackupFailed, match="out of memory"):
        backups.restore(NAME)

    assert (folder / "pre-restore-20261012-181500Z.dump").is_file()
    assert runner.events[-1] == "unlock"


@pytest.mark.parametrize("how", [
    "absolute path of a backup in another folder",
    "a way up out of the folder",
    "a link in the folder that leads out",
    "a file in a folder inside the folder",
    "a name that is not a backup's",
    "a folder with a backup's name",
    "a file that is not there",
    "nothing",
    "a NUL",
])
def test_restore_refuses_a_file_outside_the_backups_folder(backups, runner, folder, tmp_path, how):
    other = tmp_path / "elsewhere"
    touch(other, NAME)
    touch(folder, NAME)                         # the folder has a backup of that name too: only the one in it counts
    touch(folder, "notes.dump")
    touch(folder / "inside", NAME)
    (folder / "manual-20261012-130000Z.dump").symlink_to(other / NAME)
    (folder / "manual-20261012-120000Z.dump").mkdir()
    asked = {
        "absolute path of a backup in another folder": str(other / NAME),
        "a way up out of the folder": str(folder / ".." / "elsewhere" / NAME),
        "a link in the folder that leads out": "manual-20261012-130000Z.dump",
        "a file in a folder inside the folder": str(folder / "inside" / NAME),
        "a name that is not a backup's": "notes.dump",
        "a folder with a backup's name": "manual-20261012-120000Z.dump",
        "a file that is not there": "manual-20261012-140000Z.dump",
        "nothing": "",
        "a NUL": "manual-20261012-1\x00.dump",
    }[how]

    with pytest.raises(UnknownBackup) as caught:
        backups.restore(asked)

    assert caught.value.file == asked
    assert runner.dumped == [] and runner.restored == []                    # refused before the safety backup too


def test_restore_takes_the_file_by_its_name_by_its_path_from_the_working_folder_or_by_its_full_path(
        backups, runner, folder, tmp_path, monkeypatch):
    # How the command is given it: the admin screen lists names; the README says `backups/<file>`, from /app in the
    # container; the command `backup` prints the full path.
    touch(folder, NAME)
    monkeypatch.chdir(tmp_path)

    for asked in (NAME, f"backups/{NAME}", str(folder / NAME), f"./backups/{NAME}"):
        assert backups.restore(asked)["restored"] == NAME

    assert runner.restored == [folder / NAME] * 4


def test_the_checks_before_a_restore_refuse_without_touching_anything(backups, runner, folder):
    touch(folder, NAME)

    assert backups.check_restore(NAME) == {"file": NAME, "kind": "manual",     # nothing to complain about: the backup,
                                           "created_at": "2026-10-12T18:15:00.000+00:00", "bytes": 1}   # as the list says it

    with pytest.raises(UnknownBackup):
        backups.check_restore("manual-20261012-140000Z.dump")
    runner.running = True
    with pytest.raises(ServerRunning):
        backups.check_restore(NAME)
    assert runner.dumped == [] and runner.restored == []


def test_a_server_that_runs_is_told_before_a_file_that_is_wrong(backups, runner):
    # Spec 8.3 lists the checks in this order, and a person who has not stopped the server should hear it first.
    runner.running = True

    with pytest.raises(ServerRunning):
        backups.check_restore("not-a-backup.dump")


# --------------------------------------------------------------------------- the server's lock


def test_the_server_lock_is_the_runners(backups, runner):
    with backups.hold_server_lock() as free:
        assert free is True
    runner.running = True
    with backups.hold_server_lock() as free:
        assert free is False

    assert runner.events == ["lock", "unlock", "lock refused"]

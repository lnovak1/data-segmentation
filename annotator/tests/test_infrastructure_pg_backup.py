"""Tests for annotator.infrastructure.pg_backup: ``pg_dump``, ``pg_restore`` and the server's lock, on a real database.

``PgBackupRunner`` is the part of the backups that needs the outside world (the port is ``BackupRunner``; the use case
that decides names and retention is ``Backups``, tested in ``test_application_backups.py``). Its tests come in four
groups, because they need different things:

* **The marker.** Tests that run ``pg_dump`` and ``pg_restore`` carry the ``pg_tools`` marker, and *fail* when the tools
  are not installed: a skipped test looks like a passing run. ``pytest -m "not pg_tools"`` leaves them out (the Mac
  usually has no PostgreSQL 18 client; the Docker image of the tests has it: ``docker compose --profile test run --rm
  --build tests``).
* **The commands, with the tools stubbed.** ``subprocess.run`` is replaced by a function that notes how the tool was
  started and plays its part (it writes a few bytes where ``pg_dump`` is told to write, or fails like a tool that
  fails). That checks what only this module decides: the arguments, the environment (the password is *never* on
  the command line), the message of a failure, the temporary file, and that the backup appears whole under a name
  nobody had. It needs no database and no tools.
* **The real tools.** A dump restored into a fresh database gives back every row and every byte of every mask, a wrong
  password is a ``BackupFailed`` with the tool's own words, and a restore that fails halfway changes nothing.
* **The server's lock.** Held on a connection of its own, seen from another one, and let go at the end.

The database is the test one (``ANNOTATOR_TEST_DATABASE_URL``). The settings that tell the tools where it is come from
the engine's URL (``conftest.settings_for_database``), so that the runner talks to the database the test is about.
"""

import dataclasses
import errno
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url

from annotator.application.backups import Backups
from annotator.application.errors import BackupFailed, ServerRunning
from annotator.application.ports import BackupRunner
from annotator.infrastructure.database import make_engine
from annotator.infrastructure.orm import DATA_TABLES
from annotator.infrastructure.pg_backup import SERVER_LOCK_KEY, PgBackupRunner

import conftest
from application_support import png_of
from conftest import scratch_database, settings_for_database
from port_support import assert_has_every_method

# --------------------------------------------------------------------------- the marker


def test_a_missing_pg_tool_fails_the_test_that_needs_it_instead_of_skipping_it(monkeypatch):
    monkeypatch.setattr(conftest.shutil, "which", lambda name: None if name == "pg_restore" else f"/usr/bin/{name}")

    with pytest.raises(pytest.fail.Exception) as caught:         # a failure, not pytest.skip.Exception
        conftest.require_pg_tools()

    message = str(caught.value)
    assert "pg_restore" in message and "pg_dump" not in message          # names the tool that is missing
    assert 'pytest -m "not pg_tools"' in message                          # and the way out


def test_the_tools_being_installed_the_check_is_silent(monkeypatch):
    monkeypatch.setattr(conftest.shutil, "which", lambda name: f"/usr/bin/{name}")

    assert conftest.require_pg_tools() is None


def test_a_test_that_uses_the_pg_tools_fixture_is_marked_pg_tools():
    class Item:
        def __init__(self, *fixturenames):
            self.fixturenames, self.markers = list(fixturenames), []

        def add_marker(self, marker):
            self.markers.append(marker.name)

    needs_tools = Item("tmp_path", "pg_tools")                    # directly, or through a fixture that uses it
    needs_database = Item("db")
    needs_neither = Item("tmp_path")

    conftest.pytest_collection_modifyitems([needs_tools, needs_database, needs_neither])

    assert needs_tools.markers == ["pg_tools"]
    assert needs_database.markers == ["postgres"]                 # the other marker is not disturbed
    assert needs_neither.markers == []


# --------------------------------------------------------------------------- the runner has its port


def test_the_runner_has_every_method_of_its_port():
    assert_has_every_method(BackupRunner, PgBackupRunner)


# --------------------------------------------------------------------------- the commands (the tools are stubbed)

DUMP_BYTES = b"PGDMP the bytes that pg_dump wrote"


def a_runner(password: str = "s3cret p@ss/w0rd#4821", **url_parts) -> PgBackupRunner:
    """A runner for a database that is never reached: the engine connects to nothing until it is used."""
    url = make_url("postgresql+psycopg://annotator@db:5432/annotator").set(password=password, **url_parts)
    engine = make_engine(url)
    return PgBackupRunner(settings_for_database(url), engine)


def stub_the_tools(monkeypatch, *, returncode: int = 0, stderr: str = "", write: bytes | None = DUMP_BYTES,
                   raises: BaseException | None = None) -> list[SimpleNamespace]:
    """Replace ``subprocess.run``: note every call (``args``, ``options``) and play the tool's part.

    A tool that works writes ``write`` into the file it is told to write (``--file=``) and answers ``returncode`` and
    ``stderr``; ``raises`` makes the call itself fail, as a tool that is not installed does.
    """
    calls: list[SimpleNamespace] = []

    def run(args, **options):
        call = SimpleNamespace(args=list(args), options=options)
        calls.append(call)
        # The folder is looked at *while the tool runs*: what a reader would see at that moment.
        file_option = next((a.removeprefix("--file=") for a in call.args if a.startswith("--file=")), None)
        call.seen_while_running = sorted(p.name for p in Path(file_option).parent.iterdir()) if file_option else None
        if raises is not None:
            raise raises
        if file_option is not None and write is not None:
            Path(file_option).write_bytes(write)
        return subprocess.CompletedProcess(args, returncode, stdout="", stderr=stderr)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def folder_listing(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def test_the_password_is_never_on_the_command_line(monkeypatch, tmp_path):
    # It would show in `ps` and in a process list for as long as the tool runs: it goes in the environment of the
    # tool (PGPASSWORD), which only that process can read.
    password = "s3cret p@ss/w0rd#4821"
    runner = a_runner(password)
    calls = stub_the_tools(monkeypatch)

    runner.dump(tmp_path / "manual-20261012-181500Z.dump")
    runner.restore(tmp_path / "manual-20261012-181500Z.dump")

    assert [call.args[0] for call in calls] == ["pg_dump", "pg_restore"]
    for call in calls:
        assert not any(password in argument for argument in call.args), call.args
        assert call.options["env"]["PGPASSWORD"] == password


def test_what_the_program_was_started_with_does_not_reach_the_tools(monkeypatch, tmp_path):
    # PGHOST, PGSERVICE, PGOPTIONS... in the environment would send pg_dump to another server than the one the
    # program uses, or change what it does; only what the runner sets is passed on.
    for name, value in {"PGHOST": "somewhere-else", "PGPASSWORD": "an old password", "PGSERVICE": "x",
                        "PGOPTIONS": "-c statement_timeout=1"}.items():
        monkeypatch.setenv(name, value)
    runner = a_runner("the right password")
    calls = stub_the_tools(monkeypatch)

    runner.dump(tmp_path / "manual-20261012-181500Z.dump")

    environment = calls[0].options["env"]
    assert environment["PGPASSWORD"] == "the right password"
    assert not {"PGHOST", "PGSERVICE", "PGOPTIONS"} & set(environment)
    assert "PATH" in environment                                         # so that the tools are found at all


def test_nothing_can_make_a_tool_wait_for_somebody_to_type(monkeypatch, tmp_path):
    runner = a_runner()
    calls = stub_the_tools(monkeypatch)

    runner.dump(tmp_path / "manual-20261012-181500Z.dump")
    runner.restore(tmp_path / "manual-20261012-181500Z.dump")

    for call in calls:
        assert "--no-password" in call.args                             # a wrong password fails, it does not ask
        assert call.options["stdin"] == subprocess.DEVNULL


def test_pg_dump_writes_a_custom_format_file_beside_its_target_and_the_target_appears_whole(monkeypatch, tmp_path):
    runner = a_runner()
    calls = stub_the_tools(monkeypatch)
    target = tmp_path / "backups" / "manual-20261012-181500Z.dump"            # the folder is not there yet

    runner.dump(target)

    [call] = calls
    assert call.args[0] == "pg_dump" and "--format=custom" in call.args
    [file_option] = [argument for argument in call.args if argument.startswith("--file=")]
    temporary = Path(file_option.removeprefix("--file="))
    assert temporary.parent == target.parent and temporary != target     # beside it: the name is given in one step
    assert temporary.name.startswith(".") and temporary.name.endswith(".tmp")
    assert {"--host=db", "--port=5432", "--username=annotator", "--dbname=annotator"} <= set(call.args)
    assert call.seen_while_running == [temporary.name]                    # while pg_dump ran, the target was not there
    assert target.read_bytes() == DUMP_BYTES
    assert folder_listing(target.parent) == [target.name]                 # and the temporary file is gone


def test_the_backup_is_given_its_name_when_it_is_complete(monkeypatch, tmp_path):
    runner = a_runner()
    stub_the_tools(monkeypatch)
    seen = []
    real_link = os.link

    def watched_link(source, destination, *arguments, **keywords):
        seen.append((Path(source).read_bytes() == DUMP_BYTES, not os.path.lexists(destination)))
        return real_link(source, destination, *arguments, **keywords)

    monkeypatch.setattr(os, "link", watched_link)

    runner.dump(tmp_path / "manual-20261012-181500Z.dump")

    assert seen == [(True, True)]                  # whole when the name appears, and the name was free a moment before


def test_a_backup_is_made_where_hard_links_are_refused_too(monkeypatch, tmp_path):
    def refused(*arguments, **keywords):
        raise OSError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "link", refused)
    runner = a_runner()
    stub_the_tools(monkeypatch)

    runner.dump(tmp_path / "manual-20261012-181500Z.dump")

    assert (tmp_path / "manual-20261012-181500Z.dump").read_bytes() == DUMP_BYTES
    assert folder_listing(tmp_path) == ["manual-20261012-181500Z.dump"]


def test_a_name_that_is_taken_is_file_exists_and_the_earlier_backup_is_not_touched(monkeypatch, tmp_path):
    runner = a_runner()
    calls = stub_the_tools(monkeypatch)
    target = tmp_path / "manual-20261012-181500Z.dump"
    target.write_bytes(b"the backup of an earlier run")

    with pytest.raises(FileExistsError):
        runner.dump(target)

    assert target.read_bytes() == b"the backup of an earlier run" and folder_listing(tmp_path) == [target.name]
    assert calls == []                                                    # and nothing was dumped for nothing


def test_a_name_taken_while_pg_dump_ran_is_file_exists_too_and_leaves_nothing(monkeypatch, tmp_path):
    runner = a_runner()
    target = tmp_path / "manual-20261012-181500Z.dump"
    stub_the_tools(monkeypatch)
    real_run = subprocess.run

    def somebody_else_is_faster(args, **options):
        target.write_bytes(b"the other backup")                          # while this one's pg_dump runs
        return real_run(args, **options)

    monkeypatch.setattr(subprocess, "run", somebody_else_is_faster)

    with pytest.raises(FileExistsError):
        runner.dump(target)

    assert target.read_bytes() == b"the other backup" and folder_listing(tmp_path) == [target.name]


def test_a_pg_dump_that_fails_is_backup_failed_with_the_line_that_says_why_and_leaves_nothing(monkeypatch, tmp_path):
    runner = a_runner()
    stub_the_tools(monkeypatch, returncode=1, write=b"half a dump", stderr=(
        "pg_dump: error: query failed: ERROR:  permission denied for table projects\n"
        "pg_dump: detail: Query was: LOCK TABLE public.projects IN ACCESS SHARE MODE\n"))

    with pytest.raises(BackupFailed) as caught:
        runner.dump(tmp_path / "backups" / "manual-20261012-181500Z.dump")

    message = str(caught.value)
    assert message.startswith("the backup could not be made: ")
    assert "pg_dump: error: query failed: ERROR: permission denied for table projects" in message
    assert "Query was" not in message                                      # the line that says why, not the one after
    assert "\n" not in message
    assert folder_listing(tmp_path / "backups") == []                      # not even the half file


def test_a_tool_that_says_nothing_is_still_told_by_its_exit_status(monkeypatch, tmp_path):
    runner = a_runner()
    stub_the_tools(monkeypatch, returncode=3, stderr="")

    with pytest.raises(BackupFailed, match="pg_dump failed .*status 3"):
        runner.dump(tmp_path / "manual-20261012-181500Z.dump")


def test_a_failure_never_shows_the_path_of_this_computer(monkeypatch, tmp_path):
    folder = tmp_path / "backups"
    runner = a_runner()
    stub_the_tools(monkeypatch, returncode=1, stderr=(
        f'pg_dump: error: could not write to output file "{folder}/.manual-20261012-181500Z.dump.tmp": '
        "No space left on device\n"))

    with pytest.raises(BackupFailed) as caught:
        runner.dump(folder / "manual-20261012-181500Z.dump")

    assert str(folder) not in str(caught.value) and str(tmp_path) not in str(caught.value)
    assert "No space left on device" in str(caught.value)


def test_a_relative_target_does_not_eat_the_dots_of_the_message(monkeypatch, tmp_path):
    # The folder of a bare file name is ".", and taking "." out of the message would take out every dot of it.
    monkeypatch.chdir(tmp_path)
    runner = a_runner()
    stub_the_tools(monkeypatch, returncode=1, stderr=(
        'pg_dump: error: connection to server at "db" (172.18.0.2), port 5432 failed: Connection refused\n'))

    with pytest.raises(BackupFailed) as caught:
        runner.dump(Path("manual-20261012-181500Z.dump"))

    assert '(172.18.0.2)' in str(caught.value)


def test_a_backups_folder_that_is_a_file_is_backup_failed_and_not_a_name_that_is_taken(monkeypatch, tmp_path):
    # FileExistsError is how the runner says "that name is taken", and the use case then tries the next name: for a
    # folder that cannot be made because it is a file, that would be an answer to the wrong question.
    (tmp_path / "backups").write_bytes(b"not a folder")
    runner = a_runner()
    calls = stub_the_tools(monkeypatch)

    with pytest.raises(BackupFailed) as caught:
        runner.dump(tmp_path / "backups" / "manual-20261012-181500Z.dump")

    assert not isinstance(caught.value, FileExistsError) and calls == []
    assert (tmp_path / "backups").read_bytes() == b"not a folder"


@pytest.mark.parametrize("tool_is_missing", [FileNotFoundError(2, "No such file or directory", "pg_dump"),
                                             PermissionError(13, "Permission denied", "/usr/bin/pg_dump")])
def test_a_tool_that_cannot_be_started_is_backup_failed_and_says_which(monkeypatch, tmp_path, tool_is_missing):
    runner = a_runner()
    stub_the_tools(monkeypatch, raises=tool_is_missing)

    with pytest.raises(BackupFailed, match="pg_dump could not be started") as caught:
        runner.dump(tmp_path / "manual-20261012-181500Z.dump")

    assert "/usr/bin" not in str(caught.value)
    assert folder_listing(tmp_path) == []


def test_a_pg_dump_that_takes_for_ever_is_stopped_and_leaves_nothing(monkeypatch, tmp_path):
    runner = a_runner()
    calls = stub_the_tools(monkeypatch, raises=subprocess.TimeoutExpired("pg_dump", 1800))

    with pytest.raises(BackupFailed, match="did not finish"):
        runner.dump(tmp_path / "manual-20261012-181500Z.dump")

    assert calls[0].options["timeout"] > 0                                 # the server must not wait for it for ever
    assert folder_listing(tmp_path) == []


def test_an_interrupted_pg_dump_leaves_nothing(monkeypatch, tmp_path):
    runner = a_runner()
    stub_the_tools(monkeypatch, raises=KeyboardInterrupt)

    with pytest.raises(KeyboardInterrupt):
        runner.dump(tmp_path / "manual-20261012-181500Z.dump")

    assert folder_listing(tmp_path) == []


def test_a_folder_that_cannot_be_written_is_backup_failed_before_pg_dump_is_started(monkeypatch, tmp_path, unwritable):
    folder = tmp_path / "backups"
    folder.mkdir()
    unwritable(folder)
    runner = a_runner()
    calls = stub_the_tools(monkeypatch)

    with pytest.raises(BackupFailed) as caught:
        runner.dump(folder / "manual-20261012-181500Z.dump")

    assert "Permission denied" in str(caught.value) and str(tmp_path) not in str(caught.value)
    assert calls == [] and folder_listing(folder) == []                    # pg_dump never saw a path of the container


def test_a_backups_folder_that_cannot_be_made_is_backup_failed_too(monkeypatch, tmp_path, unwritable):
    mounted = tmp_path / "mounted"
    mounted.mkdir()
    unwritable(mounted)
    runner = a_runner()
    calls = stub_the_tools(monkeypatch)

    with pytest.raises(BackupFailed, match="Permission denied"):
        runner.dump(mounted / "backups" / "manual-20261012-181500Z.dump")

    assert calls == [] and folder_listing(mounted) == []


def test_pg_restore_replaces_everything_in_one_transaction(monkeypatch, tmp_path):
    runner = a_runner()
    calls = stub_the_tools(monkeypatch)
    source = tmp_path / "manual-20261012-181500Z.dump"
    source.write_bytes(DUMP_BYTES)

    runner.restore(source)

    [call] = calls
    assert call.args[0] == "pg_restore" and call.args[-1] == str(source)
    # --clean --if-exists: drop what is there before making it again; --single-transaction: all or nothing;
    # --no-owner: the objects belong to the user who restores, whoever made the backup.
    assert {"--clean", "--if-exists", "--single-transaction", "--no-owner", "--dbname=annotator"} <= set(call.args)
    assert source.read_bytes() == DUMP_BYTES                              # the backup itself is only read


def test_a_pg_restore_that_fails_is_backup_failed_with_the_line_that_says_why(monkeypatch, tmp_path):
    runner = a_runner()
    stub_the_tools(monkeypatch, returncode=1, stderr=(
        'pg_restore: error: could not execute query: ERROR:  cannot drop table projects because other objects '
        'depend on it\nCommand was: DROP TABLE public.projects;\n'))
    source = tmp_path / "manual-20261012-181500Z.dump"
    source.write_bytes(DUMP_BYTES)

    with pytest.raises(BackupFailed) as caught:
        runner.restore(source)

    assert str(caught.value).startswith("the backup could not be put back: ")
    assert "cannot drop table projects because other objects depend on it" in str(caught.value)
    assert "Command was" not in str(caught.value) and str(tmp_path) not in str(caught.value)


def test_pg_restore_that_cannot_be_started_is_backup_failed(monkeypatch, tmp_path):
    runner = a_runner()
    stub_the_tools(monkeypatch, raises=FileNotFoundError(2, "No such file or directory", "pg_restore"))

    with pytest.raises(BackupFailed, match="pg_restore could not be started"):
        runner.restore(tmp_path / "manual-20261012-181500Z.dump")


# --------------------------------------------------------------------------- the real tools

@pytest.fixture
def runner(db) -> PgBackupRunner:
    """A runner for the test database."""
    return PgBackupRunner(settings_for_database(db.url), db)


@pytest.fixture
def worked(services, tiny, plain):
    """The test database after some work, with at least one row in every table of the data.

    A label, two drawings with the second one changed (a second version), a box marked as wrong, a drawing that is
    deleted, an image that is done and an image that is in progress, in ``tiny``; a drawing in ``plain``. Returns the
    names of the projects. (``rows_of`` shows that no table is left empty: a copy that left a table out would
    otherwise pass.)
    """
    services.labels.create(tiny, "Cárie", "pai")
    services.labels.create(tiny, "Restauração", "pai")
    services.work.open(tiny, "img_a", "pai")
    first = services.annotating.create(
        tiny, "img_a", "pai", client_uuid="a0", mask_png=png_of([[True, False, True], [True, True, True]]),
        offset_xy=(60, 55), label_id=1, active_seconds=10.0, stroke_count=2)
    second = services.annotating.create(
        tiny, "img_a", "pai", client_uuid="a1", mask_png=png_of([[True] * 20] * 12), offset_xy=(155, 60), label_id=2)
    services.annotating.update(tiny, second["annotation_id"], "pai", base_version=second["version"],
                               mask_png=png_of([[True] * 18] * 9), offset_xy=(156, 61), unsure=True)
    services.work.finish(tiny, "img_a", "pai")
    services.work.open(tiny, "img_c", "pai")
    services.annotating.decide_box(tiny, "img_c_b00", "wrong_box", "healthy", "pai")
    stray = services.annotating.create(tiny, "img_b", "pai", client_uuid="b0", mask_png=png_of([[True] * 5] * 5),
                                       offset_xy=(10, 100), label_id=1)
    services.annotating.delete(tiny, stray["annotation_id"], stray["version"], "pai")
    services.labels.create(plain, "Cárie", "pai")
    services.work.open(plain, "img_a", "pai")
    services.annotating.create(plain, "img_a", "pai", client_uuid="p0", mask_png=png_of([[True] * 7] * 7),
                               offset_xy=(30, 30), label_id=1)
    assert first["annotation_id"]
    return tiny, plain


def rows_of(engine, table: str) -> list[tuple]:
    """Every row of a table, with the bytes of a mask as bytes, in an order that does not depend on the database's."""
    with engine.connect() as connection:
        rows = connection.execute(text(f'SELECT * FROM "{table}"')).all()
    return sorted((tuple(bytes(value) if isinstance(value, memoryview) else value for value in row) for row in rows),
                  key=repr)


def mask_bytes(engine) -> dict[int, bytes]:
    """The PNG of every mask, by its number: what the expert drew, byte for byte."""
    with engine.connect() as connection:
        return {mask_id: bytes(png) for mask_id, png in connection.execute(text("SELECT mask_id, png FROM masks"))}


def everything(engine) -> dict[str, list[tuple]]:
    """The rows of every table the program owns: the data tables and the secret that signs the cookies."""
    return {table: rows_of(engine, table) for table in (*DATA_TABLES, "app_secrets")}


def test_dump_then_restore_into_a_fresh_database_gives_identical_rows_and_mask_bytes(
        pg_tools, runner, worked, db, empty_database_url, tmp_path):
    before = everything(db)
    assert all(before[table] for table in before), [table for table in before if not before[table]]    # nothing is vacuous
    masks_before = mask_bytes(db)
    assert len(masks_before) == 5 and all(len(png) > 0 for png in masks_before.values())
    dump = tmp_path / "backups" / "manual-20261012-181500Z.dump"

    runner.dump(dump)
    assert dump.stat().st_size > 0 and folder_listing(dump.parent) == [dump.name]

    fresh = make_engine(empty_database_url)                  # no tables at all: the case after `down -v`
    try:
        PgBackupRunner(settings_for_database(empty_database_url), fresh).restore(dump)
        after, masks_after = everything(fresh), mask_bytes(fresh)
    finally:
        fresh.dispose()

    assert after == before                                   # row for row
    assert masks_after == masks_before                       # and every mask, byte for byte


def test_a_restore_into_a_database_that_has_other_work_replaces_it_all(
        pg_tools, runner, worked, db, data_root, tmp_path):
    # The real case: the server's start has migrated the database already, and something else is in it.
    from annotator.application.projects import ProjectRequest
    from annotator.bootstrap import build_services
    from annotator.infrastructure.migrate import upgrade

    before = everything(db)
    dump = tmp_path / "manual-20261012-181500Z.dump"
    runner.dump(dump)

    with scratch_database() as other_url:
        other = make_engine(other_url)
        try:
            upgrade(other)
            settings = settings_for_database(other_url, data_root=data_root)
            build_services(settings, other).projects.create(ProjectRequest("other", "plain/images"))
            assert [row for row in rows_of(other, "projects")]                      # it has work of its own

            PgBackupRunner(settings, other).restore(dump)

            assert everything(other) == before                                     # and now it has the dump's, only
        finally:
            other.dispose()


def test_a_restored_database_goes_on_numbering_where_the_backup_left_off(
        pg_tools, runner, worked, db, empty_database_url, data_root, tmp_path):
    # The identity sequences are part of a backup: otherwise the next project would get number 1 again and clash.
    from annotator.application.projects import ProjectRequest
    from annotator.bootstrap import build_services

    dump = tmp_path / "manual-20261012-181500Z.dump"
    runner.dump(dump)
    highest = max(row[0] for row in rows_of(db, "projects"))
    fresh = make_engine(empty_database_url)
    try:
        settings = settings_for_database(empty_database_url, data_root=data_root)
        PgBackupRunner(settings, fresh).restore(dump)
        build_services(settings, fresh).projects.create(ProjectRequest("later", "plain/images"))
        with fresh.connect() as connection:
            made = connection.execute(text("SELECT project_id FROM projects WHERE name = 'later'")).scalar_one()
    finally:
        fresh.dispose()

    assert made == highest + 1


def test_a_failed_pg_dump_is_backup_failed_with_its_message(pg_tools, db, tmp_path):
    runner = PgBackupRunner(dataclasses.replace(settings_for_database(db.url), db_password="a-wrong-password-9931"), db)

    with pytest.raises(BackupFailed) as caught:
        runner.dump(tmp_path / "manual-20261012-181500Z.dump")

    message = str(caught.value)
    assert "password authentication failed" in message                   # the tool's own words
    assert "a-wrong-password-9931" not in message and str(tmp_path) not in message
    assert folder_listing(tmp_path) == []


def test_a_restore_that_fails_halfway_changes_nothing(pg_tools, runner, worked, db, tmp_path):
    # The backup is restored into a database where something depends on a table: dropping it fails, after other
    # tables were dropped already. --single-transaction makes the whole restore one transaction, so the failure
    # undoes every drop and every row.
    dump = tmp_path / "manual-20261012-181500Z.dump"
    runner.dump(dump)
    with db.begin() as connection:
        connection.execute(text("CREATE VIEW a_view_somebody_made AS SELECT project_id FROM projects"))
    try:
        before = everything(db)

        with pytest.raises(BackupFailed) as caught:
            runner.restore(dump)

        assert "pg_restore" in str(caught.value) and "depend" in str(caught.value)
        assert everything(db) == before                                   # every table, as it was
        with db.connect() as connection:
            assert connection.execute(text("SELECT count(*) FROM a_view_somebody_made")).scalar_one() == len(
                before["projects"])
    finally:
        with db.begin() as connection:
            connection.execute(text("DROP VIEW IF EXISTS a_view_somebody_made"))


def test_a_file_that_is_not_a_backup_is_backup_failed_and_changes_nothing(pg_tools, runner, worked, db, tmp_path):
    notes = tmp_path / "manual-20261012-181500Z.dump"
    notes.write_text("these are not the contents of a database\n", encoding="utf-8")
    before = everything(db)

    with pytest.raises(BackupFailed) as caught:
        runner.restore(notes)

    assert str(caught.value).startswith("the backup could not be put back: ")
    assert str(tmp_path) not in str(caught.value)
    assert everything(db) == before


def test_a_backup_does_not_wait_for_the_expert_and_has_only_what_was_committed(
        pg_tools, runner, worked, db, empty_database_url, tmp_path):
    # pg_dump reads a consistent snapshot and takes no lock that a save waits for (spec 8.2): a transaction that
    # is open on the database, with a change that is not committed, neither holds the backup up nor gets into it.
    dump = tmp_path / "manual-20261012-181500Z.dump"
    before = everything(db)
    expert = db.connect()
    try:
        expert.execute(text("SELECT * FROM projects FOR UPDATE"))                       # what a save does first
        expert.execute(text("UPDATE projects SET images_dir = 'not committed' WHERE name = 'tiny'"))

        runner.dump(dump)                                                              # does not wait for the expert
    finally:
        expert.rollback()
        expert.close()

    fresh = make_engine(empty_database_url)
    try:
        PgBackupRunner(settings_for_database(empty_database_url), fresh).restore(dump)
        assert everything(fresh) == before
    finally:
        fresh.dispose()


# --------------------------------------------------------------------------- does the database hold a project?


def test_a_database_without_a_project_does_not_hold_one(runner):
    # What `docker compose down -v` leaves, migrated by the start of the server: tables, a secret, and no project.
    assert runner.holds_a_project() is False


def test_a_database_with_a_project_holds_one(runner, tiny):
    assert runner.holds_a_project() is True


def test_an_archived_project_is_a_project_too(runner, services, tiny):
    # Archived projects keep their annotations: the work is there, so the automatic backups go on.
    services.projects.update(tiny, archived=True)

    assert runner.holds_a_project() is True


def test_asking_whether_the_database_holds_a_project_takes_no_lock_and_keeps_no_connection(runner, db):
    runner.holds_a_project()

    assert db.pool.checkedout() == 0 and lock_holders(db) == []


# --------------------------------------------------------------------------- the composition root


def test_the_composition_root_wires_the_backups_to_the_database_and_the_backups_folder(services):
    assert isinstance(services.backups, Backups)
    assert services.backups.list() == []                       # the folder of the settings, which is not there yet
    with services.backups.hold_server_lock() as taken:         # and the lock is the real database's: a restore sees it
        assert taken is True
        with pytest.raises(ServerRunning):
            services.backups.check_restore("manual-20261012-181500Z.dump")


def test_a_backup_made_through_the_services_lands_in_the_backups_folder_of_the_settings(
        pg_tools, services, test_settings):
    made = services.backups.backup()

    assert (test_settings.backups_dir / made["file"]).is_file()
    assert services.backups.list() == [made]


# --------------------------------------------------------------------------- the server's lock


def lock_holders(engine) -> list[tuple[int, int]]:
    """``(pid, key)`` of every session of this database that holds an advisory lock, as PostgreSQL itself tells it."""
    with engine.connect() as connection:
        return [tuple(row) for row in connection.execute(text(
            "SELECT pid, (classid::bigint << 32) | objid::bigint FROM pg_locks WHERE locktype = 'advisory' AND granted "
            "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())")).all()]


def test_the_server_lock_is_held_and_seen_from_another_connection(runner, db):
    assert runner.server_running() is False and lock_holders(db) == []

    with runner.hold_server_lock() as taken:
        assert taken is True
        assert runner.server_running() is True                           # seen from another connection
        [(pid, key)] = lock_holders(db)
        assert key == SERVER_LOCK_KEY == 8765001                         # the key of plan decision 11
        with db.connect() as connection:
            assert pid != connection.execute(text("SELECT pg_backend_pid()")).scalar_one()    # not the asker's own

    assert runner.server_running() is False and lock_holders(db) == []   # let go at the end of the block


def test_a_second_server_does_not_get_the_lock(runner, db):
    with runner.hold_server_lock() as first:
        with runner.hold_server_lock() as second:
            assert (first, second) == (True, False)
            assert len(lock_holders(db)) == 1                            # the one who was refused holds nothing
        assert runner.server_running() is True                           # and the refusal did not let the first one go
    assert lock_holders(db) == []


def test_the_lock_is_let_go_when_the_block_fails(runner, db):
    with pytest.raises(RuntimeError):
        with runner.hold_server_lock():
            raise RuntimeError("the server stopped")

    assert lock_holders(db) == [] and runner.server_running() is False


def test_the_lock_is_let_go_by_closing_its_connection_not_by_forgetting_it(runner, db, monkeypatch):
    # In CPython a connection that nobody refers to any more is closed too, and the lock would go with it; the lock must
    # not depend on that, so the test keeps a reference to every connection made, and the lock must go all the same.
    made = []
    real_connect = psycopg.connect

    def keeping(*arguments, **keywords):
        made.append(real_connect(*arguments, **keywords))
        return made[-1]

    monkeypatch.setattr(psycopg, "connect", keeping)

    with runner.hold_server_lock() as taken:
        assert taken is True and lock_holders(db) != []

    assert len(made) == 1 and made[0].closed
    assert lock_holders(db) == []


def test_the_lock_is_on_a_connection_of_its_own_outside_the_pool(runner, db):
    # A pooled connection goes back to the pool when it is let go, and keeps its locks; the lock would outlive the
    # block, and a server that stopped would still look as if it ran. So the pool must not lend the lock's connection.
    with runner.hold_server_lock() as taken:
        assert taken is True
        assert db.pool.checkedout() == 0                                  # nothing of the pool is held by the lock
        [(pid, _)] = lock_holders(db)
        with db.connect() as connection:                                  # the pool's own connections are others
            assert connection.execute(text("SELECT pg_backend_pid()")).scalar_one() != pid

    assert lock_holders(db) == []


def test_asking_whether_a_server_runs_takes_nothing(runner, db):
    # A restore that asks must not make a server that starts at that moment find the lock taken.
    assert runner.server_running() is False
    assert lock_holders(db) == []
    with runner.hold_server_lock() as taken:
        assert taken is True                                             # and it can still be taken after the question


def test_the_lock_is_the_databases_not_the_servers(runner, db):
    # Advisory locks are per database: a server on another database of the same PostgreSQL does not hold this one's.
    with scratch_database() as other_url:
        other = make_engine(other_url)
        try:
            other_runner = PgBackupRunner(settings_for_database(other_url), other)
            with runner.hold_server_lock() as here:
                assert here is True
                assert other_runner.server_running() is False
                with other_runner.hold_server_lock() as there:
                    assert there is True
        finally:
            other.dispose()

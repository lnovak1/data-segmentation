"""Tests for the command line, ``python -m annotator`` (``annotator/__main__.py`` and ``annotator/interfaces/cli.py``).

What is checked here is the start-up, in the order ``main`` runs it:

* the command line is read first, so a missing command is a usage error and ``--help`` needs no settings at all;
* a setting that is missing or wrong, or a database that does not answer, is one line on stderr and status 2;
* ``serve`` waits for the database, builds its tables, takes the server's lock, makes the automatic backup, prints
  the banner and hands the app to the web server, on 0.0.0.0:8765; if another server holds the lock it stops with one
  line and status 2, before it does anything else;
* while it serves, a thread of ``serve`` makes the automatic backup again every 24 hours, by the same rules, and stops
  when the server stops (ruling R35: the stack is always on, so "a backup at every start" could be one in weeks);
* an error of a command (a rule that refused it) is one line on stderr and status 1;
* ``export`` writes the project's COCO file and prints its path (and fails in one line when it cannot);
* ``backup`` writes a manual backup and prints its path;
* ``restore`` checks that no server runs and that the file is a backup, asks the person to type ``RESTORE`` (unless
  ``--yes``), and only then makes the safety backup and restores.

Most tests call ``main(argv)`` directly: it is quick, and ``capsys`` reads what it prints. ``main`` reads the
settings from the environment, as the program does in its container, so each test sets the environment it wants
(``use_environment``) and nothing of the shell that runs the tests leaks in. The web server is never started:
``serve`` is given a ``run`` that records its call instead (the fixture ``served``). Two tests start a real
``python -m annotator`` in another process, to prove that the entry point works the way the image runs it.

Most of the tests of ``serve``, ``backup`` and ``restore`` run the command over ``Backups`` with a fake runner
(``fakes.FakeBackupRunner``), which notes everything in order: the order is what is checked, and no database and no
PostgreSQL tool is needed. The ones that run the real ``pg_dump`` carry the ``pg_tools`` marker and fail when the tools
are missing (``conftest.py``).

The text of the banner has its own tests (``test_banner.py``).
"""

import functools
import inspect
import json
import logging
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.engine import make_url

from annotator import bootstrap
from annotator.__main__ import main
from annotator.application.backups import Backups
from annotator.application.errors import BackupFailed, ProjectBroken, ServerRunning, UnknownBackup
from annotator.domain.errors import UnknownProject
from annotator.infrastructure import database
from annotator.infrastructure.database import make_engine
from annotator.infrastructure.pg_backup import PgBackupRunner
from annotator.interfaces import cli
from annotator.interfaces.cli import Runtime, build_parser

from application_support import png_of
from conftest import TEST_ADMIN_PASSCODE, TEST_DATABASE_ENV, TEST_PASSCODE, TINY_QUEUE_ORDER, settings_for_database
from fakes import FakeBackupRunner, FixedClock

COMMANDS = ("serve", "export", "backup", "restore")


def is_a_setting(name: str) -> bool:
    """Whether the environment variable ``name`` is one the program reads (the test database's address is not)."""
    return (name.startswith("ANNOTATOR_") and name != TEST_DATABASE_ENV) or name == "POSTGRES_PASSWORD"


def use_environment(monkeypatch, values: dict[str, str]) -> None:
    """Make ``values`` the program's settings for this test: every other setting is taken out of the environment."""
    for name in list(os.environ):
        if is_a_setting(name):
            monkeypatch.delenv(name)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def environment_for(database_url: str, tmp_path: Path) -> dict[str, str]:
    """The settings of a program that uses the database at ``database_url`` and keeps its folders in ``tmp_path``."""
    url = make_url(database_url)
    return {
        "ANNOTATOR_PASSCODE": TEST_PASSCODE,
        "ANNOTATOR_ADMIN_PASSCODE": TEST_ADMIN_PASSCODE,
        "POSTGRES_PASSWORD": url.password,
        "ANNOTATOR_DB_HOST": url.host,
        "ANNOTATOR_DB_PORT": str(url.port),
        "ANNOTATOR_DB_NAME": url.database,
        "ANNOTATOR_DB_USER": url.username,
        "ANNOTATOR_DATA_ROOT": str(tmp_path / "data"),
        "ANNOTATOR_EXPORTS_DIR": str(tmp_path / "exports"),
        "ANNOTATOR_BACKUPS_DIR": str(tmp_path / "backups"),
        "ANNOTATOR_CACHE_DIR": str(tmp_path / "cache"),
    }


def free_port() -> int:
    """A port of this computer on which nothing listens (it was free a moment ago)."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def served(monkeypatch) -> list:
    """Make ``serve`` record its call to the web server instead of serving. The fixture is the list of calls,
    each ``(app, options)``.

    ``serve`` takes the web server's ``run`` as an argument, which ``main`` does not pass. So the test puts a
    ``serve`` with a recorder for ``run`` where ``build_parser`` looks for it, in ``annotator.interfaces.cli``.
    """
    calls = []
    record = functools.partial(cli.serve, run=lambda app, **options: calls.append((app, options)))
    monkeypatch.setattr(cli, "serve", record)
    return calls


# --------------------------------------------------------------------------- the command line comes first


def test_a_command_is_required(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([])

    assert exit_info.value.code == 2                     # argparse's "usage error" status
    error = capsys.readouterr().err
    assert all(command in error for command in COMMANDS)     # the usage line lists them


def test_help_needs_no_settings(monkeypatch, capsys):
    use_environment(monkeypatch, {})                      # not one setting, and no database

    for argv in (["--help"], ["serve", "--help"]):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 0

    out = capsys.readouterr().out
    assert all(command in out for command in COMMANDS)


def test_the_commands_take_the_arguments_of_the_spec():
    parser = build_parser()

    export = parser.parse_args(["export", "CariesXrays", "--include-unfinished"])
    assert (export.command, export.project, export.include_unfinished) == ("export", "CariesXrays", True)
    assert parser.parse_args(["export", "CariesXrays"]).include_unfinished is False
    assert parser.parse_args(["backup"]).command == "backup"
    restore = parser.parse_args(["restore", "backups/manual-20261012-181500Z.dump", "--yes"])
    assert (restore.command, restore.file, restore.yes) == ("restore", "backups/manual-20261012-181500Z.dump", True)
    assert parser.parse_args(["restore", "backups/x.dump"]).yes is False


# --------------------------------------------------------------------------- export


def export_environment(monkeypatch, database_url, test_settings, tmp_path):
    """The settings of ``main`` for an export of the projects that the ``tiny`` fixture made in the test database.

    The exports go to ``tmp_path/exports``, which is also where the fixtures' own settings put them.
    """
    environment = environment_for(database_url, tmp_path)
    environment["ANNOTATOR_DATA_ROOT"] = str(test_settings.data_root)
    use_environment(monkeypatch, environment)


def test_export_command_prints_the_path(database_url, tiny, test_settings, tmp_path, monkeypatch, capsys):
    export_environment(monkeypatch, database_url, test_settings, tmp_path)

    code = main(["export", "tiny"])

    captured = capsys.readouterr()
    assert code == 0 and captured.err == ""
    path = Path(captured.out.strip())
    assert captured.out == f"{path}\n"                               # the path and nothing else, for a script
    assert path.parent == tmp_path / "exports" / "tiny" and path.is_file()
    assert re.fullmatch(r"tiny-coco-\d{8}-\d{6}Z\.json", path.name)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert (document["info"]["project"], document["info"]["scope"], document["images"]) == ("tiny", "finished", [])


def test_export_command_with_include_unfinished_exports_every_image(database_url, tiny, test_settings, tmp_path,
                                                                    monkeypatch, capsys):
    export_environment(monkeypatch, database_url, test_settings, tmp_path)

    assert main(["export", "tiny", "--include-unfinished"]) == 0

    document = json.loads(Path(capsys.readouterr().out.strip()).read_text(encoding="utf-8"))
    assert document["info"]["scope"] == "all"
    assert [image["image_key"] for image in document["images"]] == ["img_a", "img_b", "img_c"]


def test_export_command_never_overwrites_an_earlier_export(database_url, tiny, test_settings, tmp_path, monkeypatch,
                                                           capsys):
    export_environment(monkeypatch, database_url, test_settings, tmp_path)

    assert main(["export", "tiny"]) == 0
    assert main(["export", "tiny"]) == 0

    first, second = (Path(line) for line in capsys.readouterr().out.splitlines())
    assert first != second and first.is_file() and second.is_file()


def test_export_command_of_a_project_that_does_not_exist_is_one_line_on_stderr_and_exit_1(
        database_url, tiny, test_settings, tmp_path, monkeypatch, capsys):
    export_environment(monkeypatch, database_url, test_settings, tmp_path)

    assert main(["export", "nope"]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1 and "nope" in captured.err
    assert captured.out == "" and not (tmp_path / "exports").exists()


def test_export_command_that_cannot_write_is_one_line_exit_1_with_the_systems_words(
        database_url, tiny, test_settings, tmp_path, monkeypatch, capsys, unwritable):
    export_environment(monkeypatch, database_url, test_settings, tmp_path)
    (tmp_path / "exports").mkdir()
    unwritable(tmp_path / "exports")

    assert main(["export", "tiny"]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1
    assert "Permission denied" in captured.err and str(tmp_path) not in captured.err
    assert captured.out == ""


# --------------------------------------------------------------------------- what stops the start-up


def test_missing_settings_are_one_line_on_stderr_and_exit_2(monkeypatch, capsys, served):
    use_environment(monkeypatch, {})

    code = main(["serve"])

    assert code == 2 and served == []
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1
    for name in ("ANNOTATOR_PASSCODE", "ANNOTATOR_ADMIN_PASSCODE", "POSTGRES_PASSWORD"):
        assert name in captured.err                       # every missing one, in that one line
    assert captured.out == ""


def test_a_setting_that_breaks_a_rule_is_one_line_and_never_shows_the_passcodes(monkeypatch, capsys, served):
    use_environment(monkeypatch, {"ANNOTATOR_PASSCODE": "same-passcode", "ANNOTATOR_ADMIN_PASSCODE": "same-passcode",
                                  "POSTGRES_PASSWORD": "x"})

    assert main(["serve"]) == 2 and served == []
    error = capsys.readouterr().err
    assert error.count("\n") == 1 and "ANNOTATOR_ADMIN_PASSCODE must differ" in error
    assert "same-passcode" not in error


def test_a_database_that_does_not_answer_is_one_line_on_stderr_and_exit_2(tmp_path, monkeypatch, capsys, served):
    port = free_port()
    use_environment(monkeypatch, environment_for(
        f"postgresql+psycopg://annotator:database-password@127.0.0.1:{port}/annotator", tmp_path))
    # The program waits 30 seconds for the database; the test gives up after the first try.
    monkeypatch.setattr(bootstrap, "wait_for_database", functools.partial(database.wait_for_database, timeout=0))

    code = main(["serve"])

    assert code == 2 and served == []
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1
    assert f"127.0.0.1:{port}" in captured.err and "did not answer" in captured.err
    assert "database-password" not in captured.err
    assert captured.out == ""


def test_prepare_database_waits_for_the_server_then_builds_the_tables(test_settings, monkeypatch):
    steps = []
    monkeypatch.setattr(bootstrap, "wait_for_database", lambda engine: steps.append(("wait", engine)))
    monkeypatch.setattr(bootstrap, "upgrade", lambda engine: steps.append(("upgrade", engine)))

    engine = bootstrap.prepare_database(test_settings)

    assert steps == [("wait", engine), ("upgrade", engine)]
    url = engine.url
    assert (url.host, url.port, url.database, url.username) == ("db", 5432, "annotator", "annotator")
    engine.dispose()


# --------------------------------------------------------------------------- serve


def test_serve_waits_migrates_prints_the_banner_and_runs_the_app(empty_database_url, tmp_path, monkeypatch,
                                                                 capsys, served):
    use_environment(monkeypatch, environment_for(empty_database_url, tmp_path))

    code = main(["serve"])

    assert code == 0
    [(app, options)] = served
    assert isinstance(app, FastAPI)
    # The whole app: its own routes and the expert's (each found by the name of its function).
    assert [app.url_path_for(name) for name in ("health", "expert_login", "read_projects")] \
        == ["/api/health", "/api/login", "/api/projects"]
    assert (options["host"], options["port"]) == ("0.0.0.0", 8765)       # every address of the container
    out = capsys.readouterr().out
    assert "http://localhost:8765/admin/" in out
    assert "No projects yet" in out
    # The database had no tables at all; now it is at the one migration.
    engine = make_engine(empty_database_url)
    try:
        with engine.connect() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0001_initial"
    finally:
        engine.dispose()


def test_serve_lists_the_projects_of_the_database(database_url, tiny, plain, test_settings, tmp_path,
                                                   monkeypatch, capsys, served):
    environment = environment_for(database_url, tmp_path)
    environment["ANNOTATOR_DATA_ROOT"] = str(test_settings.data_root)    # where the two projects' pictures are
    use_environment(monkeypatch, environment)

    assert main(["serve"]) == 0

    out = capsys.readouterr().out
    assert "plain" in out and "3 images (0 done)" in out
    assert "tiny" in out and "3 boxes (0 resolved)" in out


@pytest.mark.parametrize("error", [UnknownProject("CariesXrays"),
                                   ProjectBroken("CariesXrays", "its images folder is not there")])
def test_an_error_of_a_command_is_one_line_on_stderr_and_exit_1(database_url, tmp_path, monkeypatch, capsys,
                                                                error):
    use_environment(monkeypatch, environment_for(database_url, tmp_path))

    def refused(args, runtime):
        raise error

    monkeypatch.setattr(cli, "serve", refused)

    assert main(["serve"]) == 1
    captured = capsys.readouterr()
    assert captured.err == f"error: {error}\n" and captured.out == ""


# --------------------------------------------------------------------------- serve: the lock and the automatic backup

# 18:15:00 UTC on 12 October 2026: the moment of the fake clock of the tests below.
MOMENT = datetime(2026, 10, 12, 18, 15, 0, tzinfo=timezone.utc)
BACKUP = "manual-20261012-100000Z.dump"


def fake_runtime(tmp_path, public_url: str | None = None):
    """The commands' ``Runtime`` over ``Backups`` with a fake runner: ``(runtime, runner, backups)``.

    The use cases the banner lists projects with are a stand-in that knows no project; the backups are the real
    ``Backups`` over a folder in ``tmp_path`` and a runner that notes what it is asked. No database is involved.
    """
    runner = FakeBackupRunner()
    backups = Backups(runner, tmp_path / "backups", FixedClock(MOMENT))
    settings = settings_for_database("postgresql+psycopg://annotator:the-database-password@db:5432/annotator",
                                     public_url=public_url)
    services = SimpleNamespace(work=SimpleNamespace(projects=lambda: []), backups=backups)
    return Runtime(settings=settings, services=services, make_app=FastAPI), runner, backups


def parsed(*argv: str):
    return build_parser().parse_args(list(argv))


def test_serve_makes_an_automatic_backup_before_the_banner(tmp_path, monkeypatch):
    # One list for everything that happens, in order: the lock, the backup, the banner (with the date of the backup it
    # was given), the server, and the lock let go. The banner must be able to say when the last backup was made.
    runtime, runner, _ = fake_runtime(tmp_path)
    order = runner.events
    monkeypatch.setattr(cli, "print_banner", lambda **banner: order.append(f"banner {banner['last_backup']}"))

    code = cli.serve(parsed("serve"), runtime, run=lambda app, **options: order.append("run"))

    assert code == 0
    assert order == ["lock", "dump auto-20261012-181500Z.dump", "banner 2026-10-12 18:15 UTC", "run", "unlock"]
    assert [path.name for path in (tmp_path / "backups").iterdir()] == ["auto-20261012-181500Z.dump"]


def test_serve_skips_the_automatic_backup_of_an_empty_database_and_says_so(tmp_path, monkeypatch, caplog):
    # Ruling R33: after `docker compose down -v` the database is empty and the good backups are in backups/; an
    # automatic backup of nothing, at every start, would push them out. The banner still says when the last one was.
    runtime, runner, _ = fake_runtime(tmp_path)
    runner.has_project = False
    order = runner.events
    monkeypatch.setattr(cli, "print_banner", lambda **banner: order.append(f"banner {banner['last_backup']}"))

    with caplog.at_level(logging.WARNING):
        code = cli.serve(parsed("serve"), runtime, run=lambda app, **options: order.append("run"))

    assert code == 0
    assert order == ["lock", "banner None", "run", "unlock"]                    # no dump, and the server starts
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings == ["the automatic backup was skipped because the database holds no project yet"]
    assert not (tmp_path / "backups").exists()


def test_serve_banner_of_an_empty_database_shows_the_last_backup_that_exists(tmp_path, capsys):
    runtime, runner, _ = fake_runtime(tmp_path)
    runner.has_project = False
    (tmp_path / "backups").mkdir()
    (tmp_path / "backups" / "auto-20261011-090000Z.dump").write_bytes(b"x")       # from the good times

    cli.serve(parsed("serve"), runtime, run=lambda app, **options: None)

    assert "último backup: 2026-10-11 09:00 UTC" in capsys.readouterr().out
    assert [path.name for path in (tmp_path / "backups").iterdir()] == ["auto-20261011-090000Z.dump"]


def test_serve_on_an_empty_real_database_makes_no_backup_and_needs_no_tool(
        empty_database_url, tmp_path, monkeypatch, capsys, caplog, served):
    # The whole path on a real database, which `main` has just migrated and which holds no project: pg_dump is never
    # started (so this passes where it is not installed), nothing is made in backups/, and the banner says "nenhum".
    use_environment(monkeypatch, environment_for(empty_database_url, tmp_path))
    monkeypatch.setenv("PATH", "")                                         # a pg_dump that is started would not be found

    with caplog.at_level(logging.WARNING):
        assert main(["serve"]) == 0

    assert len(served) == 1
    assert "último backup: nenhum" in capsys.readouterr().out
    assert not (tmp_path / "backups").exists()
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == [
        "the automatic backup was skipped because the database holds no project yet"]


def test_serve_holds_the_lock_for_as_long_as_the_server_runs_and_lets_it_go_when_it_stops(tmp_path, capsys):
    runtime, runner, _ = fake_runtime(tmp_path)
    while_serving = []

    def run(app, **options):
        while_serving.append(list(runner.events))
        raise KeyboardInterrupt                                       # Ctrl+C, or docker compose stop

    code = cli.serve(parsed("serve"), runtime, run=run)

    assert code == 0 and "Stopped." in capsys.readouterr().out
    assert "lock" in while_serving[0] and "unlock" not in while_serving[0]          # held while the server serves
    assert runner.events[-1] == "unlock"


def test_serve_lets_the_lock_go_also_when_the_server_fails(tmp_path):
    runtime, runner, _ = fake_runtime(tmp_path)

    def run(app, **options):
        raise OSError("address already in use")

    with pytest.raises(OSError, match="address already in use"):
        cli.serve(parsed("serve"), runtime, run=run)

    assert runner.events[-1] == "unlock"


def test_serve_goes_on_when_the_automatic_backup_fails_and_the_banner_says_nenhum(tmp_path, capsys, caplog):
    runtime, runner, _ = fake_runtime(tmp_path)
    runner.dump_failure = BackupFailed("the backup could not be made: pg_dump is not installed")
    served = []

    with caplog.at_level(logging.WARNING):
        code = cli.serve(parsed("serve"), runtime, run=lambda app, **options: served.append(app))

    assert code == 0 and len(served) == 1                                  # the server runs all the same
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1 and "pg_dump is not installed" in warnings[0]      # one line, and it says why
    assert "último backup: nenhum" in capsys.readouterr().out
    assert runner.events[-1] == "unlock"


def test_serve_banner_shows_the_last_backup_that_did_work_when_this_one_fails(tmp_path, capsys):
    runtime, runner, backups = fake_runtime(tmp_path)
    (tmp_path / "backups").mkdir()
    (tmp_path / "backups" / "auto-20261011-090000Z.dump").write_bytes(b"x")       # yesterday's, which worked
    runner.dump_failure = BackupFailed("the backup could not be made: No space left on device")

    cli.serve(parsed("serve"), runtime, run=lambda app, **options: None)

    assert "último backup: 2026-10-11 09:00 UTC" in capsys.readouterr().out         # an old date: the sign


def test_serve_refuses_to_start_when_another_server_runs_and_does_nothing_else(tmp_path, capsys):
    runtime, runner, _ = fake_runtime(tmp_path)
    runner.running = True
    served = []

    code = cli.serve(parsed("serve"), runtime, run=lambda app, **options: served.append(app))

    assert code == 2 and served == []                                      # "the program could not start"
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1
    assert "docker compose stop annotator" in captured.err
    assert captured.out == ""                                              # no banner
    assert runner.events == ["lock refused"]                               # and no backup: the lock comes first
    assert not (tmp_path / "backups").exists()


def test_serve_refuses_to_start_when_another_server_holds_the_lock(database_url, db, tmp_path, monkeypatch, capsys,
                                                                   served):
    # The same on a real database, with a real second connection that holds the lock (the other server).
    use_environment(monkeypatch, environment_for(database_url, tmp_path))
    other_server = PgBackupRunner(settings_for_database(database_url), db)

    with other_server.hold_server_lock() as taken:
        assert taken is True
        code = main(["serve"])
        still_held = other_server.server_running()

    assert code == 2 and served == []
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1
    assert "docker compose stop annotator" in captured.err
    assert captured.out == "" and not (tmp_path / "backups").exists()
    assert still_held                                                      # the other server did not lose its lock
    assert other_server.server_running() is False                          # and it is free when that server is gone


def test_serve_makes_a_real_automatic_backup_before_the_banner_and_lets_the_lock_go(
        pg_tools, empty_database_url, data_root, tmp_path, monkeypatch, capsys, served):
    from annotator.application.projects import ProjectRequest
    from annotator.infrastructure.migrate import upgrade

    environment = environment_for(empty_database_url, tmp_path)
    environment["ANNOTATOR_DATA_ROOT"] = str(data_root)
    use_environment(monkeypatch, environment)
    engine = make_engine(empty_database_url)
    try:                                                     # the database holds a project: only then is it backed up
        upgrade(engine)
        bootstrap.build_services(settings_for_database(empty_database_url, data_root=data_root), engine).projects.create(
            ProjectRequest("plain", "plain/images"))
    finally:
        engine.dispose()

    assert main(["serve"]) == 0

    [dump] = (tmp_path / "backups").iterdir()
    stamp = re.fullmatch(r"auto-(\d{8}-\d{6})Z\.dump", dump.name)[1]
    made = datetime.strptime(stamp, "%Y%m%d-%H%M%S")
    assert f"último backup: {made:%Y-%m-%d %H:%M} UTC" in capsys.readouterr().out
    assert subprocess.run(["pg_restore", "--list", str(dump)], capture_output=True, check=False).returncode == 0
    assert main(["serve"]) == 0                                            # the lock was let go: a second start works
    assert len(served) == 2


# --------------------------------------------------------------------------- serve: the automatic backup every 24 hours
#
# Ruling R35. Under `restart: unless-stopped`, with Docker Desktop started at login, the server can run for weeks
# without a restart, so a backup made only when it starts could leave weeks of the expert's work in the database alone.
# So `serve` starts a thread that makes the automatic backup again every AUTO_BACKUP_INTERVAL (24 hours), by the rules
# of the one at start. Nobody waits a day here: the thread is handed its interval and the event that stops it, and
# these tests give it a hundredth of a second.

QUICKLY = 0.01          # seconds: the interval of the thread in these tests
PATIENCE = 10.0         # seconds: the longest a test waits for the thread (it needs milliseconds)


def wait_for(condition: Callable[[], bool], patience: float = PATIENCE) -> bool:
    """Wait until ``condition()`` is true, looking every millisecond: whether it was, within ``patience`` seconds."""
    deadline = time.monotonic() + patience
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.001)
    return True


class CountingBackups:
    """What the thread is handed in these tests: it counts the automatic backups it is asked for.

    Each is made by ``inner``, a real ``Backups``, when there is one. ``asked`` is set once ``enough`` have been asked
    for. The first ``failing`` calls raise, as a bug inside ``auto_backup`` would (the real one never raises: it turns
    every failure into one warning, and the thread must survive even if that ever changes).
    """

    def __init__(self, inner: Backups | None = None, *, enough: int = 3, failing: int = 0):
        self.inner = inner
        self.enough = enough
        self.failing = failing
        self.calls = 0
        self.asked = threading.Event()

    def auto_backup(self) -> dict | None:
        self.calls += 1
        try:
            if self.calls <= self.failing:
                raise RuntimeError(f"a bug in the automatic backup (call {self.calls})")
            return None if self.inner is None else self.inner.auto_backup()
        finally:
            if self.calls >= self.enough:
                self.asked.set()


def warnings_of(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


def test_the_automatic_backup_comes_every_24_hours_by_default():
    from annotator.application.backups import AUTO_BACKUP_INTERVAL

    assert AUTO_BACKUP_INTERVAL == 24 * 3600
    for command in (cli.start_automatic_backups, cli.serve):
        defaults = {name: parameter.default for name, parameter in inspect.signature(command).parameters.items()}
        assert AUTO_BACKUP_INTERVAL in defaults.values(), command.__name__


def test_the_thread_makes_the_automatic_backup_again_and_again():
    backups, stop = CountingBackups(enough=3), threading.Event()

    thread = cli.start_automatic_backups(backups, stop, interval=QUICKLY)
    try:
        assert backups.asked.wait(PATIENCE)                       # three of them, one every interval
    finally:
        stop.set()
        thread.join(PATIENCE)

    assert not thread.is_alive()
    assert thread.daemon                                          # it never keeps the program alive by itself


def test_the_thread_stops_as_soon_as_its_event_is_set():
    # With the real interval: a thread that waited it out would stop a day later.
    backups, stop = CountingBackups(), threading.Event()
    thread = cli.start_automatic_backups(backups, stop)
    began = time.monotonic()

    stop.set()
    thread.join(PATIENCE)

    assert not thread.is_alive() and time.monotonic() - began < PATIENCE
    assert backups.calls == 0                                     # it was waiting: no backup was made on the way out


def test_an_exception_inside_auto_backup_does_not_kill_the_thread(caplog):
    backups, stop = CountingBackups(enough=3, failing=2), threading.Event()

    with caplog.at_level(logging.WARNING):
        thread = cli.start_automatic_backups(backups, stop, interval=QUICKLY)
        try:
            assert backups.asked.wait(PATIENCE)                   # a third call, after two that raised
        finally:
            stop.set()
            thread.join(PATIENCE)

    warnings = warnings_of(caplog)
    assert len(warnings) == 2                                      # one line for each failure, and it says what it was
    assert all("\n" not in warning and "a bug in the automatic backup" in warning for warning in warnings)


def test_the_thread_skips_an_empty_database_every_time_too(tmp_path, caplog):
    # Ruling R33 holds for every automatic backup, not only the one at start: while the database holds no project,
    # nothing is dumped and nothing is pruned, so a stack left running empty after `down -v` cannot push the good
    # backups out day after day either.
    runner = FakeBackupRunner()
    runner.has_project = False
    backups = CountingBackups(Backups(runner, tmp_path / "backups", FixedClock(MOMENT)), enough=3)
    stop = threading.Event()

    with caplog.at_level(logging.WARNING):
        thread = cli.start_automatic_backups(backups, stop, interval=QUICKLY)
        try:
            assert backups.asked.wait(PATIENCE)
        finally:
            stop.set()
            thread.join(PATIENCE)

    assert runner.events == [] and not (tmp_path / "backups").exists()        # nothing dumped, nothing made
    assert set(warnings_of(caplog)) == {"the automatic backup was skipped because the database holds no project yet"}
    assert len(warnings_of(caplog)) == backups.calls >= 3                    # and said, once each time


def test_serve_starts_the_thread_after_the_start_up_backup_and_does_not_wait_for_it(tmp_path, monkeypatch):
    runtime, runner, _ = fake_runtime(tmp_path)
    order = runner.events
    monkeypatch.setattr(cli, "print_banner", lambda **banner: order.append("banner"))
    before = set(threading.enumerate())
    serving = []

    def run(app, **options):
        # The server serves: the thread is there already, waiting for its first day, and serve did not wait for it.
        serving.extend(thread for thread in threading.enumerate() if thread not in before)
        order.append("run")

    assert cli.serve(parsed("serve"), runtime, run=run) == 0

    [thread] = serving
    assert thread.daemon
    thread.join(PATIENCE)
    assert not thread.is_alive()                         # serve set its event when the server stopped: it ended
    assert order == ["lock", "dump auto-20261012-181500Z.dump", "banner", "run", "unlock"]    # no day went by


def test_serve_makes_the_automatic_backup_again_and_again_while_it_serves(tmp_path):
    runtime, runner, _ = fake_runtime(tmp_path)
    before = set(threading.enumerate())
    serving = []

    def run(app, **options):
        serving.extend(thread for thread in threading.enumerate() if thread not in before)
        assert wait_for(lambda: len(runner.dumped) >= 3)            # the one at start, and two more meanwhile

    assert cli.serve(parsed("serve"), runtime, run=run, backup_interval=QUICKLY) == 0
    for thread in serving:
        thread.join(PATIENCE)

    # The one at start comes first; then automatic ones again (the test's clock stands still, hence -2, -3); and the
    # thread never touches the server's lock, which is serve's alone.
    dumps = [event for event in runner.events if event.startswith("dump ")]
    assert runner.events[:2] == ["lock", "dump auto-20261012-181500Z.dump"]
    assert dumps[1:3] == ["dump auto-20261012-181500Z-2.dump", "dump auto-20261012-181500Z-3.dump"]
    assert (runner.events.count("lock"), runner.events.count("unlock")) == (1, 1)


# --------------------------------------------------------------------------- backup


def test_backup_command_prints_the_path_and_nothing_else(tmp_path, capsys):
    runtime, runner, _ = fake_runtime(tmp_path)

    code = cli.backup(parsed("backup"), runtime)

    path = tmp_path / "backups" / "manual-20261012-181500Z.dump"
    assert code == 0 and capsys.readouterr().out == f"{path}\n"            # for a script to take
    assert path.is_file() and runner.events == ["dump manual-20261012-181500Z.dump"]


def test_backup_command_that_fails_is_one_line_on_stderr_and_exit_1(database_url, tmp_path, monkeypatch, capsys):
    # (through main: the error is raised by the use case and told by __main__, as for every command)
    use_environment(monkeypatch, environment_for(database_url, tmp_path))
    monkeypatch.setenv("PATH", "")                           # pg_dump cannot be found

    assert main(["backup"]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error: the backup could not be made: pg_dump") and captured.err.count("\n") == 1
    assert captured.out == ""
    assert not (tmp_path / "backups").exists() or list((tmp_path / "backups").iterdir()) == []      # nothing left behind


# --------------------------------------------------------------------------- restore


@pytest.fixture
def with_a_backup(tmp_path, monkeypatch):
    """``fake_runtime`` with a backup in the folder: ``(runtime, runner, backups)``.

    The program runs in ``tmp_path``, as the container runs in ``/app``, so that ``backups/<file>``, the way the README
    writes the file of a restore, is the file in the folder.
    """
    runtime, runner, backups = fake_runtime(tmp_path)
    (tmp_path / "backups").mkdir()
    (tmp_path / "backups" / BACKUP).write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    return runtime, runner, backups


@pytest.mark.parametrize("answer", ["", "restore", "yes", "y", "no", "RESTORE please", "Restore", "RESTORE!"])
def test_restore_asks_for_restore_and_stops_on_anything_else(tmp_path, with_a_backup, capsys, answer):
    runtime, runner, _ = with_a_backup
    asked = []

    code = cli.restore(parsed("restore", f"backups/{BACKUP}"), runtime,
                       ask=lambda prompt: asked.append(prompt) or answer)

    assert code == 1
    assert asked == ["Type RESTORE to continue: "]
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1 and "nothing was changed" in captured.err
    assert runner.restored == [] and runner.dumped == []                   # not even the safety backup
    assert [path.name for path in (tmp_path / "backups").iterdir()] == [BACKUP]


@pytest.mark.parametrize("answer", ["RESTORE", "  RESTORE  "])
def test_restore_goes_on_when_restore_is_typed(tmp_path, with_a_backup, answer):
    runtime, runner, _ = with_a_backup

    code = cli.restore(parsed("restore", f"backups/{BACKUP}"), runtime, ask=lambda prompt: answer)

    assert code == 0 and runner.restored == [tmp_path / "backups" / BACKUP]


def test_restore_without_anybody_to_answer_does_not_restore(tmp_path, with_a_backup, capsys):
    # `docker compose run -T`, or a script: standard input is closed, and input() raises EOFError.
    runtime, runner, _ = with_a_backup

    def nobody(prompt):
        raise EOFError

    assert cli.restore(parsed("restore", f"backups/{BACKUP}"), runtime, ask=nobody) == 1

    assert runner.restored == [] and "nothing was changed" in capsys.readouterr().err


def test_restore_with_yes_does_not_ask(tmp_path, with_a_backup, capsys):
    runtime, runner, _ = with_a_backup

    def nobody_is_asked(prompt):
        raise AssertionError("--yes must not ask")

    code = cli.restore(parsed("restore", f"backups/{BACKUP}", "--yes"), runtime, ask=nobody_is_asked)

    assert code == 0 and runner.restored == [tmp_path / "backups" / BACKUP]
    assert runner.events == ["lock", "dump pre-restore-20261012-181500Z.dump", f"restore {BACKUP}", "unlock"]


def test_restore_tells_what_it_did_and_what_to_do_next(tmp_path, with_a_backup, capsys):
    runtime, runner, _ = with_a_backup

    cli.restore(parsed("restore", BACKUP, "--yes"), runtime)

    out = capsys.readouterr().out
    assert BACKUP in out
    assert str(tmp_path / "backups" / "pre-restore-20261012-181500Z.dump") in out        # the way back, if it was a mistake
    assert out.rstrip().endswith("docker compose start annotator")                       # and the next step, last


def test_restore_says_what_it_will_replace_before_it_asks(tmp_path, with_a_backup, capsys):
    runtime, runner, _ = with_a_backup
    said_before_asking = []

    cli.restore(parsed("restore", BACKUP), runtime,
                ask=lambda prompt: said_before_asking.append(capsys.readouterr().out) or "RESTORE")

    [said] = said_before_asking
    assert BACKUP in said and "2026-10-12 10:00 UTC" in said               # which backup, and when it was made
    assert "pre-restore" in said                                           # that what is there is saved first


def test_restore_refuses_before_it_asks_when_the_server_runs(tmp_path, with_a_backup):
    runtime, runner, _ = with_a_backup
    runner.running = True

    def nobody_is_asked(prompt):
        raise AssertionError("a person must not be asked to confirm what cannot be done")

    with pytest.raises(ServerRunning):
        cli.restore(parsed("restore", BACKUP), runtime, ask=nobody_is_asked)

    assert runner.restored == [] and runner.dumped == []


def test_restore_refuses_before_it_asks_a_file_that_is_not_a_backup(tmp_path, with_a_backup):
    runtime, runner, _ = with_a_backup

    def nobody_is_asked(prompt):
        raise AssertionError("a person must not be asked to confirm what cannot be done")

    with pytest.raises(UnknownBackup):
        cli.restore(parsed("restore", "backups/notes.txt"), runtime, ask=nobody_is_asked)

    assert runner.restored == [] and runner.dumped == []


def test_restore_while_a_server_runs_is_one_line_and_exit_1(database_url, db, tmp_path, monkeypatch, capsys):
    # On a real database, through main: the lock is held by a second connection, as a running server holds it.
    use_environment(monkeypatch, environment_for(database_url, tmp_path))
    (tmp_path / "backups").mkdir()
    (tmp_path / "backups" / BACKUP).write_bytes(b"x")
    server = PgBackupRunner(settings_for_database(database_url), db)

    with server.hold_server_lock() as taken:
        assert taken is True
        code = main(["restore", f"backups/{BACKUP}", "--yes"])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and captured.err.count("\n") == 1
    assert "docker compose stop annotator" in captured.err and captured.out == ""
    assert [path.name for path in (tmp_path / "backups").iterdir()] == [BACKUP]      # no safety backup: nothing was touched


def test_backup_then_restore_through_the_commands_brings_the_work_back(
        pg_tools, empty_database_url, data_root, tmp_path, monkeypatch, capsys):
    from annotator.application.projects import ProjectRequest
    from annotator.infrastructure.migrate import upgrade

    environment = environment_for(empty_database_url, tmp_path)
    environment["ANNOTATOR_DATA_ROOT"] = str(data_root)
    use_environment(monkeypatch, environment)
    engine = make_engine(empty_database_url)
    try:
        upgrade(engine)
        services = bootstrap.build_services(settings_for_database(empty_database_url, data_root=data_root), engine)
        services.projects.create(ProjectRequest("tiny", "tiny/images", "tiny/boxes.json", "tiny/splits.json",
                                                TINY_QUEUE_ORDER))
        services.labels.create("tiny", "Cárie", "pai")
        services.work.open("tiny", "img_a", "pai")
        drawn = services.annotating.create("tiny", "img_a", "pai", client_uuid="u1", mask_png=png_of([[True] * 9] * 9),
                                           offset_xy=(60, 55), label_id=1)

        assert main(["backup"]) == 0
        saved = Path(capsys.readouterr().out.strip())                     # the path the command printed
        assert saved.parent == tmp_path / "backups" and saved.is_file()

        services.annotating.delete("tiny", drawn["annotation_id"], drawn["version"], "pai")      # a mistake
        assert services.work.image("tiny", "img_a")["annotations"] == []

        assert main(["restore", str(saved), "--yes"]) == 0

        out = capsys.readouterr().out
        assert "docker compose start annotator" in out
        [back] = services.work.image("tiny", "img_a")["annotations"]
        assert back["annotation_id"] == drawn["annotation_id"] and back["deleted"] is False        # the annotation is back
        [safety] = [path for path in (tmp_path / "backups").iterdir() if path.name.startswith("pre-restore-")]
        assert safety.is_file() and str(safety) in out                      # and the way back from this restore
        assert PgBackupRunner(settings_for_database(empty_database_url), engine).server_running() is False   # lock let go
    finally:
        engine.dispose()


# --------------------------------------------------------------------------- python -m annotator


def run_module(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run ``python -m annotator ...`` in a fresh process, as the image does, with no setting in its environment."""
    environment = {name: value for name, value in os.environ.items() if not is_a_setting(name)}
    return subprocess.run([sys.executable, "-m", "annotator", *args], cwd=cwd, env=environment,
                          capture_output=True, text=True, check=False)


def test_python_dash_m_annotator_runs_the_command(tmp_path):
    result = run_module("--help", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert all(command in result.stdout for command in COMMANDS)


def test_the_package_is_found_when_run_from_the_folder_that_contains_it():
    # On the Mac, the commands of the README are run from the repository root, which holds a plain folder called
    # annotator/ (the sub-project). Python must not mistake that folder for the package (it would give an empty
    # "namespace package" and skip annotator/__init__.py); the pyproject.toml setting package-dir keeps that from
    # happening. (In the Docker image the sub-project is /app, and the folder above it is /.)
    repo_root = Path(__file__).resolve().parents[2]
    shown = subprocess.run([sys.executable, "-c", "import annotator; print(annotator.__file__)"],
                           cwd=repo_root, capture_output=True, text=True, check=False)
    assert shown.stdout.strip().endswith("__init__.py"), shown.stdout + shown.stderr

    result = run_module("serve", "--help", cwd=repo_root)
    assert result.returncode == 0, result.stderr
    assert "serve" in result.stdout

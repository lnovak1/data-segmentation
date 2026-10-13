"""Tests for the command line, ``python -m annotator`` (``annotator/__main__.py`` and ``annotator/interfaces/cli.py``).

What is checked here is the start-up, in the order ``main`` runs it:

* the command line is read first, so a missing command is a usage error and ``--help`` needs no settings at all;
* a setting that is missing or wrong, or a database that does not answer, is one line on stderr and status 2;
* ``serve`` waits for the database, builds its tables, prints the banner and hands the app to the web server, on
  0.0.0.0:8765;
* an error of a command (a rule that refused it) is one line on stderr and status 1;
* ``export`` writes the project's COCO file and prints its path (and fails in one line when it cannot);
* ``backup`` and ``restore`` are there, with their arguments, and say that they are not available yet.

Most tests call ``main(argv)`` directly: it is quick, and ``capsys`` reads what it prints. ``main`` reads the
settings from the environment, as the program does in its container, so each test sets the environment it wants
(``use_environment``) and nothing of the shell that runs the tests leaks in. The web server is never started:
``serve`` is given a ``run`` that records its call instead (the fixture ``served``). Two tests start a real
``python -m annotator`` in another process, to prove that the entry point works the way the image runs it.

The text of the banner has its own tests (``test_banner.py``).
"""

import functools
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.engine import make_url

from annotator import bootstrap
from annotator.__main__ import main
from annotator.application.errors import ProjectBroken
from annotator.domain.errors import UnknownProject
from annotator.infrastructure import database
from annotator.infrastructure.database import make_engine
from annotator.interfaces import cli
from annotator.interfaces.cli import build_parser

from conftest import TEST_ADMIN_PASSCODE, TEST_DATABASE_ENV, TEST_PASSCODE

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


@pytest.mark.parametrize("argv", [["backup"], ["restore", "backups/x.dump"]])
def test_backup_and_restore_are_not_available_yet(argv, capsys):
    # (The step of the rebuild that brings these commands replaces their handlers, and their case here.)
    arguments = build_parser().parse_args(argv)

    assert arguments.handler(arguments, None) == 1
    captured = capsys.readouterr()
    assert "not available yet" in captured.err and argv[0] in captured.err
    assert captured.err.count("\n") == 1 and captured.out == ""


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

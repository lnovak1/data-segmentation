"""Tests for the backup routes of the admin API (annotator.interfaces.web.admin_api), over PostgreSQL and a real folder.

The admin screen's Backups panel calls two routes (spec 7.2), and they are tested the way the panel uses them, through a
``TestClient`` in front of the whole app, wired by the composition root over the test database::

    POST /api/admin/backups     -> {file, kind, created_at, bytes}      back the database up now (a manual backup)
    GET  /api/admin/backups     -> [{file, kind, created_at, bytes}]    the backups, newest first

Two kinds of test, because the answers of the routes and the work of ``pg_dump`` are two things:

* **With the real tools** (``pg_tools``): a backup is made and listed, and the file is a real dump. These fail when
  ``pg_dump`` is not installed (``conftest.py``); the Docker image of the tests has it.
* **With a fake runner** (``fakes.FakeBackupRunner``, in place of ``services.backups``'s own): the HTTP side, which needs
  no tool. What the answers are when a tool or the disk says no (500 ``backup_failed`` with the words and no path), that
  the body decides nothing, that nothing is kept by the browser.

That the routes are the admin's (the expert's cookie is refused) and that a write must say it is JSON are tested for
every admin route together in ``test_web_admin_api.py``, and again here for these two. What the use case does (names,
retention) is ``test_application_backups.py``'s, and the runner's ``test_infrastructure_pg_backup.py``'s.
"""

import re
import subprocess
import warnings
from datetime import datetime, timezone

import pytest

with warnings.catch_warnings():
    # Starlette 1.x would like its TestClient to run on the `httpx2` package and says so when it
    # finds `httpx`, the package that pyproject.toml lists for the tests. The warning is about
    # which package is installed, not about this code. Delete this block when the test
    # dependency is changed to httpx2.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from annotator.application.backups import Backups
from annotator.application.errors import BackupFailed
from annotator.interfaces.web import login

from conftest import TEST_ADMIN_PASSCODE, TEST_PASSCODE
from fakes import FakeBackupRunner, FixedClock

ADMIN = "/api/admin"
BACKUPS = f"{ADMIN}/backups"
NAME = re.compile(r"manual-\d{8}-\d{6}Z(-\d+)?\.dump")
MOMENT = datetime(2026, 10, 12, 18, 15, 0, tzinfo=timezone.utc)
FIRST = "manual-20261012-181500Z.dump"
KEYS = {"file", "kind", "created_at", "bytes"}


@pytest.fixture(autouse=True)
def no_pause_after_a_wrong_passcode(monkeypatch):
    """A wrong passcode is answered after a pause (a second), and every login waits for its turn; these tests do
    not try wrong passcodes (``test_web_app.py`` does), so the pause is taken away."""
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0)


@pytest.fixture
def admin(app):
    """A browser stand-in for the app, logged in as the admin. It keeps its cookies, as a browser does."""
    with TestClient(app) as browser:
        response = browser.post("/api/admin/login", json={"passcode": TEST_ADMIN_PASSCODE})
        assert response.status_code == 200, response.text
        yield browser


@pytest.fixture
def expert(app):
    with TestClient(app) as browser:
        response = browser.post("/api/login", json={"passcode": TEST_PASSCODE, "annotator": "pai"})
        assert response.status_code == 200, response.text
        yield browser


@pytest.fixture
def runner(services, test_settings) -> FakeBackupRunner:
    """The backups of the app over a fake runner and a clock that stands still: files are named after 18:15:00 UTC.

    ``services`` is the object the app holds, so putting the fake use case in it is what the routes use. The folder is
    the settings' ``backups_dir`` (in ``tmp_path``, not made yet).
    """
    runner = FakeBackupRunner()
    services.backups = Backups(runner, test_settings.backups_dir, FixedClock(MOMENT))
    return runner


def back_up(browser, **body):
    """``POST /api/admin/backups`` as the panel sends it: a JSON body with nothing to say."""
    return browser.post(BACKUPS, json=body)


# --------------------------------------------------------------------------- with the real tools


def test_back_up_now_then_list(pg_tools, admin, test_settings):
    made = back_up(admin)

    assert made.status_code == 200
    answer = made.json()
    assert set(answer) == KEYS and answer["kind"] == "manual" and NAME.fullmatch(answer["file"])
    on_disk = test_settings.backups_dir / answer["file"]
    assert answer["bytes"] == on_disk.stat().st_size > 0
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.000\+00:00", answer["created_at"])
    assert subprocess.run(["pg_restore", "--list", str(on_disk)], capture_output=True, check=False).returncode == 0

    listed = admin.get(BACKUPS)

    assert listed.status_code == 200 and listed.json() == [answer]
    again = back_up(admin).json()                                           # a second one, in the same second or not
    assert [item["file"] for item in admin.get(BACKUPS).json()][0] == again["file"]       # newest first
    assert len(admin.get(BACKUPS).json()) == 2 and again["file"] != answer["file"]


def test_backup_routes_need_the_admin(app, expert):
    with TestClient(app) as stranger:
        for browser in (expert, stranger):                                   # the expert's cookie is no cookie here
            for method in ("POST", "GET"):
                response = browser.request(method, BACKUPS, json={})

                assert response.status_code == 401, (method, response.text)
                assert response.json()["error"] == "unauthorized"


def test_the_backup_write_must_say_it_is_json(admin, runner):
    # A form on another site cannot send JSON (spec 7.3), so the write is refused before the route is called.
    for attempt in ({}, {"data": {"kind": "auto"}}, {"content": b"{}", "headers": {"Content-Type": "text/plain"}}):
        response = admin.request("POST", BACKUPS, **attempt)

        assert response.status_code == 415 and response.json()["error"] == "unsupported_media_type"
    assert runner.dumped == []                                                # nothing was backed up


# --------------------------------------------------------------------------- the answers (a fake runner)


def test_back_up_now_answers_with_the_new_file_and_the_list_shows_it(admin, runner, test_settings):
    made = back_up(admin)

    assert made.status_code == 200
    assert made.json() == {"file": FIRST, "kind": "manual", "created_at": "2026-10-12T18:15:00.000+00:00",
                           "bytes": len(runner.content)}
    assert (test_settings.backups_dir / FIRST).read_bytes() == runner.content
    assert admin.get(BACKUPS).json() == [made.json()]


def test_the_list_is_empty_before_the_first_backup_and_newest_first_after(admin, runner, test_settings):
    assert admin.get(BACKUPS).json() == []

    older = test_settings.backups_dir
    older.mkdir()
    (older / "auto-20261012-090000Z.dump").write_bytes(b"x")
    (older / "pre-restore-20261011-230000Z.dump").write_bytes(b"yy")
    first, second = back_up(admin).json(), back_up(admin).json()

    assert [item["file"] for item in admin.get(BACKUPS).json()] == [
        second["file"], first["file"], "auto-20261012-090000Z.dump", "pre-restore-20261011-230000Z.dump"]
    assert [item["kind"] for item in admin.get(BACKUPS).json()] == ["manual", "manual", "auto", "pre-restore"]
    assert (first["file"], second["file"]) == (FIRST, "manual-20261012-181500Z-2.dump")      # never overwritten


def test_the_body_decides_nothing_it_may_be_empty_or_say_what_it_likes(admin, runner):
    # The body is there to say that the request is JSON (the middleware insists). A client cannot choose the kind of
    # the backup: an "auto" one would prune the automatic backups.
    assert back_up(admin).status_code == 200
    assert back_up(admin, kind="auto", file="evil.dump", include_unfinished=True).json()["kind"] == "manual"
    assert admin.post(BACKUPS, headers={"Content-Type": "application/json"}).status_code == 200      # no body at all
    assert {item["kind"] for item in admin.get(BACKUPS).json()} == {"manual"}


def test_nothing_of_the_backups_is_kept_by_the_browser(admin, runner):
    assert back_up(admin).headers.get_list("cache-control") == ["no-store"]
    assert admin.get(BACKUPS).headers.get_list("cache-control") == ["no-store"]


# --------------------------------------------------------------------------- when a tool or the disk says no


def test_a_backup_that_fails_is_500_backup_failed_with_the_tools_words_and_no_path(admin, runner, test_settings):
    runner.dump_failure = BackupFailed("the backup could not be made: pg_dump: error: connection to server failed")

    response = back_up(admin)

    assert response.status_code == 500
    answer = response.json()
    assert answer["error"] == "backup_failed"
    assert answer["message"] == "the backup could not be made: pg_dump: error: connection to server failed"
    assert str(test_settings.backups_dir) not in answer["message"]
    assert response.headers.get_list("cache-control") == ["no-store"]
    assert admin.get(BACKUPS).json() == []


def test_a_folder_that_cannot_be_written_is_500_backup_failed_with_the_systems_words_and_no_path(
        admin, runner, test_settings, unwritable):
    test_settings.backups_dir.mkdir()
    unwritable(test_settings.backups_dir)

    response = back_up(admin)

    assert response.status_code == 500
    answer = response.json()
    assert answer["error"] == "backup_failed" and "Permission denied" in answer["message"]
    assert str(test_settings.backups_dir) not in answer["message"] and "/" not in answer["message"]
    assert list(test_settings.backups_dir.iterdir()) == []                   # nothing left behind


def test_the_same_request_works_once_the_folder_can_be_written_again(admin, runner, test_settings, unwritable):
    test_settings.backups_dir.mkdir()
    unwritable(test_settings.backups_dir)
    assert back_up(admin).status_code == 500
    test_settings.backups_dir.chmod(0o700)                                    # (the fixture puts it back at the end anyway)

    assert back_up(admin).status_code == 200
    assert len(admin.get(BACKUPS).json()) == 1


def test_a_listing_that_cannot_be_read_is_500_backup_failed_too(admin, runner, test_settings, unreadable):
    test_settings.backups_dir.mkdir()
    (test_settings.backups_dir / FIRST).write_bytes(b"x")
    unreadable(test_settings.backups_dir)

    response = admin.get(BACKUPS)

    assert response.status_code == 500 and response.json()["error"] == "backup_failed"
    assert "Permission denied" in response.json()["message"]
    assert str(test_settings.backups_dir) not in response.json()["message"]

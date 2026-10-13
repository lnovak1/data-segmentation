"""Tests for the web foundation (annotator.interfaces.web): the app, its two logins, its sessions and its errors.

The app is tested the way the iPad and the admin's browser use it, through a ``TestClient`` (a browser stand-in
that keeps cookies), but over fakes and with test-only routes. ``create_app`` is given use cases built over the
in-memory fakes (``fakes.py``, ``application_support.UseCases``) and one router of this file, ``probes``, whose
routes exist to be asked about:

    GET /api/whoami           the annotator of the session, as ``request.state.annotator`` has it
    GET /api/who              {"role", "annotator"} of the session (and the same at /api/admin/who)
    GET /api/admin/ping       {}: an admin route
    GET /api/adminish         {}: an expert route whose name starts like the admin's prefix
    POST|PUT|PATCH|DELETE /api/admin/write
                              {}: admin routes that change something and have no body, like "delete a project"
    GET|HEAD /api/admin/read  {}: an admin route that only reads
    GET /api/picture          a picture, whose route asks the browser to keep it
    GET /api/mistakes/<kind>  raises one error of the table, to see the answer it becomes
    GET /api/bugs/<kind>      raises an error that is in no table, to see that it is a failure of the server
    GET /api/explode          raises, with a secret in the message
    POST /api/upload          wants a multipart form, to see that nobody reads a stranger's upload
    GET/POST /api/labels/<p>  the use cases, reached through ``app.state.services``, with their own errors
    POST /api/finish/<p>/<i>  a use case that refuses with the ids of the boxes that are left

The real routes of the expert API are tested where they are, over PostgreSQL. What is tested here is everything
that is *around* a route and the same for all of them: who may ask, how the session is made, kept and renewed,
how a login is paced, what an error looks like, what the browser may keep, which file is served. Most tests are
v1's ``test_api.py`` ones (the section on login and sessions, the client files, the shape of errors) with the
same HTTP checks, now over the two roles; the tests about the admin, the roles and the health check are new.

The fixtures, all of this module:

    services    the use cases over the fakes, and a health check the test can switch off (``health``)
    client      an app over them, nobody logged in yet
    logged_in   the same client after ``POST /api/login`` (annotator "pai")
    admin       the same client after ``POST /api/admin/login``

The pause after a wrong passcode is a second; the tests that only need the 401 do not wait for it (an autouse
fixture sets it to 0), and the tests of the pause set it again.
"""

import asyncio
import dataclasses
import hmac
import json
import time
import typing
import warnings
from collections.abc import Callable
from http.cookies import SimpleCookie
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import httpx
import pytest
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

with warnings.catch_warnings():
    # Starlette 1.x would like its TestClient to run on the `httpx2` package and says so when it
    # finds `httpx`, the package that pyproject.toml lists for the tests. The warning is about
    # which package is installed, not about this code. Delete this block when the test
    # dependency is changed to httpx2.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from annotator.application.backups import Backups
from annotator.application.errors import (
    ApplicationError,
    BackupFailed,
    CropTooLarge,
    ExportFailed,
    ImageFileMissing,
    LabelTaken,
    LabelTooSimilar,
    ProjectBroken,
    ProjectProblems,
    ServerRunning,
    UnknownBackup,
    UnknownExport,
    UnreadableImage,
    UnsupportedImage,
)
from annotator.application.export import Exports
from annotator.application.services import Services
from annotator.domain.errors import (
    DomainError,
    EmptyMask,
    InvalidLabelName,
    InvalidMask,
    InvalidPath,
    InvalidProjectName,
    InvalidQueueOrder,
    LabelExists,
    LabelInUse,
    LabelLimit,
    LabelNearMatch,
    ProjectExists,
    ProjectHasWork,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownLabel,
    UnknownProject,
    UnresolvedBoxes,
    VersionConflict,
)
from annotator.infrastructure.secrets import read_secret
from annotator.interfaces.web import app as web_app
from annotator.interfaces.web import errors, login, sessions
from annotator.interfaces.web.sessions import (
    ADMIN,
    ADMIN_MAX_AGE,
    EXPERT,
    EXPERT_MAX_AGE,
    make_token,
    read_token,
)

from application_support import UseCases, projects  # noqa: F401  (projects is a pytest fixture)
from fakes import clock, data, display, store  # noqa: F401  (pytest fixtures)

PASSCODE = "1234"
ADMIN_PASSCODE = "admin-pass"
SECRET = b"s" * 32
HOUR = 3600
DAY = 86400
DEFAULT_PAUSE = login.WRONG_PASSCODE_DELAY    # read before the autouse fixture below sets it to 0


@pytest.fixture(autouse=True)
def no_pause_after_a_wrong_passcode(monkeypatch):
    """A wrong passcode is answered after a pause (a second); the tests that only need the 401
    do not wait for it. The tests of the pause itself set it again."""
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0)


# --------------------------------------------------------------------------- the routes made for the tests

# A label as the use cases show it, and a second one, for the errors that carry views of labels.
CARIE = {"label_id": 1, "name": "Cárie", "color": "#e6194b", "n_uses": 3}
CARIES = {"label_id": 2, "name": "Cáries", "color": "#3cb44b", "n_uses": 0}

# The report of a check that found a problem, as ``ProjectProblems`` carries it (``views.report_view``).
PROBLEMS_REPORT = {"name": "tiny", "images": 0, "boxes": 0, "groups": [], "queue_order": [],
                   "problems": ["images folder: 'tiny/nowhere' is not a folder in the data folder"], "warnings": []}

# Every row of the error table (``errors.DOMAIN_ERRORS``): a name, how to make the error, the status and the
# code of its answer and the keys the answer carries beside "error" and "message".
MISTAKES = [
    # something that is not there
    ("unknown_image", lambda: UnknownImage("zz"), 404, "unknown_image", {}),
    ("unknown_annotation", lambda: UnknownAnnotation(999), 404, "unknown_annotation", {}),
    ("unknown_box", lambda: UnknownBox("img_a_b99"), 404, "unknown_box", {}),
    ("unknown_label", lambda: UnknownLabel(99), 404, "unknown_label", {}),
    ("unknown_project", lambda: UnknownProject("nope"), 404, "unknown_project", {}),
    ("project_broken", lambda: ProjectBroken("tiny", "'tiny/images' is not a folder"), 404, "project_broken", {}),
    ("file_missing", lambda: ImageFileMissing("tiny/images/img_a.png"), 404, "file_missing", {}),
    # input that cannot be accepted
    ("empty_mask", EmptyMask, 422, "empty_mask", {}),
    ("invalid_mask", InvalidMask, 422, "invalid_mask", {}),
    ("invalid_label", InvalidLabelName, 422, "invalid_label", {}),
    ("unreadable_image", UnreadableImage, 422, "unreadable_image", {}),
    ("unsupported_image", UnsupportedImage, 422, "unsupported_image", {}),
    ("crop_too_large", CropTooLarge, 422, "crop_too_large", {}),
    # the admin's: a path the data folder refuses, and a project name or a queue order that breaks its rule
    ("invalid_path", lambda: InvalidPath("'plain/images' is not a path inside the data folder"), 422,
     "invalid_path", {}),
    ("invalid_project_name", InvalidProjectName, 422, "invalid_request", {}),
    ("invalid_queue_order", InvalidQueueOrder, 422, "invalid_request", {}),
    # the work was changed by someone else, or the rules do not allow it
    ("version_conflict", lambda: VersionConflict(3), 409, "version_conflict", {"current_version": 3}),
    ("exists", lambda: LabelTaken(CARIE), 409, "exists", {"label": CARIE}),
    ("near_match", lambda: LabelTooSimilar([CARIES, CARIE]), 409, "near_match",
     {"candidates": [CARIES, CARIE]}),
    ("in_use", LabelInUse, 409, "in_use", {}),
    ("limit", LabelLimit, 409, "limit", {}),
    ("unresolved_boxes", lambda: UnresolvedBoxes(["img_a_b00", "img_a_b01"]), 409, "unresolved_boxes",
     {"box_ids": ["img_a_b00", "img_a_b01"]}),
    # the admin's: a project that exists, a project with work in it (the codes of the labels' rows, for a project),
    # and a request that has problems, which carries the report of the check
    ("project_exists", lambda: ProjectExists("Tiny"), 409, "exists", {}),
    ("project_has_work", ProjectHasWork, 409, "in_use", {}),
    ("project_problems", lambda: ProjectProblems(PROBLEMS_REPORT), 409, "project_problems",
     {"report": PROBLEMS_REPORT}),
    # the export's: a file that is not one of the project's exports (the generic "not_found" of a missing thing),
    # and a folder that cannot be written (a failure of the server's disk, with the system's words)
    ("unknown_export", lambda: UnknownExport("tiny", "x.json"), 404, "not_found", {}),
    ("export_failed", lambda: ExportFailed("the export could not be written: Permission denied"), 500,
     "export_failed", {}),
    # the backups': a disk or a tool that said no (500, with the words), a restore that waits for the server to be
    # stopped (409), and a file that is not one of the backups (the same generic "not_found" as an export)
    ("backup_failed", lambda: BackupFailed("the backup could not be made: pg_dump is not installed"), 500,
     "backup_failed", {}),
    ("server_running", ServerRunning, 409, "server_running", {}),
    ("unknown_backup", lambda: UnknownBackup("x.dump"), 404, "not_found", {}),
]
MAKE_MISTAKE = {name: make for name, make, *_ in MISTAKES}

# Errors that are in no table. A bug that raises one of these must be a failure of the server (500), not be
# taken for a mistake of the client.
BUGS: dict[str, Callable[[], Exception]] = {
    "key_error": lambda: KeyError("img_a"),
    "value_error": lambda: ValueError("not a number"),
    "lookup_error": lambda: LookupError("not there"),
    "os_error": lambda: OSError("disk"),
    "file_not_found": lambda: FileNotFoundError(2, "No such file or directory", "/secret/place/img_a.png"),
    "zero_division": lambda: ZeroDivisionError("division by zero"),
}

probes = APIRouter()


class NewLabel(BaseModel):
    name: str
    force: bool = False


@probes.get("/whoami")
def whoami(request: Request) -> str:
    return request.state.annotator


@probes.get("/who")
@probes.get("/admin/who")
def who(request: Request) -> dict:
    return {"role": request.state.role, "annotator": request.state.annotator}


@probes.get("/admin/ping")
def ping() -> dict:
    return {}


@probes.get("/adminish")
def adminish() -> dict:
    # An expert route whose name starts like the admin's prefix: it is not under it.
    return {}


@probes.api_route("/admin/write", methods=["POST", "PUT", "PATCH", "DELETE"])
def admin_write() -> dict:
    # An admin route that changes something and has no body, like "delete this project" or "back up now":
    # there is nothing in the request for FastAPI to refuse, so whatever refuses a form is not the route's.
    return {}


@probes.api_route("/admin/read", methods=["GET", "HEAD"])
def admin_read() -> dict:
    # An admin route that only reads (a list, a download).
    return {}


@probes.get("/mistakes/{kind}")
def mistake(kind: str):
    raise MAKE_MISTAKE[kind]()


@probes.get("/bugs/{kind}")
def bug(kind: str):
    raise BUGS[kind]()


@probes.get("/explode")
def explode():
    raise RuntimeError("boom: a secret detail")


@probes.post("/upload")
def upload(mask: Annotated[UploadFile, File()], meta: Annotated[str, Form()]) -> dict:
    return {}


@probes.get("/picture")
def picture() -> Response:
    # A route that asks for the browser to keep its answer: NoStore must change that.
    return Response(b"\x89PNG not really", media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@probes.get("/labels/{project}")
def list_labels(project: str, request: Request) -> list[dict]:
    return request.app.state.services.labels.list(project)


@probes.post("/labels/{project}")
def create_label(project: str, body: NewLabel, request: Request) -> dict:
    return request.app.state.services.labels.create(project, body.name, request.state.annotator,
                                                    force=body.force)


@probes.post("/finish/{project}/{image}")
def finish_image(project: str, image: str, request: Request) -> dict:
    return request.app.state.services.work.finish(project, image, request.state.annotator)


# A router that tries to answer for the app's own routes.
usurper = APIRouter()


@usurper.post("/login")
def fake_login() -> dict:
    return {"usurper": True}


@usurper.get("/health")
def fake_health() -> dict:
    return {"status": "usurper"}


# --------------------------------------------------------------------------- the app and its fixtures


class Health:
    """The health check of the fake services: ``answers`` is what ``is_healthy()`` says. A test sets it."""

    def __init__(self) -> None:
        self.answers = True

    def __call__(self) -> bool:
        return self.answers


@pytest.fixture
def health() -> Health:
    return Health()


@pytest.fixture
def services(store, data, clock, display, health) -> Services:  # noqa: F811  (the fixtures of fakes.py)
    """The use cases over the fakes, as the container the app is made from."""
    cases = UseCases(store, data, clock, display)
    return Services(projects=cases.setup, labels=cases.labels, work=cases.work, annotating=cases.annotating,
                    is_healthy=health)


def build_app(services, *, secret=SECRET, passcode=PASSCODE, admin_passcode=ADMIN_PASSCODE, routers=(probes,)):
    """A new app over ``services``, with the test routes."""
    return web_app.create_app(services, passcode=passcode, admin_passcode=admin_passcode, secret=secret,
                              routers=routers)


def open_client(services, *, routers=(probes,), **options) -> TestClient:
    """A browser stand-in for a new app. Use it as ``with open_client(...) as c``.

    The keywords that ``build_app`` takes (``secret``, ``passcode``, ``admin_passcode``) go to the app; the
    others (``raise_server_exceptions``...) to the ``TestClient``.
    """
    app_options = {name: options.pop(name) for name in ("secret", "passcode", "admin_passcode") if name in options}
    return TestClient(build_app(services, routers=routers, **app_options), **options)


def log_in(test_client, annotator="pai", passcode=PASSCODE):
    """``POST /api/login``; the client keeps the cookie that comes back."""
    response = test_client.post("/api/login", json={"passcode": passcode, "annotator": annotator})
    assert response.status_code == 200, response.text
    return response


def log_in_admin(test_client, passcode=ADMIN_PASSCODE):
    """``POST /api/admin/login``; the client keeps the cookie that comes back."""
    response = test_client.post("/api/admin/login", json={"passcode": passcode})
    assert response.status_code == 200, response.text
    return response


def token_in(test_client, cookie_name):
    """The token that the client holds in a cookie. (The cookie jar keeps the quotes that ``Set-Cookie`` puts
    around a value with an ``=`` in it; the server takes them off when it reads the cookie, so this does too.)"""
    return test_client.cookies.get(cookie_name).strip('"')


def assert_a_private_session_cookie(response, name, max_age):
    """The one cookie that ``response`` sets is ``name``: no script can read it, only this site makes the
    browser send it, it lasts ``max_age`` seconds, it goes with every path, and it is not marked Secure."""
    cookies = SimpleCookie(response.headers["set-cookie"])       # (the value is sent in quotes)
    assert list(cookies) == [name]
    cookie = cookies[name]
    assert cookie["httponly"]                      # a script on the page cannot read it
    assert cookie["samesite"].lower() == "lax"     # and other sites cannot make the browser send it
    assert cookie["max-age"] == str(max_age)
    assert cookie["path"] == "/"                   # the whole site, as v1's cookie did
    assert not cookie["secure"]                    # the LAN address is plain http
    assert not cookie["domain"]                    # only this host


@pytest.fixture
def client(services):
    with open_client(services) as test_client:
        yield test_client


@pytest.fixture
def logged_in(client):
    log_in(client)
    return client


@pytest.fixture
def admin(client):
    log_in_admin(client)
    return client


async def attempt(browser, passcode, started, *, as_admin=False):
    """One login: the response, and the seconds since ``started`` when it came."""
    if as_admin:
        response = await browser.post("/api/admin/login", json={"passcode": passcode})
    else:
        response = await browser.post("/api/login", json={"passcode": passcode, "annotator": "pai"})
    return response, time.perf_counter() - started


def run_logins(app, plan):
    """Run the async function ``plan(browser, started)`` against ``app`` without a network.

    The attempts of one plan share the app and one event loop, so they really overlap, as the
    requests of several connections do on the server.
    """
    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as browser:
            return await plan(browser, time.perf_counter())

    return asyncio.run(run())


# --------------------------------------------------------------------------- the container


def test_services_hold_the_four_use_cases_and_the_health_question(services, health):
    assert [field.name for field in dataclasses.fields(Services)] == [
        "projects", "labels", "work", "annotating", "is_healthy", "exports", "backups"]
    assert services.is_healthy() is True
    health.answers = False
    assert services.is_healthy() is False
    # A Services made without them has no export and no backups. (The composition root wires both,
    # ``bootstrap.build_services``: ``test_infrastructure_coco.py`` and ``test_infrastructure_pg_backup.py`` run it.)
    assert services.exports is None and services.backups is None


def test_the_export_and_backup_use_cases_are_typed_in_the_services():
    # Each is its use case or nothing: a Services made for a test of the web layer over fakes has neither.
    hints = typing.get_type_hints(Services)
    assert hints["exports"] == Exports | None
    assert hints["backups"] == Backups | None


def test_the_health_question_cannot_be_forgotten(services):
    with pytest.raises(TypeError, match="is_healthy"):
        Services(projects=services.projects, labels=services.labels, work=services.work,
                 annotating=services.annotating)


# --------------------------------------------------------------------------- login for everything


def test_api_requires_login(client):
    assert client.get("/api/whoami").status_code == 401


@pytest.mark.parametrize("passcode", ["", "   "])
def test_an_app_without_a_passcode_is_refused_not_left_open(services, passcode):
    # With a blank passcode, "nothing" would log anybody in: as an expert, and as the admin.
    with pytest.raises(ValueError, match="passcode"):
        build_app(services, passcode=passcode)
    with pytest.raises(ValueError, match="admin passcode"):
        build_app(services, admin_passcode=passcode)


# Every kind of path: a route of each role, the bare prefix of the admin, a path that is no route at all. None
# may answer without a login. (The middleware answers before routing, so a path that is no route is a 401 for a
# stranger too: the ones here that are not routes of this app have the shape of the expert API's.)
PROTECTED = [
    ("GET", "/api/whoami"),
    ("GET", "/api/who"),
    ("POST", "/api/upload"),
    ("GET", "/api/labels/tiny"),
    ("POST", "/api/labels/tiny"),
    ("GET", "/api/admin/ping"),
    ("GET", "/api/admin/who"),
    ("GET", "/api/admin"),                      # the prefix itself is an admin path too
    ("GET", "/api/admin/not/a/route"),
    ("GET", "/api/not/a/route"),
    ("PUT", "/api/projects/tiny/labels"),
    ("DELETE", "/api/projects/tiny/annotations/1"),
    ("GET", "/api/health/anything"),            # only /api/health itself is open
    ("GET", "/api/login/"),                     # and so is only /api/login: not a path that starts like it
]


@pytest.mark.parametrize("method, url", PROTECTED)
def test_every_api_route_but_login_needs_the_session(client, method, url):
    response = client.request(method, url)

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"
    assert isinstance(response.json()["message"], str)
    assert "set-cookie" not in response.headers


def test_a_refusal_says_which_login_to_use(client):
    expert = client.get("/api/whoami").json()["message"]
    admin_message = client.get("/api/admin/ping").json()["message"]

    assert "POST /api/login" in expert and "/admin/" not in expert
    assert "POST /api/admin/login" in admin_message


def test_the_three_open_routes_need_no_session(client):
    # (a wrong passcode is an answer from the route itself, not the "log in first" refusal)
    expert = client.post("/api/login", json={"passcode": "nope", "annotator": "pai"})
    assert expert.status_code == 401 and expert.json()["error"] == "wrong_passcode"
    admin_login = client.post("/api/admin/login", json={"passcode": "nope"})
    assert admin_login.status_code == 401 and admin_login.json()["error"] == "wrong_passcode"
    assert client.get("/api/health").status_code == 200


def test_the_open_routes_are_open_whatever_the_method(client):
    # The middleware looks at the path and not at the method: a wrong method on an open path is a "no such
    # thing" or a "not that way", never the "log in first" that a stranger gets everywhere else.
    for method, url in [("GET", "/api/login"), ("PUT", "/api/login"), ("DELETE", "/api/admin/login"),
                        ("GET", "/api/admin/login"), ("POST", "/api/health"), ("PUT", "/api/health")]:
        response = client.request(method, url)
        assert response.status_code in (404, 405), (method, url)
        assert response.json()["error"] in ("not_found", "method_not_allowed"), (method, url)


def test_the_apps_own_routes_cannot_be_taken_over_by_a_router(services):
    # The login and the health check are added first, so the first route that fits is always theirs.
    with open_client(services, routers=(usurper, probes)) as test_client:
        answer = test_client.post("/api/login", json={"passcode": "nope", "annotator": "pai"})
        assert answer.status_code == 401 and answer.json()["error"] == "wrong_passcode"
        assert test_client.get("/api/health").json() == {"status": "ok"}


def test_login_is_checked_before_anything_is_read(client):
    # A body that could not be read at all. If the server read it before looking at the cookie,
    # the answer would be about the body (400 or 422); it is the refusal to talk to a stranger.
    broken = {"content": b"--x\r\nnot a part", "headers": {"content-type": "multipart/form-data; boundary=nothing"}}

    stranger = client.post("/api/upload", **broken)
    assert stranger.status_code == 401

    log_in(client)          # the same request, with a session, is a complaint about the body
    assert client.post("/api/upload", **broken).status_code in (400, 422)


def test_wrong_passcode_is_401(client):
    response = client.post("/api/login", json={"passcode": "0000", "annotator": "pai"})

    assert response.status_code == 401
    assert response.json()["error"] == "wrong_passcode"
    assert "set-cookie" not in response.headers
    assert client.get("/api/whoami").status_code == 401          # and nobody was logged in


# --------------------------------------------------------------------------- guessing the passcode is slow


def test_a_wrong_passcode_is_answered_only_after_a_pause(client, monkeypatch):
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0.3)

    started = time.perf_counter()
    response = client.post("/api/login", json={"passcode": "0000", "annotator": "pai"})
    waited = time.perf_counter() - started

    assert response.status_code == 401
    assert waited >= 0.25        # (not 0.3: a timer may fire a little early, by its resolution)


def test_the_pause_is_one_second_and_the_right_passcode_does_not_wait(client, monkeypatch):
    assert DEFAULT_PAUSE == 1.0
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 5)

    started = time.perf_counter()
    log_in(client)
    assert time.perf_counter() - started < 2


def test_guessing_is_limited_to_one_passcode_per_delay_however_many_connections(services, monkeypatch):
    # Four connections guess at once. If each of them only waited for its own delay they would all
    # be answered after one delay, and a few hundred connections would try a few hundred
    # passcodes a second. They have to take turns, so N guesses take N delays.
    delay, guesses = 0.15, 4
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", delay)
    app = build_app(services)

    async def plan(browser, started):
        return await asyncio.gather(*(attempt(browser, f"wrong-{n}", started)
                                      for n in range(guesses)))

    answers = run_logins(app, plan)

    assert [response.status_code for response, _ in answers] == [401] * guesses
    assert all(response.json()["error"] == "wrong_passcode" for response, _ in answers)
    for turn, (_, seconds) in enumerate(sorted(answers, key=lambda answer: answer[1]), start=1):
        assert seconds >= turn * delay - 0.05       # the n-th answer comes n delays after the start


def test_the_right_passcode_waits_for_its_turn_behind_the_guesses_that_came_first(services, monkeypatch):
    # If the passcode were looked at at once and only the WRONG answers were held back, a program
    # that sends a thousand guesses together would have the right one answered immediately, and
    # the delay would slow down nothing. So a guess waits for its turn *before* it is looked at.
    delay = 0.15
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", delay)
    app = build_app(services)

    async def plan(browser, started):
        wrong = [asyncio.ensure_future(attempt(browser, f"wrong-{n}", started)) for n in range(3)]
        await asyncio.sleep(0.1)                            # the three are in line by now
        right = await attempt(browser, PASSCODE, started)   # and the right one comes after them
        await asyncio.gather(*wrong)
        return right

    response, seconds = run_logins(app, plan)

    assert response.status_code == 200 and "set-cookie" in response.headers
    assert seconds >= 3 * delay - 0.05                      # not before the three before it


def test_a_right_passcode_is_answered_at_once_when_nobody_is_in_line(client, monkeypatch):
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0.3)
    client.post("/api/login", json={"passcode": "0000", "annotator": "pai"})   # a typo, answered

    started = time.perf_counter()
    log_in(client)                                          # the turn of the typo is over

    assert time.perf_counter() - started < 0.15


def test_a_full_line_turns_attempts_away_without_looking_at_the_passcode(services, monkeypatch):
    # The line of waiting attempts has a limit, or a flood would make the server hold more and
    # more of them. Past it an attempt is refused (429) without being looked at: even the
    # right passcode is. The clock stands still here, so that the line does not move meanwhile.
    clock_now = {"now": 1000.0}
    monkeypatch.setattr(login, "clock", lambda: clock_now["now"])
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0.01)
    app = build_app(services)
    in_line = login.MAX_PENDING_LOGINS + 1            # the one whose turn it is, and those waiting

    async def plan(browser, started):
        wrong = [asyncio.ensure_future(attempt(browser, f"wrong-{n}", started))
                 for n in range(in_line)]
        give_up = time.perf_counter() + 5                   # (a broken line must fail, not hang)
        while app.state.next_login_turn < 1000.0 + in_line * 0.01 - 1e-9:
            assert time.perf_counter() < give_up, "the attempts did not all get into line"
            await asyncio.sleep(0.005)                      # until all of them are in line
        turned_away = await attempt(browser, PASSCODE, started)
        answered = await asyncio.gather(*wrong)
        clock_now["now"] += 10                              # the line has emptied
        let_in = await attempt(browser, PASSCODE, started)
        return turned_away, answered, let_in

    (turned_away, _), answered, (let_in, _) = run_logins(app, plan)

    assert turned_away.status_code == 429
    assert turned_away.json()["error"] == "too_many_attempts"
    assert turned_away.json()["retry_after"] == 1
    assert "set-cookie" not in turned_away.headers          # the right passcode, and no session
    assert [response.status_code for response, _ in answered] == [401] * in_line
    assert let_in.status_code == 200


def test_login_turns_are_booked_one_delay_apart_and_the_line_has_a_limit(monkeypatch):
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 2.0)
    line = SimpleNamespace(next_login_turn=0.0)
    book = login.book_a_turn

    assert book(line, 50.0) == 0.0          # nobody in line: looked at at once ...
    assert book(line, 50.0) == 2.0          # ... the next one 2 s after it ...
    assert book(line, 50.5) == 3.5          # ... and the next 2 s after that (at 54.0)
    assert book(line, 60.0) == 0.0          # a line that has emptied starts again at once

    line = SimpleNamespace(next_login_turn=0.0)
    waits = [book(line, 100.0) for _ in range(login.MAX_PENDING_LOGINS + 1)]
    assert waits == [2.0 * place for place in range(login.MAX_PENDING_LOGINS + 1)]
    before = line.next_login_turn
    assert book(line, 100.0) is None                # one more than the line takes ...
    assert line.next_login_turn == before           # ... and it does not take a place


def test_login_is_not_slowed_down_when_the_delay_is_zero(services, monkeypatch):
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0)
    app = build_app(services)

    async def plan(browser, started):
        return await asyncio.gather(*(attempt(browser, "wrong", started) for _ in range(30)),
                                    attempt(browser, PASSCODE, started))

    answers = run_logins(app, plan)

    assert [response.status_code for response, _ in answers] == [401] * 30 + [200]


def test_the_clock_that_paces_the_logins_is_the_monotonic_one(monkeypatch):
    # It only goes forward, whatever happens to the computer's own time, so a line of attempts is never let
    # through at once because the clock was set back.
    monkeypatch.setattr(time, "monotonic", lambda: 123.5)
    monkeypatch.setattr(time, "time", lambda: 999_999.0)

    assert login.clock() == 123.5


# --------------------------------------------------------------------------- the admin login


def test_the_admin_login_sets_the_admin_cookie(client):
    response = log_in_admin(client)

    assert response.json() == {}
    assert response.headers["set-cookie"].startswith("annot_admin=")
    assert_a_private_session_cookie(response, "annot_admin", max_age=12 * HOUR)     # and no expert's cookie
    assert client.get("/api/admin/ping").json() == {}


def test_the_admin_passcode_may_come_with_stray_spaces(client):
    log_in_admin(client, passcode="  admin-pass ")
    assert client.get("/api/admin/ping").status_code == 200


def test_the_admin_cookie_holds_a_token_of_the_admin_role(client):
    log_in_admin(client)

    token = token_in(client, "annot_admin")
    assert read_token(token, ADMIN, SECRET, time.time(), max_age=60) == "admin"
    assert read_token(token, EXPERT, SECRET, time.time(), max_age=60) is None


@pytest.mark.parametrize("body", [{}, {"passcode": 12345678}, {"passcode": None}, {"pass": "admin-pass"}, []])
def test_the_admin_login_needs_a_passcode_as_text(client, body):
    response = client.post("/api/admin/login", json=body)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"


def test_the_experts_passcode_does_not_open_the_admin_and_back(client):
    wrong_there = client.post("/api/admin/login", json={"passcode": PASSCODE})
    wrong_here = client.post("/api/login", json={"passcode": ADMIN_PASSCODE, "annotator": "pai"})

    assert wrong_there.status_code == wrong_here.status_code == 401
    assert "set-cookie" not in wrong_there.headers and "set-cookie" not in wrong_here.headers


def test_a_wrong_admin_passcode_is_401_after_the_same_pause(client, monkeypatch):
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0.3)

    started = time.perf_counter()
    response = client.post("/api/admin/login", json={"passcode": "0000"})
    waited = time.perf_counter() - started

    assert response.status_code == 401
    assert response.json()["error"] == "wrong_passcode"
    assert "set-cookie" not in response.headers
    assert waited >= 0.25
    assert client.get("/api/admin/ping").status_code == 401         # and nobody was logged in


def test_both_logins_share_one_line(services, monkeypatch):
    # The two logins are two doors to one line. If each had a line of its own, a program could try one
    # passcode a second at each door, and the admin's passcode (the more important one) would be guessed
    # as fast as the expert's. Here four guesses, two at each door, take four delays; and a full line turns
    # away an attempt at either door.
    delay = 0.15
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", delay)

    async def interleaved(browser, started):
        return await asyncio.gather(*(attempt(browser, f"wrong-{n}", started, as_admin=n % 2 == 1)
                                      for n in range(4)))

    answers = run_logins(build_app(services), interleaved)

    assert [response.status_code for response, _ in answers] == [401] * 4
    for turn, (_, seconds) in enumerate(sorted(answers, key=lambda answer: answer[1]), start=1):
        assert seconds >= turn * delay - 0.05

    async def right_one_behind_the_guesses(browser, started):
        wrong = [asyncio.ensure_future(attempt(browser, f"wrong-{n}", started)) for n in range(3)]
        await asyncio.sleep(0.1)
        right = await attempt(browser, ADMIN_PASSCODE, started, as_admin=True)
        await asyncio.gather(*wrong)
        return right

    response, seconds = run_logins(build_app(services), right_one_behind_the_guesses)

    assert response.status_code == 200 and "annot_admin=" in response.headers["set-cookie"]
    assert seconds >= 3 * delay - 0.05      # the admin waited for the three guesses at the expert's door

    clock_now = {"now": 1000.0}
    monkeypatch.setattr(login, "clock", lambda: clock_now["now"])
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0.01)
    app = build_app(services)
    in_line = login.MAX_PENDING_LOGINS + 1

    async def full_line(browser, started):
        wrong = [asyncio.ensure_future(attempt(browser, f"wrong-{n}", started)) for n in range(in_line)]
        give_up = time.perf_counter() + 5
        while app.state.next_login_turn < 1000.0 + in_line * 0.01 - 1e-9:
            assert time.perf_counter() < give_up, "the attempts did not all get into line"
            await asyncio.sleep(0.005)
        turned_away = await attempt(browser, ADMIN_PASSCODE, started, as_admin=True)
        await asyncio.gather(*wrong)
        return turned_away

    turned_away, _ = run_logins(app, full_line)

    assert turned_away.status_code == 429 and turned_away.json()["error"] == "too_many_attempts"
    assert "set-cookie" not in turned_away.headers


# --------------------------------------------------------------------------- the login form


def test_login_sets_a_session_cookie_that_javascript_cannot_read(client):
    response = log_in(client, "Dr. João")

    assert response.json() == {"annotator": "Dr. João"}
    assert response.headers["set-cookie"].startswith("annot_session=")
    assert_a_private_session_cookie(response, "annot_session", max_age=14 * DAY)    # and no admin's cookie
    assert client.get("/api/whoami").status_code == 200


def test_the_expert_cookie_holds_a_token_of_the_expert_role(client):
    log_in(client, "Dr. João")

    token = token_in(client, "annot_session")
    assert read_token(token, EXPERT, SECRET, time.time(), max_age=60) == "Dr. João"
    assert read_token(token, ADMIN, SECRET, time.time(), max_age=60) is None


def test_the_passcode_may_come_with_stray_spaces(client):
    # A keyboard that adds a space after the word it just completed must not lock the expert out.
    log_in(client, passcode="  1234 ")


def test_the_annotator_name_is_tidied_up(client):
    assert log_in(client, "  Dr.   João \t").json() == {"annotator": "Dr. João"}


@pytest.mark.parametrize("name", ["Dr. João", "a|b", "名前", "Dr. \"João\"; x=y, z\\", "x" * 80])
def test_a_name_with_odd_characters_comes_back_through_the_cookie(client, name):
    # The token is base64, so nothing in a name can break the cookie, however much it looks like one.
    log_in(client, name)

    assert client.get("/api/whoami").json() == name
    assert client.get("/api/who").json() == {"role": "expert", "annotator": name}


def test_a_passcode_with_accents_works_and_a_wrong_one_is_a_refusal_not_a_crash(services):
    # The passcodes are compared as bytes: compare_digest refuses text that is not ASCII.
    with open_client(services, passcode="sénha çã", admin_passcode="admin-çãõ") as test_client:
        wrong = test_client.post("/api/login", json={"passcode": "senha ca", "annotator": "pai"})
        wrong_admin = test_client.post("/api/admin/login", json={"passcode": "admin-cao"})
        assert (wrong.status_code, wrong_admin.status_code) == (401, 401)

        log_in(test_client, passcode="  sénha çã ")
        log_in_admin(test_client, passcode="admin-çãõ")
        assert test_client.get("/api/whoami").json() == "pai"
        assert test_client.get("/api/admin/ping").json() == {}


def test_a_passcode_is_compared_in_constant_time(client, monkeypatch):
    # ``==`` stops at the first letter that differs, and the time it takes can be used to find a passcode a
    # letter at a time. ``hmac.compare_digest`` takes the same time whatever differs. The time cannot be seen
    # from here, so what is checked is that the comparison is that one, between the bytes of the passcodes.
    compared = []
    compare_digest = hmac.compare_digest

    def spy(first, second):
        compared.append((first, second))
        return compare_digest(first, second)

    monkeypatch.setattr(hmac, "compare_digest", spy)
    client.post("/api/login", json={"passcode": " 0000 ", "annotator": "pai"})
    client.post("/api/admin/login", json={"passcode": "admin-wrong"})

    assert compared == [(b"0000", b"1234"), (b"admin-wrong", b"admin-pass")]


@pytest.mark.parametrize("path, body", [
    ("/api/login", {"passcode": PASSCODE, "annotator": "pai"}),
    ("/api/admin/login", {"passcode": ADMIN_PASSCODE}),
])
def test_the_logins_take_only_a_body_that_says_it_is_json(client, path, body):
    # A form on another site can send a body as a form or as plain text, but not as JSON. So a login that is
    # not sent as JSON, even when its text is the right JSON, is refused, and nobody is logged in by it.
    as_a_form = client.post(path, data=body)
    as_plain_text = client.post(path, content=json.dumps(body), headers={"content-type": "text/plain"})
    with_no_type = client.post(path, content=json.dumps(body))

    for response in (as_a_form, as_plain_text, with_no_type):
        assert response.status_code == 422 and response.json()["error"] == "invalid_request"
        assert "set-cookie" not in response.headers
    assert client.post(path, json=body).status_code == 200


@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
def test_blank_annotator_is_422(client, name):
    response = client.post("/api/login", json={"passcode": PASSCODE, "annotator": name})

    assert response.status_code == 422
    assert response.json()["error"] == "invalid_annotator"
    assert "set-cookie" not in response.headers


def test_an_annotator_name_that_would_not_fit_the_cookie_is_422(client):
    assert log_in(client, "x" * 80).status_code == 200
    response = client.post("/api/login", json={"passcode": PASSCODE, "annotator": "x" * 81})
    assert response.status_code == 422 and response.json()["error"] == "invalid_annotator"


@pytest.mark.parametrize("name", ["pa\u0000i", "\u0000", "Dr. Jo\u0000ão"])
def test_a_name_with_a_nul_is_422_so_that_no_cookie_ever_carries_one(client, name):
    # The name goes into the cookie, and from there into every row of the expert's work, and PostgreSQL
    # keeps no text with the character NUL (code 0) in it: every change of such a session would fail.
    response = client.post("/api/login", json={"passcode": PASSCODE, "annotator": name})

    assert response.status_code == 422 and response.json()["error"] == "invalid_annotator"
    assert "set-cookie" not in response.headers
    assert client.get("/api/whoami").status_code == 401             # and nobody was logged in


@pytest.mark.parametrize("path, body", [
    ("/api/login", {"passcode": PASSCODE + "\u0000", "annotator": "pai"}),
    ("/api/admin/login", {"passcode": ADMIN_PASSCODE + "\u0000"}),
], ids=["expert", "admin"])
def test_a_passcode_with_a_nul_is_only_a_wrong_passcode(client, path, body):
    # A passcode is compared and kept nowhere, so a NUL makes it a wrong passcode like any other: 401,
    # after the same pause. The login's own rule holds too: the passcode comes first, and a stranger is
    # told nothing about the form of his request.
    response = client.post(path, json=body)

    assert response.status_code == 401 and response.json()["error"] == "wrong_passcode"
    assert "set-cookie" not in response.headers


@pytest.mark.parametrize("body", [
    {},
    {"passcode": PASSCODE},
    {"annotator": "pai"},
    {"passcode": 1234, "annotator": "pai"},             # the passcode is text
    {"passcode": PASSCODE, "annotator": None},
    [],
])
def test_login_needs_a_passcode_and_an_annotator_as_text(client, body):
    response = client.post("/api/login", json=body)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"


def test_a_wrong_passcode_with_a_blank_name_is_still_a_refusal_not_a_complaint(client):
    # The passcode comes first: a stranger learns nothing about the form of the request.
    response = client.post("/api/login", json={"passcode": "0000", "annotator": ""})
    assert response.status_code == 401


# --------------------------------------------------------------------------- sessions


def test_the_cookie_does_not_depend_on_the_passcode(services):
    # A random passcode may be made at every start of the server; the iPad must not have to log in
    # again each time. Only the secret (kept in the database) decides whether a cookie is good.
    first = open_client(services, passcode="111111", admin_passcode="admin-111111")
    log_in(first, passcode="111111")
    log_in_admin(first, passcode="admin-111111")
    expert_cookie, admin_cookie = token_in(first, "annot_session"), token_in(first, "annot_admin")

    second = open_client(services, passcode="222222", admin_passcode="admin-222222")
    second.cookies.set("annot_session", expert_cookie)
    second.cookies.set("annot_admin", admin_cookie)
    assert second.get("/api/whoami").status_code == 200
    assert second.get("/api/admin/ping").status_code == 200
    old_code = second.post("/api/login", json={"passcode": "111111", "annotator": "x"})
    assert old_code.status_code == 401
    old_admin_code = second.post("/api/admin/login", json={"passcode": "admin-111111"})
    assert old_admin_code.status_code == 401


def test_a_cookie_signed_with_another_secret_is_refused(services):
    stranger = open_client(services, secret=b"another secret of 32 bytes......")
    log_in(stranger)
    log_in_admin(stranger)

    ours = open_client(services)
    ours.cookies.set("annot_session", token_in(stranger, "annot_session"))
    ours.cookies.set("annot_admin", token_in(stranger, "annot_admin"))
    assert ours.get("/api/whoami").status_code == 401
    assert ours.get("/api/admin/ping").status_code == 401


def test_a_cookie_that_does_not_check_out_is_401(client):
    good = make_token(EXPERT, "pai", SECRET, time.time())
    cookies = {
        "good": good,
        "expired": make_token(EXPERT, "pai", SECRET, time.time() - 15 * 86400),
        "tampered": good[:-1] + ("0" if good[-1] != "0" else "1"),
        "garbage": "abc",
        "empty": "",
    }
    answers = {}
    for kind, value in cookies.items():
        client.cookies.clear()
        client.cookies.set("annot_session", value)
        answers[kind] = client.get("/api/whoami").status_code

    assert answers == {"good": 200, "expired": 401, "tampered": 401, "garbage": 401, "empty": 401}


def test_a_session_in_use_gets_a_new_cookie_once_its_own_is_more_than_a_day_old(client):
    # The cookie is good for 14 days. Renewed while it is used, the expert is never asked for the
    # passcode again unless the iPad goes 14 days without opening the app.
    client.cookies.set("annot_session", make_token(EXPERT, "pai", SECRET, time.time() - 2 * 86400))

    response = client.get("/api/whoami")

    assert response.status_code == 200
    assert response.json() == "pai" and response.headers["content-type"].startswith("application/json")
    header = response.headers["set-cookie"]
    assert header.startswith("annot_session=")
    assert_a_private_session_cookie(response, "annot_session", max_age=14 * DAY)   # the login's own cookie
    renewed = SimpleCookie(header)["annot_session"].value       # (the value is sent in quotes)
    assert read_token(renewed, EXPERT, SECRET, time.time(), max_age=60) == "pai"     # made just now

    client.cookies.clear()             # (the test client would keep the old one beside it)
    client.cookies.set("annot_session", renewed)
    assert client.get("/api/whoami").headers.get("set-cookie") is None       # and then left be


def test_a_session_less_than_a_day_old_is_not_sent_again(client):
    client.cookies.set("annot_session", make_token(EXPERT, "pai", SECRET, time.time() - 3600))

    response = client.get("/api/whoami")

    assert response.status_code == 200 and "set-cookie" not in response.headers


def test_an_expired_session_is_refused_not_renewed(client):
    client.cookies.set("annot_session", make_token(EXPERT, "pai", SECRET, time.time() - 15 * 86400))

    response = client.get("/api/whoami")

    assert response.status_code == 401 and "set-cookie" not in response.headers


def test_the_session_says_who_the_annotator_is(logged_in):
    log_in(logged_in, "filho")                              # logging in again replaces the cookie

    assert logged_in.get("/api/whoami").json() == "filho"


def test_the_session_says_the_role_too(client):
    log_in(client, "pai")
    log_in_admin(client)

    assert client.get("/api/who").json() == {"role": "expert", "annotator": "pai"}
    # The admin types no name: the token carries the role's own.
    assert client.get("/api/admin/who").json() == {"role": "admin", "annotator": "admin"}


# --------------------------------------------------------------------------- the two roles


def test_an_expert_cookie_does_not_open_admin_routes(logged_in):
    refused = logged_in.get("/api/admin/ping")
    assert refused.status_code == 401 and refused.json()["error"] == "unauthorized"
    assert logged_in.get("/api/admin").status_code == 401

    # Not even with the expert's token under the admin's cookie name: the role inside it is the expert's.
    # (The token is a good one, which the control shows: only its role is wrong for the door.)
    token = token_in(logged_in, "annot_session")
    assert read_token(token, EXPERT, SECRET, time.time(), EXPERT_MAX_AGE) == "pai"
    logged_in.cookies.set("annot_admin", token)
    assert logged_in.get("/api/admin/ping").status_code == 401

    assert logged_in.get("/api/whoami").status_code == 200      # the expert's own routes still work


def test_an_admin_cookie_does_not_open_expert_routes(admin):
    refused = admin.get("/api/whoami")
    assert refused.status_code == 401 and refused.json()["error"] == "unauthorized"
    assert admin.get("/api/labels/tiny").status_code == 401
    assert admin.post("/api/upload").status_code == 401

    # Not even with the admin's token under the expert's cookie name: the role inside it is the admin's.
    token = token_in(admin, "annot_admin")
    assert read_token(token, ADMIN, SECRET, time.time(), ADMIN_MAX_AGE) == "admin"
    admin.cookies.set("annot_session", token)
    assert admin.get("/api/whoami").status_code == 401

    assert admin.get("/api/admin/ping").status_code == 200      # the admin's own routes still work


def test_a_browser_can_hold_both_sessions(client):
    log_in(client, "pai")
    log_in_admin(client)

    assert client.get("/api/whoami").json() == "pai"
    assert client.get("/api/admin/ping").json() == {}


def test_a_path_that_only_starts_like_the_admins_is_the_experts(logged_in):
    # /api/admin and what is under it are the admin's; /api/adminish is not under it.
    assert logged_in.get("/api/adminish").json() == {}

    logged_in.cookies.clear()
    log_in_admin(logged_in)
    assert logged_in.get("/api/adminish").status_code == 401
    assert logged_in.get("/api/admin/ping").status_code == 200


@pytest.mark.parametrize("url", ["//api/whoami", "/api//whoami", "/API/whoami", "//api/admin/ping",
                                 "/api//admin/ping", "/api/admin//ping"])
def test_a_strange_spelling_of_a_path_does_not_get_a_stranger_into_a_route(client, url):
    # Either the middleware sorts the path (and refuses it), or it is not the path of a route at all.
    response = client.get(url)

    assert response.status_code in (401, 404)
    assert response.json()["error"] in ("unauthorized", "not_found")


def test_the_admin_session_is_not_renewed_and_ends_after_12_hours(client, monkeypatch):
    # An hour is enough to renew an expert's session here, so that the test can tell "never renewed" from
    # "not old enough yet": an expert token that old gets a new cookie, an admin token that old does not.
    monkeypatch.setattr(sessions, "RENEW_AFTER", HOUR)
    now = time.time()
    client.cookies.set("annot_session", make_token(EXPERT, "pai", SECRET, now - 11 * HOUR))
    assert "set-cookie" in client.get("/api/whoami").headers                           # (the control)

    client.cookies.clear()
    client.cookies.set("annot_admin", make_token(ADMIN, "admin", SECRET, now - 11 * HOUR))
    old_but_good = client.get("/api/admin/ping")
    assert old_but_good.status_code == 200 and "set-cookie" not in old_but_good.headers

    client.cookies.clear()
    client.cookies.set("annot_admin", make_token(ADMIN, "admin", SECRET, now - 12 * HOUR - 60))
    expired = client.get("/api/admin/ping")
    assert expired.status_code == 401 and "set-cookie" not in expired.headers

    client.cookies.clear()
    client.cookies.set("annot_admin", make_token(ADMIN, "admin", SECRET, now - 12 * HOUR + 60))
    assert client.get("/api/admin/ping").status_code == 200           # (a minute short of the 12 hours)


# --------------------------------------------------------------------------- the admin's writes say they are JSON

# The Content-Type that a request can have. ``None`` is no Content-Type header at all.
#
# A form on another site can send its body as a form (``application/x-www-form-urlencoded``,
# ``multipart/form-data``) or as plain text, and the browser lets it, but it cannot send JSON. So a write
# that says it is JSON was not sent by such a form. The list below holds what a form can send, nothing, and
# some types that only look like JSON (a type that starts like it, a parameter that mentions it).
NOT_JSON = [
    None,
    "",
    "text/plain",
    "multipart/form-data; boundary=x",
    "application/x-www-form-urlencoded",
    "application/jsonx",
    "application/json5",
    "application/json/evil",
    "application/vnd.api+json",
    "text/json",
    "text/plain; charset=application/json",
    "multipart/form-data; boundary=application/json",
]
# What JSON may look like: the case is free, and so are the parameters (a charset) and the blanks around them.
JSON = [
    "application/json",
    "application/json; charset=utf-8",
    "application/json;charset=UTF-8",
    "application/json ; charset=utf-8",
    "Application/JSON",
]
WRITES = ["POST", "PUT", "PATCH", "DELETE"]


def with_type(content_type):
    """The headers of a request whose Content-Type is ``content_type`` (``None``: it has none)."""
    return {} if content_type is None else {"content-type": content_type}


@pytest.mark.parametrize("method", WRITES)
@pytest.mark.parametrize("content_type", NOT_JSON, ids=repr)
def test_an_admin_write_that_does_not_say_it_is_json_is_refused(admin, method, content_type):
    # The routes that need the rule most have no body to refuse ("delete this project", "back up now"), and
    # FastAPI looks at the type only of a body that is there: so the rule is the middleware's, for every route.
    response = admin.request(method, "/api/admin/write", headers=with_type(content_type))

    assert response.status_code == 415
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert body["error"] == "unsupported_media_type"
    assert "application/json" in body["message"]
    assert set(body) == {"error", "message"}
    assert response.headers.get_list("cache-control") == ["no-store"]
    assert "set-cookie" not in response.headers


@pytest.mark.parametrize("method", WRITES)
@pytest.mark.parametrize("content_type", JSON, ids=repr)
def test_an_admin_write_that_says_it_is_json_goes_through(admin, method, content_type):
    response = admin.request(method, "/api/admin/write", headers=with_type(content_type))

    assert response.status_code == 200 and response.json() == {}


@pytest.mark.parametrize("method", WRITES)
def test_an_admin_write_sent_with_a_json_body_goes_through(admin, method):
    # What the admin screen's own requests look like: the client sets the type itself when it is given JSON.
    response = admin.request(method, "/api/admin/write", json={"queue_order": ["test", "train"]})

    assert response.status_code == 200 and response.json() == {}


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("content_type", NOT_JSON, ids=repr)
def test_an_admin_read_is_not_asked_for_a_json_type(admin, method, content_type):
    # A GET or a HEAD changes nothing, and a page load or a download sends no body and no type: the rule is
    # about the requests that change something.
    response = admin.request(method, "/api/admin/read", headers=with_type(content_type))

    assert response.status_code == 200


def test_the_cookie_is_checked_before_the_media_type(client):
    # A stranger is refused with the same 401 whatever he sends, so the 415 tells him nothing about the admin
    # routes. It is for a client that is logged in and has made a mistake (a script that forgot the header);
    # a client whose session has run out is told to log in first, which is the problem it has first.
    form = {"content-type": "application/x-www-form-urlencoded"}
    for method in WRITES:
        stranger = client.request(method, "/api/admin/write", headers=form)
        assert stranger.status_code == 401 and stranger.json()["error"] == "unauthorized", method

    client.cookies.set("annot_admin", make_token(ADMIN, "admin", SECRET, time.time() - 13 * HOUR))
    assert client.post("/api/admin/write", headers=form).status_code == 401             # an admin's, run out

    client.cookies.clear()
    log_in(client)
    assert client.post("/api/admin/write", headers=form).status_code == 401             # the expert's

    log_in_admin(client)
    assert client.post("/api/admin/write", headers=form).status_code == 415             # an admin's, good
    assert client.post("/api/admin/write", json={}).status_code == 200


def test_the_rule_holds_for_every_path_under_the_admins_even_one_that_is_no_route(admin):
    # The middleware answers before routing, as it does for the 401: no route can forget the rule, and a path
    # that is not a route yet is no exception.
    plain = {"content-type": "text/plain"}
    assert admin.post("/api/admin/not/a/route", headers=plain).status_code == 415
    assert admin.post("/api/admin", headers=plain).status_code == 415
    said_json = admin.post("/api/admin/not/a/route", json={})       # said JSON: it is only a path no route wants
    assert said_json.status_code in (404, 405)                     # (the static files answer a POST with 405)


def test_the_experts_requests_are_not_asked_for_a_json_type(logged_in, projects):
    # The rule is the admin's. The iPad posts "open", "skip" and "done" with no body and no type, and it
    # uploads its drawings as multipart; none of that may change.
    done = logged_in.post("/api/finish/plain/img_a")
    assert done.status_code == 200 and done.json() == {"image_id": "img_a", "status": "done"}

    drawing = {"mask": ("mask.png", b"png", "image/png"), "meta": (None, "{}")}
    assert logged_in.post("/api/upload", files=drawing).status_code == 200

    # a body of another kind is the route's to judge (here it is a 422), never a 415
    assert logged_in.post("/api/upload", data={"meta": "{}"}).status_code == 422
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        for content_type in NOT_JSON:
            answer = logged_in.request(method, "/api/whoami", headers=with_type(content_type))
            assert answer.status_code != 415, (method, content_type)


def test_the_admin_login_is_outside_the_rule_and_keeps_its_own_way(client):
    # It needs no cookie, so it is not one of the routes the rule is about. Its body model refuses a body that
    # does not say it is JSON, with the 422 of every request of the wrong shape (see the login tests above), and
    # JSON with a charset is fine.
    body = json.dumps({"passcode": ADMIN_PASSCODE})

    as_text = client.post("/api/admin/login", content=body, headers={"content-type": "text/plain"})
    assert as_text.status_code == 422 and as_text.json()["error"] == "invalid_request"
    assert "set-cookie" not in as_text.headers

    with_a_charset = client.post("/api/admin/login", content=body,
                                 headers={"content-type": "application/json; charset=utf-8"})
    assert with_a_charset.status_code == 200 and "annot_admin=" in with_a_charset.headers["set-cookie"]


# --------------------------------------------------------------------------- health


def test_health_needs_no_login_and_says_503_when_the_database_does_not_answer(client, health):
    ok = client.get("/api/health")
    assert ok.status_code == 200 and ok.json() == {"status": "ok"}

    health.answers = False
    unavailable = client.get("/api/health")
    assert unavailable.status_code == 503 and unavailable.json() == {"status": "unavailable"}

    for response in (ok, unavailable):
        assert response.headers.get_list("cache-control") == ["no-store"]
        assert "set-cookie" not in response.headers

    health.answers = True
    log_in(client)                                      # with a session it is the same answer
    assert client.get("/api/health").json() == {"status": "ok"}


# --------------------------------------------------------------------------- sessions and the database


def test_a_session_survives_a_new_app_on_the_same_database(db, services):
    # The server may be restarted at any time (an update, a reboot), and the iPad must not have to log in
    # again: the secret that signs the cookies is in the database, and each new app reads it from there.
    secret = read_secret(db)
    assert len(secret) == 32

    first = open_client(services, secret=secret)
    log_in(first)
    log_in_admin(first)
    expert_cookie, admin_cookie = token_in(first, "annot_session"), token_in(first, "annot_admin")
    assert first.get("/api/whoami").json() == "pai"

    # A new app that reads the secret again is a restart of the server.
    second = open_client(services, secret=read_secret(db))
    assert second.get("/api/whoami").status_code == 401             # a browser with no cookie
    second.cookies.set("annot_session", expert_cookie)
    second.cookies.set("annot_admin", admin_cookie)
    assert second.get("/api/whoami").json() == "pai"                # the iPad still has its cookie
    assert second.get("/api/admin/ping").json() == {}


# --------------------------------------------------------------------------- the client files


@pytest.fixture
def web_folder(tmp_path, monkeypatch) -> Path:
    """A web folder with a page and a script, standing in for ``annotator/web/``."""
    folder = tmp_path / "web"
    (folder / "js").mkdir(parents=True)
    (folder / "index.html").write_text("<h1>annotator</h1>", encoding="utf-8")
    (folder / "js" / "main.js").write_text("export const ready = true;", encoding="utf-8")
    monkeypatch.setattr(web_app, "WEB_DIR", folder)
    return folder


def test_the_web_folder_is_annotator_web():
    assert web_app.WEB_DIR == Path(__file__).resolve().parents[1] / "web"


def test_the_client_files_are_served_at_the_root_without_a_login(services, web_folder):
    with open_client(services) as anonymous:
        assert anonymous.get("/").text == "<h1>annotator</h1>"              # the page
        assert anonymous.get("/index.html").status_code == 200
        script = anonymous.get("/js/main.js")
        assert script.status_code == 200 and script.text == "export const ready = true;"
        assert "javascript" in script.headers["content-type"]
        assert anonymous.get("/api/whoami").status_code == 401              # the API stays closed
        missing = anonymous.get("/js/missing.js")
        assert missing.status_code == 404 and missing.json()["error"] == "not_found"


def test_the_client_files_must_be_checked_again_before_every_use(services, web_folder):
    # The page is made of ES modules with no build step. Without a Cache-Control header Safari may
    # keep some of them for days and mix old and new files after an update, so the files say
    # "no-cache": keep a copy, but ask whether it is still good before using it. The asking is
    # cheap, because the file has an ETag and an unchanged file is answered 304.
    with open_client(services) as anonymous:
        page = anonymous.get("/")
        script = anonymous.get("/js/main.js")
        assert page.headers["cache-control"] == "no-cache"
        assert script.headers["cache-control"] == "no-cache"

        again = anonymous.get("/js/main.js", headers={"If-None-Match": script.headers["etag"]})
        assert again.status_code == 304
        assert again.headers["cache-control"] == "no-cache"

        # only the files: the answers of the API have a stricter rule of their own (see below)
        log_in(anonymous)
        assert anonymous.get("/api/whoami").headers.get("cache-control") == "no-store"


def test_the_browser_is_told_to_keep_no_copy_of_any_answer_of_the_api(web_folder, logged_in):
    # No image may be stored on the iPad (spec, section 1). "no-cache" is not enough: it lets
    # Safari keep a copy on its disk and only makes it ask before using it. "no-store" forbids
    # keeping one, for the X-ray and the masks as for every other answer of the API: a picture whose
    # route asked for a copy to be kept, JSON, an error, the logins, the health check and a refusal.
    answers = {
        "a picture": logged_in.get("/api/picture"),
        "JSON": logged_in.get("/api/who"),
        "an error": logged_in.get("/api/mistakes/unknown_image"),
        "the login": log_in(logged_in),
        "the admin login": log_in_admin(logged_in),
        "an admin answer": logged_in.get("/api/admin/ping"),
        "health": logged_in.get("/api/health"),
        "a route that is none": logged_in.get("/api/not/a/route"),
    }
    logged_in.cookies.clear()
    answers["a refusal"] = logged_in.get("/api/whoami")
    answers["an admin refusal"] = logged_in.get("/api/admin/ping")

    assert answers["a picture"].status_code == 200 and answers["a refusal"].status_code == 401
    for what, response in answers.items():
        assert response.headers.get_list("cache-control") == ["no-store"], what
    # The page's own files hold no data and keep their rule: a copy, checked before each use.
    assert logged_in.get("/js/main.js").headers.get_list("cache-control") == ["no-cache"]


def test_a_file_in_the_web_folder_cannot_shadow_the_api(services, web_folder):
    (web_folder / "api").mkdir()
    (web_folder / "api" / "whoami").write_text("not the API", encoding="utf-8")

    with open_client(services) as test_client:
        assert test_client.get("/api/whoami").status_code == 401          # still the API
        log_in(test_client)
        assert test_client.get("/api/whoami").json() == "pai"


def test_the_web_folder_cannot_be_escaped(services, web_folder, tmp_path):
    (tmp_path / "secret.txt").write_text("outside the web folder", encoding="utf-8")
    with open_client(services) as test_client:
        for url in ("/../secret.txt", "/%2e%2e/secret.txt", "/js/../../secret.txt"):
            assert test_client.get(url).status_code == 404


def test_a_missing_web_folder_gives_404_not_a_crash(services, tmp_path, monkeypatch):
    # annotator/web/ may be missing (a copy of the program without it); the server must still run.
    monkeypatch.setattr(web_app, "WEB_DIR", tmp_path / "not_built_yet")
    with open_client(services) as test_client:
        assert test_client.get("/").status_code == 404
        assert test_client.get("/js/main.js").status_code == 404
        log_in(test_client)
        assert test_client.get("/api/whoami").status_code == 200


def test_the_interactive_docs_are_not_exposed(client):
    # They would answer without a login, and they load scripts from a CDN.
    for url in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(url).status_code == 404


# --------------------------------------------------------------------------- the shape of errors


# One request for each kind of failure the API can answer with.
FAILURES = [
    ("GET", "/api/mistakes/unknown_project", {}),                             # 404 from the table
    ("GET", "/api/mistakes/file_missing", {}),                                # 404 from the table
    ("GET", "/api/mistakes/invalid_label", {}),                               # 422 from the table
    ("GET", "/api/mistakes/exists", {}),                                      # 409 from the table
    ("POST", "/api/login", {"json": {}}),                                     # 422 request
    ("POST", "/api/upload", {}),                                              # 422 request
    ("PUT", "/api/whoami", {}),                                               # 405 method
    ("POST", "/api/health", {}),                                              # 405 method
    ("GET", "/api/not/a/route", {}),                                          # 404 no route
    ("GET", "/no/such/page", {}),                                             # 404 nothing there
]


@pytest.mark.parametrize("method, url, options", FAILURES)
def test_every_error_is_json_with_a_code_and_a_message(logged_in, method, url, options):
    response = logged_in.request(method, url, **options)

    assert 400 <= response.status_code < 500
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert isinstance(body["error"], str) and body["error"]
    assert isinstance(body["message"], str) and body["message"]


def test_a_request_of_the_wrong_shape_says_which_field_is_wrong(logged_in):
    response = logged_in.post("/api/login", json={"passcode": 1234})

    assert response.status_code == 422
    fields = {detail["field"] for detail in response.json()["details"]}
    assert fields == {"body.passcode", "body.annotator"}
    assert "annotator" in response.json()["message"]


def test_an_unexpected_failure_is_still_a_json_answer_without_internals(services):
    with open_client(services, raise_server_exceptions=False) as test_client:
        log_in(test_client)
        response = test_client.get("/api/explode")

    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert "secret detail" not in response.text


def test_even_the_answer_to_an_unexpected_failure_is_not_to_be_kept(services):
    # Starlette sends this answer from outside every middleware, so it is given the header itself.
    with open_client(services, raise_server_exceptions=False) as test_client:
        log_in(test_client)
        response = test_client.get("/api/explode")

    assert response.status_code == 500
    assert response.headers.get_list("cache-control") == ["no-store"]


# --------------------------------------------------------------------------- the error table


@pytest.mark.parametrize("name, make, status, code, extra", MISTAKES, ids=[row[0] for row in MISTAKES])
def test_each_mistake_of_the_table_is_its_own_answer(logged_in, name, make, status, code, extra):
    response = logged_in.get(f"/api/mistakes/{name}")

    assert response.status_code == status
    assert response.headers["content-type"].startswith("application/json")
    # The message is the error's own sentence; the answer has the two keys and the ones of its row, no more.
    assert response.json() == {"error": code, "message": str(make()), **extra}


@pytest.mark.parametrize("kind", sorted(BUGS))
def test_a_general_error_is_a_failure_of_the_server_not_a_mistake_of_the_client(services, kind):
    # Only the specific classes are in the table. A bug that raises a KeyError, a ValueError, an OSError (a
    # FileNotFoundError among them) must show as a failure of the server, not pass for a missing thing or a
    # bad request of the client.
    with open_client(services, raise_server_exceptions=False) as test_client:
        log_in(test_client)
        response = test_client.get(f"/api/bugs/{kind}")

    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert "/secret/place" not in response.text
    assert response.headers.get_list("cache-control") == ["no-store"]


def test_the_table_lists_only_specific_classes_of_the_two_families_of_errors():
    general = {Exception, LookupError, KeyError, ValueError, TypeError, OSError, FileNotFoundError, RuntimeError,
               AttributeError, DomainError, ApplicationError}
    classes = [row[0] for row in errors.DOMAIN_ERRORS]

    assert len(classes) == len(set(classes))                    # a class has one answer
    for cls in classes:
        assert cls not in general, cls
        assert issubclass(cls, (DomainError, ApplicationError)), cls
    assert {type(make()) for _, make, *_ in MISTAKES} <= set(classes)     # every row tested above is in it


# Errors that exist but are never answered as they are. The domain's two label errors carry ``Label`` objects, and
# ``LabelService`` turns them into ``LabelTaken`` and ``LabelTooSimilar``, which carry the views the screen shows
# (``application/labels.py``); those two have rows.
NEVER_ANSWERED = {LabelExists, LabelNearMatch}


def all_subclasses(cls) -> set[type]:
    """Every class below ``cls``, however deep."""
    return {found for child in cls.__subclasses__() for found in {child} | all_subclasses(child)}


def test_every_error_of_the_program_has_a_row_in_the_table_or_is_named_as_never_answered():
    # An error that somebody forgot to map would be answered as a failure of the server (500) when a use case
    # raised it: this makes the day it is added the day it is noticed. (A class that a test makes up for itself
    # is not the program's, hence the module.)
    program_errors = {cls for cls in all_subclasses(DomainError) | all_subclasses(ApplicationError)
                      if cls.__module__.startswith("annotator.")}
    in_the_table = {row[0] for row in errors.DOMAIN_ERRORS}

    assert program_errors, "no error classes found: is the search looking in the right place?"
    assert program_errors - in_the_table - NEVER_ANSWERED == set()
    assert NEVER_ANSWERED.isdisjoint(in_the_table)                        # a class is in one list or the other


def test_the_use_cases_are_reached_through_the_services_of_the_app(logged_in, projects):
    assert logged_in.get("/api/labels/tiny").json() == []

    made = logged_in.post("/api/labels/tiny", json={"name": "  Cárie   oclusal "})

    assert made.status_code == 200
    label = made.json()
    assert (label["label_id"], label["name"], label["n_uses"]) == (1, "Cárie oclusal", 0)
    assert logged_in.get("/api/labels/tiny").json() == [label]
    assert logged_in.get("/api/labels/plain").json() == []        # and the project is the one in the address


def test_what_a_use_case_refuses_becomes_the_answer_of_its_row(logged_in, projects, data):
    # The errors here are raised by the real use cases (over the fakes), not made by hand: they show that what
    # a use case raises carries what its row of the table reads (a view of the label, the ids of the boxes).
    assert logged_in.get("/api/labels/nope").status_code == 404
    assert logged_in.get("/api/labels/nope").json()["error"] == "unknown_project"

    existing = logged_in.post("/api/labels/tiny", json={"name": "caries"}).json()
    same = logged_in.post("/api/labels/tiny", json={"name": "Cáries", "force": True})
    assert same.status_code == 409 and same.json()["error"] == "exists"
    assert same.json()["label"] == existing

    close = logged_in.post("/api/labels/tiny", json={"name": "cariess"})
    assert close.status_code == 409 and close.json()["error"] == "near_match"
    assert close.json()["candidates"] == [existing]
    assert logged_in.post("/api/labels/tiny", json={"name": "cariess", "force": True}).status_code == 200

    blank = logged_in.post("/api/labels/tiny", json={"name": "  "})
    assert blank.status_code == 422 and blank.json()["error"] == "invalid_label"

    unfinished = logged_in.post("/api/finish/tiny/img_a")
    assert unfinished.status_code == 409 and unfinished.json()["error"] == "unresolved_boxes"
    assert unfinished.json()["box_ids"] == ["img_a_b00", "img_a_b01"]

    data.problems["tiny/images"] = "'tiny/images' is not a folder in the data folder"
    broken = logged_in.get("/api/labels/tiny")
    assert broken.status_code == 404 and broken.json()["error"] == "project_broken"
    assert "tiny" in broken.json()["message"] and "not a folder" in broken.json()["message"]

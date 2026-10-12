"""Tests for the HTTP API (annotator/server.py): login, sessions, every route and every error.

Almost every test talks to the API the way the iPad does, through a ``TestClient`` (a browser
stand-in that keeps cookies). The fixtures build the app over the tiny project (three images, three
boxes, see conftest.py):

    client                   an app over ``tmp_path/projects``, nobody logged in yet
    logged_in                the same client after ``POST /api/login`` (annotator "pai")
    logged_in_two_projects   a logged-in client of an app over the tiny *and* the plain project

``create_app`` registers the images of every project when it is made, as ``serve`` does, so a
test does not have to. The tests are grouped by what they check: login and sessions, the client
files, the project list, the queue and the images, the status of an image, labels, annotations,
box decisions, and then the errors and the connections taken as a whole.

Every error answer is JSON with an ``error`` code (what the client switches on) and a ``message``
(for people); the tests check the code, and only some of them the text of the message.
"""

import asyncio
import io
import itertools
import json
import logging
import time
import uuid
import warnings
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.cookies import SimpleCookie
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

with warnings.catch_warnings():
    # Starlette 1.x would like its TestClient to run on the `httpx2` package and says so when it
    # finds `httpx`, the package that pyproject.toml lists for the tests. The warning is about
    # which package is installed, not about this code. Delete this block when the test
    # dependency is changed to httpx2.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from annotator import images, server
from annotator.auth import make_session, read_session
from annotator.db import open_db
from annotator.labels import create_label
from annotator.project import create_project

PASSCODE = "1234"
SECRET = b"s" * 32
TINY = "/api/projects/tiny"
PLAIN = "/api/projects/plain"
DEFAULT_PAUSE = server.WRONG_PASSCODE_DELAY    # read before the autouse fixture below sets it to 0


@pytest.fixture(autouse=True)
def no_pause_after_a_wrong_passcode(monkeypatch):
    """A wrong passcode is answered after a pause (a second); the tests that only need the 401
    do not wait for it. The tests of the pause itself set it again."""
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", 0)


@pytest.fixture
def clock(monkeypatch):
    """A fake clock for the times of ``images`` (``done_at``...): every reading is one second
    after the one before, so "which was done last" never hangs on the same millisecond."""
    start = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)
    readings = itertools.count()
    monkeypatch.setattr(
        images, "utc_now",
        lambda: (start + timedelta(seconds=next(readings))).isoformat(timespec="milliseconds"))


@pytest.fixture
def root(tiny_project) -> Path:
    """The folder that holds the projects (``--root``)."""
    return tiny_project.dir.parent


def open_client(root, *, secret=SECRET, passcode=PASSCODE, **options) -> TestClient:
    """A browser stand-in for a new app over ``root``. Use it as ``with open_client(...) as c``."""
    return TestClient(server.create_app(root, passcode, secret), **options)


def log_in(test_client, annotator="pai", passcode=PASSCODE):
    """``POST /api/login``; the client keeps the cookie that comes back."""
    response = test_client.post("/api/login", json={"passcode": passcode, "annotator": annotator})
    assert response.status_code == 200, response.text
    return response


@pytest.fixture
def client(root):
    with open_client(root) as test_client:
        yield test_client


@pytest.fixture
def logged_in(client):
    log_in(client)
    return client


@pytest.fixture
def logged_in_two_projects(root, plain_project):
    with open_client(root) as test_client:
        log_in(test_client)
        yield test_client


def make_label(test_client, name="Cárie", project="tiny", **body):
    """Create a label through the API and return it."""
    response = test_client.post(f"/api/projects/{project}/labels", json={"name": name, **body})
    assert response.status_code == 200, response.text
    return response.json()


def multipart(meta, mask=None):
    """The ``files=`` of a request with a ``meta`` part (a dict, or text sent as it is) and,
    if given, a ``mask`` part (PNG bytes). It is how the browser's ``FormData`` is sent."""
    files = {"meta": (None, meta if isinstance(meta, str) else json.dumps(meta))}
    if mask is not None:
        files["mask"] = ("mask.png", mask, "image/png")
    return files


@pytest.fixture
def png_rect(png_of):
    """``png_rect(width, height)``: the PNG of a drawing that fills a rectangle."""
    return lambda width, height: png_of(np.ones((height, width), dtype=bool))


@pytest.fixture
def new_annotation(png_rect):
    """``new_annotation(client, label_id, box=(60, 60, 80, 80), image="img_a", project="tiny",
    **meta)``: ``POST`` the drawing of a rectangle. ``box`` is (x0, y0, x1, y1) in display pixels
    (the tiny images are shown as they are). The keywords are fields of ``meta``. Returns the
    response."""

    def post(test_client, label_id, box=(60, 60, 80, 80), *, image="img_a", project="tiny",
             **meta):
        x0, y0, x1, y1 = box
        fields = {"client_uuid": uuid.uuid4().hex, "offset_x": x0, "offset_y": y0,
                  "label_id": label_id, "unsure": False, "active_seconds": 12.0,
                  "stroke_count": 3, **meta}
        return test_client.post(f"/api/projects/{project}/images/{image}/annotations",
                                files=multipart(fields, png_rect(x1 - x0, y1 - y0)))

    return post


def image_row(cfg, image_id="img_a") -> dict:
    """One row of the images table, read with a connection of the test's own."""
    with closing(open_db(cfg)) as conn:
        return dict(conn.execute("SELECT * FROM images WHERE image_id = ?",
                                 (image_id,)).fetchone())


def blank_png(width, height) -> bytes:
    """The PNG of a picture of this size with nothing drawn on it (1 bit a pixel: it is small)."""
    buffer = io.BytesIO()
    Image.new("1", (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


async def attempt(browser, passcode, started):
    """One ``POST /api/login``: the response, and the seconds since ``started`` when it came."""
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


# --------------------------------------------------------------------------- login and sessions


def test_api_requires_login(client):
    assert client.get("/api/projects").status_code == 401


@pytest.mark.parametrize("passcode", ["", "   "])
def test_an_app_without_a_passcode_is_refused_not_left_open(root, passcode):
    # With a blank passcode, "nothing" would log anybody in.
    with pytest.raises(ValueError, match="passcode"):
        server.create_app(root, passcode, SECRET)


# Every route of the table, and a path that is no route at all: none may answer without a login.
PROTECTED = [
    ("GET", "/api/projects"),
    ("GET", f"{TINY}/queue"),
    ("GET", f"{TINY}/review"),
    ("GET", f"{TINY}/images/img_a"),
    ("GET", f"{TINY}/images/img_a/display.png"),
    ("POST", f"{TINY}/images/img_a/open"),
    ("POST", f"{TINY}/images/img_a/skip"),
    ("POST", f"{TINY}/images/img_a/done"),
    ("POST", f"{TINY}/images/img_a/heartbeat"),
    ("GET", f"{TINY}/labels"),
    ("POST", f"{TINY}/labels"),
    ("PATCH", f"{TINY}/labels/1"),
    ("DELETE", f"{TINY}/labels/1"),
    ("POST", f"{TINY}/images/img_a/annotations"),
    ("PUT", f"{TINY}/annotations/1"),
    ("DELETE", f"{TINY}/annotations/1"),
    ("PUT", f"{TINY}/annotations/1/links"),
    ("GET", f"{TINY}/annotations/1/mask.png"),
    ("POST", f"{TINY}/boxes/img_a_b00/decision"),
    ("GET", "/api/not/a/route"),
]


@pytest.mark.parametrize("method, url", PROTECTED)
def test_every_api_route_but_login_needs_the_session(client, method, url):
    response = client.request(method, url)

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"
    assert isinstance(response.json()["message"], str)


def test_login_is_the_one_api_route_that_needs_no_session(client):
    # (a wrong passcode is an answer from the route itself, not the "log in first" refusal)
    response = client.post("/api/login", json={"passcode": "nope", "annotator": "pai"})
    assert response.status_code == 401 and response.json()["error"] == "wrong_passcode"


def test_login_is_checked_before_anything_is_read(client):
    # A body that could not be read at all. If the server read it before looking at the cookie,
    # the answer would be about the body (400 or 422); it is the refusal to talk to a stranger.
    response = client.post(f"{TINY}/images/img_a/annotations", content=b"--x\r\nnot a part",
                           headers={"content-type": "multipart/form-data; boundary=nothing"})
    assert response.status_code == 401


def test_wrong_passcode_is_401(client):
    response = client.post("/api/login", json={"passcode": "0000", "annotator": "pai"})

    assert response.status_code == 401
    assert response.json()["error"] == "wrong_passcode"
    assert "set-cookie" not in response.headers
    assert client.get("/api/projects").status_code == 401          # and nobody was logged in


def test_a_wrong_passcode_is_answered_only_after_a_pause(client, monkeypatch):
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", 0.3)

    started = time.perf_counter()
    response = client.post("/api/login", json={"passcode": "0000", "annotator": "pai"})
    waited = time.perf_counter() - started

    assert response.status_code == 401
    assert waited >= 0.25        # (not 0.3: a timer may fire a little early, by its resolution)


def test_the_pause_is_one_second_and_the_right_passcode_does_not_wait(client, monkeypatch):
    assert DEFAULT_PAUSE == 1.0
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", 5)

    started = time.perf_counter()
    log_in(client)
    assert time.perf_counter() - started < 2


def test_guessing_is_limited_to_one_passcode_per_delay_however_many_connections(root, monkeypatch):
    # Four connections guess at once. If each of them only waited for its own delay they would all
    # be answered after one delay, and a few hundred connections would try a few hundred
    # passcodes a second. They have to take turns, so N guesses take N delays.
    delay, guesses = 0.15, 4
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", delay)
    app = server.create_app(root, PASSCODE, SECRET)

    async def plan(browser, started):
        return await asyncio.gather(*(attempt(browser, f"wrong-{n}", started)
                                      for n in range(guesses)))

    answers = run_logins(app, plan)

    assert [response.status_code for response, _ in answers] == [401] * guesses
    assert all(response.json()["error"] == "wrong_passcode" for response, _ in answers)
    for turn, (_, seconds) in enumerate(sorted(answers, key=lambda answer: answer[1]), start=1):
        assert seconds >= turn * delay - 0.05       # the n-th answer comes n delays after the start


def test_the_right_passcode_waits_for_its_turn_behind_the_guesses_that_came_first(
        root, monkeypatch):
    # If the passcode were looked at at once and only the WRONG answers were held back, a program
    # that sends a thousand guesses together would have the right one answered immediately, and
    # the delay would slow down nothing. So a guess waits for its turn *before* it is looked at.
    delay = 0.15
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", delay)
    app = server.create_app(root, PASSCODE, SECRET)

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
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", 0.3)
    client.post("/api/login", json={"passcode": "0000", "annotator": "pai"})   # a typo, answered

    started = time.perf_counter()
    log_in(client)                                          # the turn of the typo is over

    assert time.perf_counter() - started < 0.15


def test_a_full_line_turns_attempts_away_without_looking_at_the_passcode(root, monkeypatch):
    # The line of waiting attempts has a limit, or a flood would make the server hold more and
    # more of them. Past it an attempt is refused (429) without being looked at: even the
    # right passcode is. The clock stands still here, so that the line does not move meanwhile.
    clock = {"now": 1000.0}
    monkeypatch.setattr(server, "_clock", lambda: clock["now"])
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", 0.01)
    app = server.create_app(root, PASSCODE, SECRET)
    in_line = server.MAX_PENDING_LOGINS + 1            # the one whose turn it is, and those waiting

    async def plan(browser, started):
        wrong = [asyncio.ensure_future(attempt(browser, f"wrong-{n}", started))
                 for n in range(in_line)]
        give_up = time.perf_counter() + 5                   # (a broken line must fail, not hang)
        while app.state.next_login_turn < 1000.0 + in_line * 0.01 - 1e-9:
            assert time.perf_counter() < give_up, "the attempts did not all get into line"
            await asyncio.sleep(0.005)                      # until all of them are in line
        turned_away = await attempt(browser, PASSCODE, started)
        answered = await asyncio.gather(*wrong)
        clock["now"] += 10                                  # the line has emptied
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
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", 2.0)
    line = SimpleNamespace(next_login_turn=0.0)
    book = server._book_a_login_turn

    assert book(line, 50.0) == 0.0          # nobody in line: looked at at once ...
    assert book(line, 50.0) == 2.0          # ... the next one 2 s after it ...
    assert book(line, 50.5) == 3.5          # ... and the next 2 s after that (at 54.0)
    assert book(line, 60.0) == 0.0          # a line that has emptied starts again at once

    line = SimpleNamespace(next_login_turn=0.0)
    waits = [book(line, 100.0) for _ in range(server.MAX_PENDING_LOGINS + 1)]
    assert waits == [2.0 * place for place in range(server.MAX_PENDING_LOGINS + 1)]
    before = line.next_login_turn
    assert book(line, 100.0) is None                # one more than the line takes ...
    assert line.next_login_turn == before           # ... and it does not take a place


def test_login_is_not_slowed_down_when_the_delay_is_zero(root, monkeypatch):
    monkeypatch.setattr(server, "WRONG_PASSCODE_DELAY", 0)
    app = server.create_app(root, PASSCODE, SECRET)

    async def plan(browser, started):
        return await asyncio.gather(*(attempt(browser, "wrong", started) for _ in range(30)),
                                    attempt(browser, PASSCODE, started))

    answers = run_logins(app, plan)

    assert [response.status_code for response, _ in answers] == [401] * 30 + [200]


def test_login_sets_a_session_cookie_that_javascript_cannot_read(client):
    response = log_in(client, "Dr. João")

    assert response.json() == {"annotator": "Dr. João"}
    header = response.headers["set-cookie"]
    assert header.startswith("annot_session=")
    flags = header.lower()
    assert "httponly" in flags                     # a script on the page cannot read it
    assert "samesite=lax" in flags                 # and other sites cannot make the browser send it
    assert "max-age=1209600" in flags              # 14 days
    assert "path=/" in flags
    assert "secure" not in flags                   # the LAN address is plain http
    assert client.get("/api/projects").status_code == 200


def test_the_passcode_may_come_with_stray_spaces(client):
    # A keyboard that adds a space after the word it just completed must not lock the expert out.
    log_in(client, passcode="  1234 ")


def test_the_annotator_name_is_tidied_up(client):
    assert log_in(client, "  Dr.   João \t").json() == {"annotator": "Dr. João"}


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


def test_session_survives_app_recreation(root):
    first = open_client(root)
    log_in(first)
    cookie = first.cookies.get("annot_session")
    assert first.get("/api/projects").status_code == 200

    # A new app over the same folder and the same secret is a restart of the server.
    second = open_client(root)
    assert second.get("/api/projects").status_code == 401           # a browser with no cookie
    second.cookies.set("annot_session", cookie)
    assert second.get("/api/projects").status_code == 200           # the iPad still has its cookie


def test_the_cookie_does_not_depend_on_the_passcode(root):
    # A random passcode is made at every start of the server; the iPad must not have to log in
    # again each time. Only the secret (kept in a file) decides whether a cookie is good.
    first = open_client(root, passcode="111111")
    log_in(first, passcode="111111")
    cookie = first.cookies.get("annot_session")

    second = open_client(root, passcode="222222")
    second.cookies.set("annot_session", cookie)
    assert second.get("/api/projects").status_code == 200
    old_code = second.post("/api/login", json={"passcode": "111111", "annotator": "x"})
    assert old_code.status_code == 401


def test_a_cookie_signed_with_another_secret_is_refused(root):
    stranger = open_client(root, secret=b"another secret of 32 bytes......")
    log_in(stranger)

    ours = open_client(root)
    ours.cookies.set("annot_session", stranger.cookies.get("annot_session"))
    assert ours.get("/api/projects").status_code == 401


def test_a_cookie_that_does_not_check_out_is_401(client):
    good = make_session("pai", SECRET, time.time())
    cookies = {
        "good": good,
        "expired": make_session("pai", SECRET, time.time() - 15 * 86400),
        "tampered": good[:-1] + ("0" if good[-1] != "0" else "1"),
        "garbage": "abc",
        "empty": "",
    }
    answers = {}
    for kind, value in cookies.items():
        client.cookies.clear()
        client.cookies.set("annot_session", value)
        answers[kind] = client.get("/api/projects").status_code

    assert answers == {"good": 200, "expired": 401, "tampered": 401, "garbage": 401, "empty": 401}


def test_a_session_in_use_gets_a_new_cookie_once_its_own_is_more_than_a_day_old(client):
    # The cookie is good for 14 days. Renewed while it is used, the expert is never asked for the
    # passcode again unless the iPad goes 14 days without opening the app.
    client.cookies.set("annot_session", make_session("pai", SECRET, time.time() - 2 * 86400))

    response = client.get("/api/projects")

    assert response.status_code == 200
    header = response.headers["set-cookie"]
    assert header.startswith("annot_session=")
    flags = header.lower()             # the same cookie as the login's (see the login test above)
    assert "httponly" in flags and "samesite=lax" in flags and "path=/" in flags
    assert "max-age=1209600" in flags and "secure" not in flags
    renewed = SimpleCookie(header)["annot_session"].value       # (the value is sent in quotes)
    assert read_session(renewed, SECRET, time.time(), max_age=60) == "pai"     # made just now

    client.cookies.clear()             # (the test client would keep the old one beside it)
    client.cookies.set("annot_session", renewed)
    assert client.get("/api/projects").headers.get("set-cookie") is None       # and then left be


def test_a_session_less_than_a_day_old_is_not_sent_again(client):
    client.cookies.set("annot_session", make_session("pai", SECRET, time.time() - 3600))

    response = client.get("/api/projects")

    assert response.status_code == 200 and "set-cookie" not in response.headers


def test_an_expired_session_is_refused_not_renewed(client):
    client.cookies.set("annot_session", make_session("pai", SECRET, time.time() - 15 * 86400))

    response = client.get("/api/projects")

    assert response.status_code == 401 and "set-cookie" not in response.headers


def test_the_session_says_who_the_annotator_is(logged_in, tiny_project):
    log_in(logged_in, "filho")                              # logging in again replaces the cookie
    logged_in.post(f"{TINY}/images/img_a/open")

    assert image_row(tiny_project)["annotator"] == "filho"


# --------------------------------------------------------------------------- the client files


@pytest.fixture
def web_folder(tmp_path, monkeypatch) -> Path:
    """A web folder with a page and a script, standing in for ``annotator/web/`` (which the
    client tasks create)."""
    folder = tmp_path / "web"
    (folder / "js").mkdir(parents=True)
    (folder / "index.html").write_text("<h1>annotator</h1>", encoding="utf-8")
    (folder / "js" / "main.js").write_text("export const ready = true;", encoding="utf-8")
    monkeypatch.setattr(server, "WEB_DIR", folder)
    return folder


def test_the_web_folder_is_annotator_web():
    assert server.WEB_DIR == Path(__file__).resolve().parents[1] / "web"


def test_the_client_files_are_served_at_the_root_without_a_login(root, web_folder):
    with open_client(root) as anonymous:
        assert anonymous.get("/").text == "<h1>annotator</h1>"              # the page
        assert anonymous.get("/index.html").status_code == 200
        script = anonymous.get("/js/main.js")
        assert script.status_code == 200 and script.text == "export const ready = true;"
        assert "javascript" in script.headers["content-type"]
        assert anonymous.get("/api/projects").status_code == 401            # the API stays closed
        missing = anonymous.get("/js/missing.js")
        assert missing.status_code == 404 and missing.json()["error"] == "not_found"


def test_the_client_files_must_be_checked_again_before_every_use(root, web_folder):
    # The page is made of ES modules with no build step. Without a Cache-Control header Safari may
    # keep some of them for days and mix old and new files after an update, so the files say
    # "no-cache": keep a copy, but ask whether it is still good before using it. The asking is
    # cheap, because the file has an ETag and an unchanged file is answered 304.
    with open_client(root) as anonymous:
        page = anonymous.get("/")
        script = anonymous.get("/js/main.js")
        assert page.headers["cache-control"] == "no-cache"
        assert script.headers["cache-control"] == "no-cache"

        again = anonymous.get("/js/main.js", headers={"If-None-Match": script.headers["etag"]})
        assert again.status_code == 304
        assert again.headers["cache-control"] == "no-cache"

        # only the files: the answers of the API have a stricter rule of their own (see below)
        log_in(anonymous)
        assert anonymous.get("/api/projects").headers.get("cache-control") == "no-store"


def test_the_browser_is_told_to_keep_no_copy_of_any_answer_of_the_api(logged_in, new_annotation):
    # No image may be stored on the iPad (spec, section 1). "no-cache" is not enough: it lets
    # Safari keep a copy on its disk and only makes it ask before using it. "no-store" forbids
    # keeping one, for the X-ray and the masks as for every other answer of the API.
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()
    answers = {
        "display.png": logged_in.get(f"{TINY}/images/img_a/display.png"),
        "mask.png": logged_in.get(f"{TINY}/annotations/{created['annotation_id']}/mask.png"),
        "JSON": logged_in.get(f"{TINY}/images/img_a"),
        "an error": logged_in.get(f"{TINY}/images/img_zz"),
        "the login": log_in(logged_in),
    }
    logged_in.cookies.clear()
    answers["a refusal"] = logged_in.get("/api/projects")

    assert answers["display.png"].status_code == 200 and answers["a refusal"].status_code == 401
    for what, response in answers.items():
        assert response.headers.get_list("cache-control") == ["no-store"], what
    # The page's own files hold no data and keep their rule: a copy, checked before each use.
    assert logged_in.get("/js/main.js").headers.get_list("cache-control") == ["no-cache"]


def test_a_file_in_the_web_folder_cannot_shadow_the_api(root, web_folder):
    (web_folder / "api").mkdir()
    (web_folder / "api" / "projects").write_text("not the API", encoding="utf-8")

    with open_client(root) as test_client:
        assert test_client.get("/api/projects").status_code == 401          # still the API
        log_in(test_client)
        assert isinstance(test_client.get("/api/projects").json(), list)


def test_the_web_folder_cannot_be_escaped(root, web_folder, tmp_path):
    (tmp_path / "secret.txt").write_text("outside the web folder", encoding="utf-8")
    with open_client(root) as test_client:
        for url in ("/../secret.txt", "/%2e%2e/secret.txt", "/js/../../secret.txt"):
            assert test_client.get(url).status_code == 404


def test_a_missing_web_folder_gives_404_not_a_crash(root, tmp_path, monkeypatch):
    # annotator/web/ is made by a later task; until then the server must still run.
    monkeypatch.setattr(server, "WEB_DIR", tmp_path / "not_built_yet")
    with open_client(root) as test_client:
        assert test_client.get("/").status_code == 404
        assert test_client.get("/js/main.js").status_code == 404
        log_in(test_client)
        assert test_client.get("/api/projects").status_code == 200


def test_the_interactive_docs_are_not_exposed(client):
    # They would answer without a login, and they load scripts from a CDN.
    for url in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(url).status_code == 404


# --------------------------------------------------------------------------- the project list


def test_projects_lists_every_project_with_its_progress(logged_in_two_projects):
    response = logged_in_two_projects.get("/api/projects")

    assert response.status_code == 200
    assert response.json() == [
        {"name": "plain", "images_total": 3, "images_done": 0, "boxes_total": 0,
         "boxes_resolved": 0},
        {"name": "tiny", "images_total": 3, "images_done": 0, "boxes_total": 3,
         "boxes_resolved": 0},
    ]


def test_the_images_are_registered_when_the_app_is_made(logged_in, tiny_project):
    # (what ``serve`` relies on: it makes the app and the images are ready)
    with closing(open_db(tiny_project)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 3
    assert logged_in.get(f"{TINY}/queue").json()["next"] == ["img_c", "img_a", "img_b"]


def test_a_broken_project_is_listed_with_its_error_and_the_others_keep_working(root, caplog):
    (root / "broken").mkdir()
    (root / "broken" / "project.yaml").write_text("images_dir: nowhere\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="annotator.server"):
        with open_client(root) as test_client:
            log_in(test_client)
            listing = test_client.get("/api/projects").json()
            test_client.get("/api/projects")                    # looking again says nothing more
            broken_routes = {url: test_client.get(url) for url in (
                "/api/projects/broken/queue", "/api/projects/broken/labels",
                "/api/projects/broken/images/img_a", "/api/projects/broken/review")}
            healthy = test_client.get(f"{TINY}/queue")

    assert [entry["name"] for entry in listing] == ["broken", "tiny"]
    assert set(listing[0]) == {"name", "error"}
    assert "images_dir does not exist" in listing[0]["error"]
    assert listing[1]["images_total"] == 3                      # the healthy one is untouched
    for response in broken_routes.values():                     # the routes say why: not found
        assert response.status_code == 404
        assert response.json()["error"] == "project_broken"
        assert "images_dir does not exist" in response.json()["message"]
    assert healthy.status_code == 200
    warned = [record for record in caplog.records
              if record.levelno == logging.WARNING and "broken" in record.getMessage()]
    assert len(warned) == 1 and "\n" not in warned[0].getMessage()      # one warning, one line


def test_a_project_yaml_that_cannot_be_read_is_listed_as_broken_and_the_server_starts(
        root, tiny_files, unreadable, caplog):
    locked = create_project(root, "locked", images=tiny_files / "images")
    unreadable(locked.dir / "project.yaml")

    with caplog.at_level(logging.WARNING, logger="annotator.server"):
        with open_client(root) as test_client:           # (this used to die with PermissionError)
            log_in(test_client)
            listing = test_client.get("/api/projects").json()
            locked_routes = test_client.get("/api/projects/locked/queue")
            healthy = test_client.get(f"{TINY}/queue")

    assert [entry["name"] for entry in listing] == ["locked", "tiny"]
    assert set(listing[0]) == {"name", "error"} and "cannot be read" in listing[0]["error"]
    assert listing[1]["images_total"] == 3
    assert locked_routes.status_code == 404
    assert locked_routes.json()["error"] == "project_broken"
    assert healthy.status_code == 200
    warned = [record for record in caplog.records
              if record.levelno == logging.WARNING and "locked" in record.getMessage()]
    assert len(warned) == 1 and "\n" not in warned[0].getMessage()


def test_a_project_whose_images_cannot_be_registered_is_broken_too(root, tmp_path):
    folder = tmp_path / "clashing_images"
    folder.mkdir()
    for name in ("a.png", "a.jpg"):              # two files that would be the same image, "a"
        (folder / name).write_bytes(b"")
    create_project(root, "clash", images=folder)

    with open_client(root) as test_client:
        log_in(test_client)
        listing = {entry["name"]: entry for entry in test_client.get("/api/projects").json()}
        queue = test_client.get("/api/projects/clash/queue")

    assert "same image" in listing["clash"]["error"] and "images_total" not in listing["clash"]
    assert listing["tiny"]["images_total"] == 3
    assert queue.status_code == 404 and queue.json()["error"] == "project_broken"


def test_a_project_that_breaks_while_the_server_runs_is_listed_as_an_error(logged_in,
                                                                           tiny_project):
    tiny_project.boxes_file.write_text("{not json", encoding="utf-8")

    listing = logged_in.get("/api/projects").json()

    assert [entry["name"] for entry in listing] == ["tiny"]
    assert set(listing[0]) == {"name", "error"} and "cannot be read" in listing[0]["error"]


def test_things_in_the_projects_folder_that_are_not_projects_are_not_listed(root):
    (root / "not_a_project").mkdir()
    (root / "notes.txt").write_text("hello", encoding="utf-8")
    with open_client(root) as test_client:
        log_in(test_client)
        assert [entry["name"] for entry in test_client.get("/api/projects").json()] == ["tiny"]


# --------------------------------------------------------------------------- queue and review


def test_queue_lists_the_images_still_to_do_in_order_with_the_progress(logged_in):
    assert logged_in.get(f"{TINY}/queue").json() == {
        "next": ["img_c", "img_a", "img_b"],
        "progress": {"images_total": 3, "images_done": 0, "boxes_total": 3, "boxes_resolved": 0},
    }


def test_skipping_an_image_sends_it_behind_the_others(logged_in):
    logged_in.post(f"{TINY}/images/img_c/skip")

    assert logged_in.get(f"{TINY}/queue").json()["next"] == ["img_a", "img_b", "img_c"]


def test_review_lists_the_finished_images_latest_first(logged_in, clock):
    assert logged_in.get(f"{TINY}/review").json() == []
    assert logged_in.post(f"{TINY}/images/img_b/done").status_code == 200       # no boxes
    logged_in.post(f"{TINY}/boxes/img_c_b00/decision", json={"decision": "wrong_box"})
    assert logged_in.post(f"{TINY}/images/img_c/done").status_code == 200

    review = logged_in.get(f"{TINY}/review").json()

    assert [entry["image_id"] for entry in review] == ["img_c", "img_b"]
    assert all(set(entry) == {"image_id", "done_at"} and entry["done_at"] for entry in review)


# --------------------------------------------------------------------------- one image


def test_the_image_comes_with_its_size_status_boxes_and_annotations(logged_in):
    response = logged_in.get(f"{TINY}/images/img_a")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"image_id", "width", "height", "display_scale", "status", "boxes",
                         "annotations"}
    assert (body["image_id"], body["width"], body["height"]) == ("img_a", 300, 200)
    assert (body["display_scale"], body["status"], body["annotations"]) == (1.0, "todo", [])
    assert body["boxes"] == [
        {"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100,
         "decision": None, "linked_annotations": [], "resolved": False},
        {"box_id": "img_a_b01", "xmin": 150, "ymin": 50, "xmax": 200, "ymax": 100,
         "decision": None, "linked_annotations": [], "resolved": False},
    ]


def test_an_image_of_a_project_without_boxes_has_none(logged_in_two_projects):
    body = logged_in_two_projects.get(f"{PLAIN}/images/img_a").json()
    assert body["boxes"] == [] and body["status"] == "todo"


def test_display_png_has_expected_size(logged_in, tiny_project):
    response = logged_in.get(f"{TINY}/images/img_a/display.png")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    shown = Image.open(io.BytesIO(response.content))
    assert shown.size == (300, 200)
    with Image.open(tiny_project.images_dir / "img_a.png") as original:   # shown as it is
        assert np.array_equal(np.asarray(shown), np.asarray(original))


def test_a_large_image_is_shown_smaller_and_the_json_says_by_how_much(root, tmp_path):
    folder = tmp_path / "wide_images"
    folder.mkdir()
    Image.fromarray(np.full((100, 5000), 90, dtype=np.uint8)).save(folder / "wide.png")
    create_project(root, "wide", images=folder)

    with open_client(root) as test_client:
        log_in(test_client)
        body = test_client.get("/api/projects/wide/images/wide").json()
        shown = Image.open(io.BytesIO(
            test_client.get("/api/projects/wide/images/wide/display.png").content))

    # width and height are the original's (masks and boxes are in its pixels); the picture that
    # is sent is 4096 pixels wide, and display_scale is the factor between the two.
    assert (body["width"], body["height"]) == (5000, 100)
    assert body["display_scale"] == pytest.approx(4096 / 5000)
    assert shown.size == (4096, 81)


def test_a_missing_image_file_is_404_with_a_message(logged_in, tiny_project):
    (tiny_project.images_dir / "img_b.png").unlink()

    for url in (f"{TINY}/images/img_b", f"{TINY}/images/img_b/display.png"):
        response = logged_in.get(url)
        assert response.status_code == 404
        assert response.json()["error"] == "file_missing"
        assert "img_b.png" in response.json()["message"]


def test_a_file_that_is_not_a_picture_is_422(logged_in, tiny_project):
    (tiny_project.images_dir / "img_b.png").write_bytes(b"this is not a picture")

    for url in (f"{TINY}/images/img_b", f"{TINY}/images/img_b/display.png"):
        response = logged_in.get(url)
        assert response.status_code == 422
        assert response.json()["error"] == "unreadable_image"


def test_a_picture_cut_short_is_422(logged_in, tiny_project):
    path = tiny_project.images_dir / "img_b.png"
    path.write_bytes(path.read_bytes()[:200])            # the header is there, the pixels are not

    response = logged_in.get(f"{TINY}/images/img_b/display.png")

    assert response.status_code == 422 and response.json()["error"] == "unreadable_image"


def test_a_16_bit_picture_is_422_with_its_own_code(logged_in, tiny_project):
    Image.fromarray(np.zeros((20, 30), dtype=np.uint16)).save(tiny_project.images_dir / "img_b.png")

    response = logged_in.get(f"{TINY}/images/img_b/display.png")

    assert response.status_code == 422
    assert response.json()["error"] == "unsupported_image"
    assert "16 bits" in response.json()["message"]
    assert logged_in.get(f"{TINY}/images/img_b").status_code == 200   # its size can still be told


def test_a_picture_that_cannot_be_opened_is_422_wherever_it_is_read(
        logged_in, new_annotation, png_rect, monkeypatch):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()      # while the picture is fine

    def cannot_open(cfg, image_id):
        raise PermissionError(13, "Permission denied", f"{image_id}.png")

    monkeypatch.setattr(images, "image_size", cannot_open)

    answers = {
        "image": logged_in.get(f"{TINY}/images/img_a"),
        "new drawing": new_annotation(logged_in, label["label_id"]),
        "new version": logged_in.put(
            f"{TINY}/annotations/{created['annotation_id']}",
            files=multipart({"base_version": 1, "offset_x": 0, "offset_y": 0}, png_rect(10, 10))),
    }
    for route, response in answers.items():
        assert response.status_code == 422, route
        assert response.json()["error"] == "unreadable_image", route
        assert "Permission denied" in response.json()["message"], route


# --------------------------------------------------------------------------- open, skip, done


def test_opening_a_new_image_marks_it_in_progress_for_that_annotator(logged_in, tiny_project):
    response = logged_in.post(f"{TINY}/images/img_a/open")

    assert response.status_code == 200
    assert response.json() == {"image_id": "img_a", "status": "in_progress"}
    row = image_row(tiny_project)
    assert (row["status"], row["annotator"]) == ("in_progress", "pai") and row["opened_at"]
    assert logged_in.get(f"{TINY}/images/img_a").json()["status"] == "in_progress"


def test_opening_a_skipped_image_brings_it_back_in_progress(logged_in):
    logged_in.post(f"{TINY}/images/img_a/skip")
    assert logged_in.get(f"{TINY}/images/img_a").json()["status"] == "skipped"

    assert logged_in.post(f"{TINY}/images/img_a/open").json()["status"] == "in_progress"


def test_opening_a_finished_image_for_review_leaves_it_finished_and_untouched(
        logged_in, tiny_project, clock):
    logged_in.post(f"{TINY}/images/img_b/done")                  # finished by "pai"
    before = image_row(tiny_project, "img_b")
    assert before["status"] == "done"

    log_in(logged_in, "filho")                                   # somebody else looks at it
    response = logged_in.post(f"{TINY}/images/img_b/open")

    assert response.status_code == 200
    assert response.json() == {"image_id": "img_b", "status": "done"}
    assert image_row(tiny_project, "img_b") == before            # not even who or when
    assert "img_b" not in logged_in.get(f"{TINY}/queue").json()["next"]


def test_opening_an_image_already_in_progress_changes_nothing(logged_in, tiny_project):
    logged_in.post(f"{TINY}/images/img_a/open")
    before = image_row(tiny_project)

    log_in(logged_in, "filho")
    assert logged_in.post(f"{TINY}/images/img_a/open").json()["status"] == "in_progress"

    assert image_row(tiny_project) == before


def test_skip_puts_the_image_aside(logged_in, tiny_project):
    response = logged_in.post(f"{TINY}/images/img_a/skip")

    assert response.json() == {"image_id": "img_a", "status": "skipped"}
    row = image_row(tiny_project)
    assert (row["status"], row["annotator"]) == ("skipped", "pai") and row["skipped_at"]


def test_done_blocked_until_boxes_resolved(logged_in, new_annotation):
    blocked = logged_in.post(f"{TINY}/images/img_a/done")

    assert blocked.status_code == 409
    assert blocked.json()["error"] == "unresolved_boxes"
    assert blocked.json()["box_ids"] == ["img_a_b00", "img_a_b01"]
    assert isinstance(blocked.json()["message"], str)
    assert logged_in.get(f"{TINY}/images/img_a").json()["status"] == "todo"       # nothing changed

    label = make_label(logged_in)
    new_annotation(logged_in, label["label_id"], box=(60, 60, 90, 90))            # resolves b00
    still_blocked = logged_in.post(f"{TINY}/images/img_a/done")
    assert still_blocked.status_code == 409
    assert still_blocked.json()["box_ids"] == ["img_a_b01"]

    logged_in.post(f"{TINY}/boxes/img_a_b01/decision", json={"decision": "wrong_box"})
    assert logged_in.post(f"{TINY}/images/img_a/done").status_code == 200


def test_done_needs_no_boxes_where_the_image_has_none(logged_in, tiny_project):
    response = logged_in.post(f"{TINY}/images/img_b/done")

    assert response.status_code == 200
    assert response.json() == {"image_id": "img_b", "status": "done"}
    row = image_row(tiny_project, "img_b")
    assert (row["status"], row["annotator"]) == ("done", "pai") and row["done_at"]


def test_done_in_a_project_without_boxes_is_always_allowed(logged_in_two_projects):
    assert logged_in_two_projects.post(f"{PLAIN}/images/img_a/done").status_code == 200


def test_finishing_an_image_again_stamps_the_time_again(logged_in, tiny_project, clock):
    logged_in.post(f"{TINY}/images/img_b/done")
    first = image_row(tiny_project, "img_b")["done_at"]

    assert logged_in.post(f"{TINY}/images/img_b/done").status_code == 200

    assert image_row(tiny_project, "img_b")["done_at"] > first


@pytest.mark.parametrize("action", ["open", "skip", "done", "heartbeat"])
def test_actions_on_an_unknown_image_are_404(logged_in, action):
    response = logged_in.post(f"{TINY}/images/img_zz/{action}",
                              json={"seconds": 5} if action == "heartbeat" else None)

    assert response.status_code == 404 and response.json()["error"] == "unknown_image"


def test_heartbeat_adds_the_time_spent(logged_in, tiny_project):
    first = logged_in.post(f"{TINY}/images/img_a/heartbeat", json={"seconds": 30})
    logged_in.post(f"{TINY}/images/img_a/heartbeat", json={"seconds": 12.5})

    assert first.status_code == 200 and first.json() == {"image_id": "img_a"}
    assert image_row(tiny_project)["active_seconds"] == 42.5


@pytest.mark.parametrize("body", [
    {}, {"seconds": "30"}, {"seconds": None}, {"seconds": -1}, {"seconds": True},
    {"seconds": [5]}, {"secs": 5},
])
def test_heartbeat_needs_a_non_negative_number_of_seconds(logged_in, tiny_project, body):
    response = logged_in.post(f"{TINY}/images/img_a/heartbeat", json=body)

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"
    assert image_row(tiny_project)["active_seconds"] == 0


@pytest.mark.parametrize("text", ['{"seconds": NaN}', '{"seconds": Infinity}'])
def test_heartbeat_refuses_numbers_that_are_not_finite(logged_in, text):
    response = logged_in.post(f"{TINY}/images/img_a/heartbeat", content=text,
                              headers={"content-type": "application/json"})
    assert response.status_code == 422


# --------------------------------------------------------------------------- labels


def test_labels_start_empty(logged_in):
    assert logged_in.get(f"{TINY}/labels").json() == []


def test_a_created_label_is_returned_and_listed(logged_in):
    response = logged_in.post(f"{TINY}/labels", json={"name": "  Cárie   oclusal "})

    assert response.status_code == 200
    label = response.json()
    assert (label["label_id"], label["name"], label["n_uses"]) == (1, "Cárie oclusal", 0)
    assert label["color"].startswith("#") and len(label["color"]) == 7
    assert logged_in.get(f"{TINY}/labels").json() == [label]


def test_the_same_name_again_is_409_and_returns_the_label_that_exists(logged_in):
    existing = make_label(logged_in, "Cárie")

    for spelling in ("Cárie", "carie", "  CÁRIE "):                  # accents, case and spaces
        response = logged_in.post(f"{TINY}/labels", json={"name": spelling, "force": True})
        assert response.status_code == 409
        assert response.json()["error"] == "exists"
        assert response.json()["label"] == existing
    assert len(logged_in.get(f"{TINY}/labels").json()) == 1


def test_a_name_close_to_another_is_409_with_the_candidates_unless_forced(logged_in):
    caries = make_label(logged_in, "caries")

    response = logged_in.post(f"{TINY}/labels", json={"name": "cariess"})
    assert response.status_code == 409
    assert response.json()["error"] == "near_match"
    assert response.json()["candidates"] == [caries]

    forced = logged_in.post(f"{TINY}/labels", json={"name": "cariess", "force": True})
    assert forced.status_code == 200 and forced.json()["name"] == "cariess"


@pytest.mark.parametrize("name", ["", "   ", "x" * 41, "́"])    # the last: only an accent mark
def test_a_name_that_is_not_a_name_is_422(logged_in, name):
    response = logged_in.post(f"{TINY}/labels", json={"name": name})

    assert response.status_code == 422 and response.json()["error"] == "invalid_label"
    assert logged_in.get(f"{TINY}/labels").json() == []


@pytest.mark.parametrize("body", [{}, {"name": 5}, {"name": None}, {"name": "x", "force": "yes"},
                                  {"name": "x", "force": 1}])
def test_a_label_request_of_the_wrong_shape_is_422(logged_in, body):
    response = logged_in.post(f"{TINY}/labels", json=body)
    assert response.status_code == 422 and response.json()["error"] == "invalid_request"


def test_a_project_that_used_all_its_label_numbers_is_409(logged_in, tiny_project):
    with closing(open_db(tiny_project)) as conn:
        for number in range(254):
            create_label(conn, f"label {number}", "pai", force=True)

    response = logged_in.post(f"{TINY}/labels", json={"name": "one too many"})

    assert response.status_code == 409 and response.json()["error"] == "limit"


def test_renaming_a_label_keeps_it_and_shows_in_the_annotations(logged_in, new_annotation):
    label = make_label(logged_in, "Carie")
    new_annotation(logged_in, label["label_id"])

    response = logged_in.patch(f"{TINY}/labels/{label['label_id']}", json={"name": "Cárie"})

    assert response.status_code == 200
    renamed = response.json()
    assert (renamed["label_id"], renamed["name"], renamed["color"], renamed["n_uses"]) == (
        label["label_id"], "Cárie", label["color"], 1)
    [annotation] = logged_in.get(f"{TINY}/images/img_a").json()["annotations"]
    assert annotation["label_name"] == "Cárie"           # every annotation shows the new name


def test_renaming_to_the_name_of_another_label_is_409(logged_in):
    make_label(logged_in, "Cárie")
    restoration = make_label(logged_in, "Restauração")

    response = logged_in.patch(f"{TINY}/labels/{restoration['label_id']}", json={"name": "carie"})

    assert response.status_code == 409 and response.json()["error"] == "exists"
    assert response.json()["label"]["name"] == "Cárie"


def test_renaming_to_an_invalid_name_is_422(logged_in):
    label = make_label(logged_in)

    response = logged_in.patch(f"{TINY}/labels/{label['label_id']}", json={"name": "  "})

    assert response.status_code == 422 and response.json()["error"] == "invalid_label"
    assert logged_in.patch(f"{TINY}/labels/{label['label_id']}", json={}).status_code == 422


def test_a_label_in_use_cannot_be_deleted_but_an_unused_one_can(logged_in, new_annotation):
    used = make_label(logged_in, "Cárie")
    unused = make_label(logged_in, "Restauração")
    annotation = new_annotation(logged_in, used["label_id"]).json()

    refused = logged_in.delete(f"{TINY}/labels/{used['label_id']}")
    assert refused.status_code == 409 and refused.json()["error"] == "in_use"

    # (deleting the annotation is only a soft delete: the label stays in use, as documented)
    logged_in.delete(f"{TINY}/annotations/{annotation['annotation_id']}",
                     params={"base_version": annotation["version"]})
    assert logged_in.delete(f"{TINY}/labels/{used['label_id']}").status_code == 409

    deleted = logged_in.delete(f"{TINY}/labels/{unused['label_id']}")
    assert deleted.status_code == 200 and deleted.json()["name"] == "Restauração"   # as it was
    assert [label["name"] for label in logged_in.get(f"{TINY}/labels").json()] == ["Cárie"]


@pytest.mark.parametrize("label_id", ["99", "0", "abc", "1.5", "-1", "+1", "١", "9" * 30])
def test_a_label_that_does_not_exist_is_404_in_the_path(logged_in, label_id):
    make_label(logged_in)

    for response in (logged_in.patch(f"{TINY}/labels/{label_id}", json={"name": "x"}),
                     logged_in.delete(f"{TINY}/labels/{label_id}")):
        assert response.status_code == 404
        assert response.json()["error"] == "unknown_label"


def test_labels_are_listed_with_the_most_recently_used_first(logged_in, new_annotation):
    first = make_label(logged_in, "Primeira")
    second = make_label(logged_in, "Segunda")
    new_annotation(logged_in, first["label_id"])                 # the first one is used

    assert [label["name"] for label in logged_in.get(f"{TINY}/labels").json()] == [
        "Primeira", "Segunda"]
    new_annotation(logged_in, second["label_id"])                # now the second one is
    assert [label["name"] for label in logged_in.get(f"{TINY}/labels").json()] == [
        "Segunda", "Primeira"]


# --------------------------------------------------------------------------- annotations


def test_full_flow(logged_in, new_annotation):
    label = make_label(logged_in, "Cárie")
    assert (label["label_id"], label["name"]) == (1, "Cárie")

    # a drawing inside the box img_a_b00 ...
    created = new_annotation(logged_in, label["label_id"], box=(60, 60, 90, 90))
    assert created.status_code == 200
    annotation = created.json()
    assert annotation["version"] == 1 and annotation["bbox"] == [60, 60, 90, 90]
    assert annotation["label_name"] == "Cárie" and annotation["unsure"] is False
    assert annotation["linked_boxes"] == ["img_a_b00"] and annotation["source"] == "box"

    # ... is listed with its image, and resolves the box
    image = logged_in.get(f"{TINY}/images/img_a").json()
    assert [a["annotation_id"] for a in image["annotations"]] == [annotation["annotation_id"]]
    b00, b01 = image["boxes"]
    assert b00["resolved"] and b00["linked_annotations"] == [annotation["annotation_id"]]
    assert not b01["resolved"]

    # the other box is a wrong box, and then the image can be finished
    decided = logged_in.post(f"{TINY}/boxes/img_a_b01/decision",
                             json={"decision": "wrong_box", "reason": "artefact"})
    assert decided.status_code == 200
    assert all(box["resolved"] for box in decided.json())
    done = logged_in.post(f"{TINY}/images/img_a/done")
    assert done.status_code == 200
    assert done.json() == {"image_id": "img_a", "status": "done"}

    # the queue, the review list, the progress and the label counts all moved
    assert logged_in.get(f"{TINY}/queue").json()["next"] == ["img_c", "img_b"]
    assert [entry["image_id"] for entry in logged_in.get(f"{TINY}/review").json()] == ["img_a"]
    [project] = logged_in.get("/api/projects").json()
    assert (project["images_done"], project["boxes_resolved"]) == (1, 2)
    assert logged_in.get(f"{TINY}/labels").json()[0]["n_uses"] == 1


def test_posting_the_same_client_uuid_twice_saves_one_annotation(logged_in, new_annotation):
    label = make_label(logged_in)

    first = new_annotation(logged_in, label["label_id"], client_uuid="draft-1").json()
    again = new_annotation(logged_in, label["label_id"], client_uuid="draft-1",
                           box=(10, 10, 20, 20))                 # a Save tapped twice, or retried
    assert again.status_code == 200
    assert again.json() == first
    annotations = logged_in.get(f"{TINY}/images/img_a").json()["annotations"]
    assert len(annotations) == 1


def test_an_annotation_is_attributed_to_the_annotator_of_the_session(logged_in, tiny_project,
                                                                     new_annotation):
    log_in(logged_in, "filho")
    label = make_label(logged_in)
    annotation = new_annotation(logged_in, label["label_id"]).json()

    with closing(open_db(tiny_project)) as conn:
        row = conn.execute("SELECT annotator, active_seconds, stroke_count FROM annotations "
                           "WHERE annotation_id = ?", (annotation["annotation_id"],)).fetchone()
        created_by = conn.execute("SELECT created_by FROM labels").fetchone()[0]
    assert tuple(row) == ("filho", 12.0, 3) and created_by == "filho"


def test_the_unsure_flag_and_a_drawing_outside_every_box_are_kept(logged_in, new_annotation):
    label = make_label(logged_in)

    annotation = new_annotation(logged_in, label["label_id"], box=(110, 110, 130, 130),
                                unsure=True).json()

    assert annotation["unsure"] is True
    assert annotation["linked_boxes"] == [] and annotation["source"] == "expert_added"


def test_in_a_project_without_boxes_the_source_is_null(logged_in_two_projects, new_annotation):
    label = make_label(logged_in_two_projects, project="plain")

    annotation = new_annotation(logged_in_two_projects, label["label_id"], project="plain").json()

    assert annotation["source"] is None and annotation["linked_boxes"] == []


def test_optional_fields_of_the_meta_have_defaults(logged_in, png_rect):
    label = make_label(logged_in)
    meta = {"client_uuid": "minimal", "offset_x": 60, "offset_y": 60, "label_id": label["label_id"]}

    response = logged_in.post(f"{TINY}/images/img_a/annotations",
                              files=multipart(meta, png_rect(10, 10)))

    assert response.status_code == 200 and response.json()["unsure"] is False


GOOD_META = {"client_uuid": "u-1", "offset_x": 60, "offset_y": 60, "label_id": 1,
             "unsure": False, "active_seconds": 12.0, "stroke_count": 3}


def meta_without(key):
    return {k: v for k, v in GOOD_META.items() if k != key}


@pytest.mark.parametrize("meta", [
    "{not json", "[]", "null", '"text"', "5", "[" * 100_000,
    meta_without("client_uuid"), meta_without("offset_x"), meta_without("offset_y"),
    meta_without("label_id"),
    {**GOOD_META, "client_uuid": ""}, {**GOOD_META, "client_uuid": "   "},
    {**GOOD_META, "client_uuid": 7}, {**GOOD_META, "client_uuid": None},
    {**GOOD_META, "client_uuid": "x" * 101},
    {**GOOD_META, "offset_x": 60.0}, {**GOOD_META, "offset_x": "60"},
    {**GOOD_META, "offset_x": True}, {**GOOD_META, "offset_x": None},
    {**GOOD_META, "offset_x": 10 ** 30}, {**GOOD_META, "offset_x": -10 ** 30},
    {**GOOD_META, "offset_y": 60.5}, {**GOOD_META, "offset_y": "60"},
    {**GOOD_META, "label_id": "1"}, {**GOOD_META, "label_id": 1.0},
    {**GOOD_META, "label_id": True}, {**GOOD_META, "label_id": None},
    {**GOOD_META, "label_id": 0}, {**GOOD_META, "label_id": -1}, {**GOOD_META, "label_id": 255},
    {**GOOD_META, "label_id": 10 ** 30},
    {**GOOD_META, "unsure": 1}, {**GOOD_META, "unsure": "true"}, {**GOOD_META, "unsure": None},
    {**GOOD_META, "active_seconds": -1}, {**GOOD_META, "active_seconds": "3"},
    {**GOOD_META, "active_seconds": True}, {**GOOD_META, "active_seconds": None},
    {**GOOD_META, "stroke_count": -1}, {**GOOD_META, "stroke_count": 2.0},
    {**GOOD_META, "stroke_count": "3"}, {**GOOD_META, "stroke_count": True},
    {**GOOD_META, "stroke_count": 10 ** 30},
], ids=lambda meta: (meta if isinstance(meta, str) else json.dumps(meta))[:60])
def test_the_meta_of_a_new_annotation_is_checked_strictly(logged_in, png_rect, meta):
    make_label(logged_in)                                       # label 1 exists

    response = logged_in.post(f"{TINY}/images/img_a/annotations",
                              files=multipart(meta, png_rect(10, 10)))

    assert response.status_code == 422, response.text
    assert response.json()["error"] == "invalid_meta"
    assert logged_in.get(f"{TINY}/images/img_a").json()["annotations"] == []


@pytest.mark.parametrize("text", ['{"active_seconds": NaN}', '{"active_seconds": Infinity}'])
def test_meta_numbers_must_be_finite(logged_in, png_rect, text):
    make_label(logged_in)
    meta = json.dumps(GOOD_META).replace('"active_seconds": 12.0', text[1:-1])

    response = logged_in.post(f"{TINY}/images/img_a/annotations",
                              files=multipart(meta, png_rect(10, 10)))

    assert response.status_code == 422 and response.json()["error"] == "invalid_meta"


def test_the_mask_and_the_meta_must_both_be_sent(logged_in, png_rect):
    make_label(logged_in)
    url = f"{TINY}/images/img_a/annotations"

    only_mask = logged_in.post(url, files={"mask": ("mask.png", png_rect(10, 10), "image/png")})
    only_meta = logged_in.post(url, files=multipart(GOOD_META))
    empty_meta = logged_in.post(url, files=multipart("", png_rect(10, 10)))
    nothing = logged_in.post(url)

    for response in (only_mask, only_meta, empty_meta, nothing):
        assert response.status_code == 422 and response.json()["error"] == "invalid_request"


def test_a_label_number_that_does_not_exist_in_the_body_is_422_not_404(logged_in, new_annotation):
    make_label(logged_in)

    response = new_annotation(logged_in, 99)

    assert response.status_code == 422
    assert response.json()["error"] == "unknown_label"
    assert logged_in.get(f"{TINY}/images/img_a").json()["annotations"] == []


def test_a_drawing_with_nothing_inside_the_image_is_422(logged_in, new_annotation, png_of):
    label = make_label(logged_in)

    outside = new_annotation(logged_in, label["label_id"], box=(1000, 1000, 1020, 1020))
    assert outside.status_code == 422 and outside.json()["error"] == "empty_mask"

    blank = png_of(np.zeros((20, 20), dtype=bool))
    meta = {**GOOD_META, "label_id": label["label_id"], "client_uuid": "blank"}
    response = logged_in.post(f"{TINY}/images/img_a/annotations", files=multipart(meta, blank))
    assert response.status_code == 422 and response.json()["error"] == "empty_mask"


@pytest.mark.parametrize("data", [b"", b"not a png at all", b"GIF89a" + bytes(100),
                                  b"\x89PNG\r\n\x1a\n" + bytes(30)])
def test_a_mask_that_is_not_a_png_is_422(logged_in, data):
    label = make_label(logged_in)
    meta = {**GOOD_META, "label_id": label["label_id"]}

    response = logged_in.post(f"{TINY}/images/img_a/annotations", files=multipart(meta, data))

    assert response.status_code == 422 and response.json()["error"] == "invalid_mask"


def test_a_mask_over_8_mb_is_413_without_being_decoded(logged_in):
    label = make_label(logged_in)
    meta = {**GOOD_META, "label_id": label["label_id"]}
    url = f"{TINY}/images/img_a/annotations"

    too_big = logged_in.post(url, files=multipart(meta, bytes(8 * 1024 * 1024 + 1)))
    # (if it had been decoded the answer would be 422 "invalid_mask", as for any non-PNG bytes)
    assert too_big.status_code == 413
    assert too_big.json()["error"] == "mask_too_large"

    exactly_8_mb = logged_in.post(url, files=multipart(meta, bytes(8 * 1024 * 1024)))
    assert exactly_8_mb.status_code == 422 and exactly_8_mb.json()["error"] == "invalid_mask"


def test_a_big_mask_is_refused_when_a_drawing_is_replaced_too(logged_in, new_annotation):
    label = make_label(logged_in)
    annotation = new_annotation(logged_in, label["label_id"]).json()

    response = logged_in.put(f"{TINY}/annotations/{annotation['annotation_id']}",
                             files=multipart({"base_version": 1, "offset_x": 0, "offset_y": 0},
                                             bytes(8 * 1024 * 1024 + 1)))

    assert response.status_code == 413


def test_a_drawing_bigger_than_the_display_image_is_422(logged_in, png_rect):
    label = make_label(logged_in)
    url = f"{TINY}/images/img_a/annotations"
    meta = {**GOOD_META, "label_id": label["label_id"], "offset_x": 0, "offset_y": 0}

    wider = logged_in.post(url, files=multipart({**meta, "client_uuid": "a"}, png_rect(301, 10)))
    taller = logged_in.post(url, files=multipart({**meta, "client_uuid": "b"}, png_rect(10, 201)))
    whole = logged_in.post(url, files=multipart({**meta, "client_uuid": "c"}, png_rect(300, 200)))

    for refused in (wider, taller):
        assert refused.status_code == 422 and refused.json()["error"] == "crop_too_large"
    assert whole.status_code == 200                              # the whole image is not too big
    assert len(logged_in.get(f"{TINY}/images/img_a").json()["annotations"]) == 1


def test_the_size_limit_of_a_drawing_follows_the_display_image_of_a_shrunk_picture(
        root, tmp_path, png_rect):
    folder = tmp_path / "wide_images"
    folder.mkdir()
    Image.fromarray(np.full((100, 5000), 90, dtype=np.uint8)).save(folder / "wide.png")
    create_project(root, "wide", images=folder)

    with open_client(root) as test_client:
        log_in(test_client)
        label = make_label(test_client, project="wide")
        meta = {"offset_x": 0, "offset_y": 0, "label_id": label["label_id"]}
        url = "/api/projects/wide/images/wide/annotations"

        fits = test_client.post(url, files=multipart({**meta, "client_uuid": "a"},
                                                     png_rect(4096, 81)))
        too_wide = test_client.post(url, files=multipart({**meta, "client_uuid": "b"},
                                                         png_rect(4100, 10)))
        one_wider = test_client.post(url, files=multipart({**meta, "client_uuid": "c"},
                                                          png_rect(4097, 10)))
        one_taller = test_client.post(url, files=multipart({**meta, "client_uuid": "d"},
                                                           png_rect(4096, 82)))

    assert fits.status_code == 200
    assert fits.json()["bbox"][:3] == [0, 0, 5000]             # kept at the size of the original
    # The display image is 4096 x 81 (a height of 81.92 is rounded down), so one more pixel in
    # either direction is more than the picture the drawing was made on.
    for refused in (too_wide, one_wider, one_taller):
        assert refused.status_code == 422 and refused.json()["error"] == "crop_too_large"


@pytest.mark.parametrize("original, display", [
    ((300, 200), (300, 200)),            # shown as it is
    ((5000, 100), (4096, 81)),           # 4096 across; the height 81.92 rounds down to 81
    ((6000, 4000), (4096, 2730)),        # 4096 across; the height 2730.67 rounds down to 2730
])
def test_the_largest_drawing_is_exactly_the_size_of_the_display_image(
        root, tmp_path, original, display):
    folder = tmp_path / "sized_images"
    folder.mkdir()
    width, height = original
    Image.fromarray(np.full((height, width), 90, dtype=np.uint8)).save(folder / "sized.png")
    create_project(root, "sized", images=folder)
    url = "/api/projects/sized/images/sized/annotations"

    def draw(drawing_width, drawing_height, client_uuid):
        # (nothing is drawn on the picture: an acceptable size then gets as far as "empty")
        meta = {"client_uuid": client_uuid, "offset_x": 0, "offset_y": 0, "label_id": 1}
        response = test_client.post(url, files=multipart(
            meta, blank_png(drawing_width, drawing_height)))
        return response.json()["error"]

    with open_client(root) as test_client:
        log_in(test_client)
        make_label(test_client, project="sized")
        exactly = draw(*display, "exactly")
        one_wider = draw(display[0] + 1, display[1], "wider")
        one_taller = draw(display[0], display[1] + 1, "taller")

    assert exactly == "empty_mask"        # the size was accepted: the mask is what is wrong
    assert one_wider == "crop_too_large"
    assert one_taller == "crop_too_large"


def test_a_drawing_on_an_image_that_does_not_exist_is_404(logged_in, new_annotation):
    label = make_label(logged_in)

    response = new_annotation(logged_in, label["label_id"], image="img_zz")

    assert response.status_code == 404 and response.json()["error"] == "unknown_image"


def test_a_damaged_boxes_file_stops_a_drawing_from_being_saved(logged_in, tiny_project,
                                                               new_annotation):
    label = make_label(logged_in)
    tiny_project.boxes_file.write_text("{not json", encoding="utf-8")

    response = new_annotation(logged_in, label["label_id"])

    assert response.status_code == 500 and response.json()["error"] == "project_error"
    assert str(tiny_project.boxes_file) in response.json()["message"]


def test_updating_with_a_new_drawing_makes_a_new_version(logged_in, new_annotation, png_rect):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"], box=(60, 60, 80, 80)).json()
    meta = {"base_version": 1, "offset_x": 55, "offset_y": 65, "active_seconds": 8.5,
            "stroke_count": 2}

    response = logged_in.put(f"{TINY}/annotations/{created['annotation_id']}",
                             files=multipart(meta, png_rect(40, 20)))

    assert response.status_code == 200
    updated = response.json()
    assert updated["version"] == 2 and updated["bbox"] == [55, 65, 95, 85]
    assert updated["annotation_id"] == created["annotation_id"]
    assert updated["label_id"] == created["label_id"]                # what was not sent is kept


def test_changing_only_the_label_or_the_flag_needs_no_drawing(logged_in, new_annotation):
    first = make_label(logged_in, "Cárie")
    second = make_label(logged_in, "Restauração")
    created = new_annotation(logged_in, first["label_id"]).json()
    url = f"{TINY}/annotations/{created['annotation_id']}"

    relabelled = logged_in.put(url, files=multipart({"base_version": 1,
                                                     "label_id": second["label_id"]})).json()
    unsure = logged_in.put(url, files=multipart({"base_version": 2, "unsure": True})).json()

    assert (relabelled["version"], relabelled["label_name"]) == (2, "Restauração")
    assert relabelled["bbox"] == created["bbox"]                     # the drawing did not change
    assert (unsure["version"], unsure["unsure"], unsure["label_name"]) == (3, True, "Restauração")


def test_a_new_drawing_needs_its_offsets(logged_in, new_annotation, png_rect):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()

    response = logged_in.put(f"{TINY}/annotations/{created['annotation_id']}",
                             files=multipart({"base_version": 1}, png_rect(10, 10)))

    assert response.status_code == 422 and response.json()["error"] == "invalid_meta"
    assert logged_in.get(f"{TINY}/images/img_a").json()["annotations"][0]["version"] == 1


@pytest.mark.parametrize("meta", [
    "{not json", "[]", {},
    {"base_version": "1"}, {"base_version": 1.0}, {"base_version": True}, {"base_version": None},
    {"base_version": 1, "label_id": "1"}, {"base_version": 1, "label_id": 99999},
    {"base_version": 1, "unsure": "yes"}, {"base_version": 1, "unsure": 0},
    {"base_version": 1, "active_seconds": -5}, {"base_version": 1, "stroke_count": 1.5},
    {"base_version": 1, "offset_x": 1.5, "offset_y": 0},
], ids=lambda meta: (meta if isinstance(meta, str) else json.dumps(meta))[:60])
def test_the_meta_of_an_update_is_checked_strictly(logged_in, new_annotation, png_rect, meta):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()

    response = logged_in.put(f"{TINY}/annotations/{created['annotation_id']}",
                             files=multipart(meta, png_rect(10, 10)))

    assert response.status_code == 422, response.text
    assert response.json()["error"] == "invalid_meta"


def test_an_update_with_a_label_that_does_not_exist_is_422(logged_in, new_annotation):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()

    response = logged_in.put(f"{TINY}/annotations/{created['annotation_id']}",
                             files=multipart({"base_version": 1, "label_id": 99}))

    assert response.status_code == 422 and response.json()["error"] == "unknown_label"


def test_version_conflict_is_409(logged_in, new_annotation):
    label = make_label(logged_in)
    other = make_label(logged_in, "Restauração")
    created = new_annotation(logged_in, label["label_id"]).json()
    url = f"{TINY}/annotations/{created['annotation_id']}"
    assert logged_in.put(url, files=multipart({"base_version": 1,
                                               "label_id": other["label_id"]})).status_code == 200

    # another tab still believes that the annotation is at version 1
    stale_update = logged_in.put(url, files=multipart({"base_version": 1, "unsure": True}))
    stale_delete = logged_in.delete(url, params={"base_version": 1})
    stale_links = logged_in.put(f"{url}/links", json={"base_version": 1, "box_ids": []})

    for response in (stale_update, stale_delete, stale_links):
        assert response.status_code == 409
        assert response.json()["error"] == "version_conflict"
        assert response.json()["current_version"] == 2
    [annotation] = logged_in.get(f"{TINY}/images/img_a").json()["annotations"]
    assert (annotation["version"], annotation["unsure"], annotation["deleted"]) == (2, False, False)


def test_updating_an_unknown_annotation_is_404(logged_in, png_rect):
    plain_update = logged_in.put(f"{TINY}/annotations/999",
                                 files=multipart({"base_version": 1, "unsure": True}))
    with_drawing = logged_in.put(f"{TINY}/annotations/999", files=multipart(
        {"base_version": 1, "offset_x": 0, "offset_y": 0}, png_rect(10, 10)))

    for response in (plain_update, with_drawing):
        assert response.status_code == 404 and response.json()["error"] == "unknown_annotation"


def test_deleting_an_annotation_hides_it_and_frees_its_box(logged_in, new_annotation):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"], box=(60, 60, 90, 90)).json()
    assert logged_in.get(f"{TINY}/images/img_a").json()["boxes"][0]["resolved"]

    response = logged_in.delete(f"{TINY}/annotations/{created['annotation_id']}",
                                params={"base_version": 1})

    assert response.status_code == 200
    assert (response.json()["deleted"], response.json()["version"]) == (True, 2)
    image = logged_in.get(f"{TINY}/images/img_a").json()
    assert image["annotations"] == [] and not image["boxes"][0]["resolved"]


@pytest.mark.parametrize("params", [{}, {"base_version": "abc"}, {"base_version": "1.5"}])
def test_deleting_needs_the_base_version_as_a_whole_number(logged_in, new_annotation, params):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()

    response = logged_in.delete(f"{TINY}/annotations/{created['annotation_id']}", params=params)

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"
    assert len(logged_in.get(f"{TINY}/images/img_a").json()["annotations"]) == 1


def test_links_can_be_set_by_hand(logged_in, new_annotation):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"], box=(110, 110, 130, 130)).json()
    assert created["linked_boxes"] == [] and created["source"] == "expert_added"
    url = f"{TINY}/annotations/{created['annotation_id']}/links"

    response = logged_in.put(url, json={"base_version": 1, "box_ids": ["img_a_b01"]})

    assert response.status_code == 200
    linked = response.json()
    assert (linked["version"], linked["linked_boxes"], linked["source"]) == (
        2, ["img_a_b01"], "box")
    boxes = logged_in.get(f"{TINY}/images/img_a").json()["boxes"]
    assert [box["resolved"] for box in boxes] == [False, True]

    cleared = logged_in.put(url, json={"base_version": 2, "box_ids": []}).json()
    assert (cleared["linked_boxes"], cleared["source"]) == ([], "expert_added")


def test_links_to_a_box_that_is_not_on_the_image_are_422(logged_in, new_annotation):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()
    url = f"{TINY}/annotations/{created['annotation_id']}/links"

    for box_ids in (["img_c_b00"], ["nope"], ["img_a_b00", "nope"]):
        response = logged_in.put(url, json={"base_version": 1, "box_ids": box_ids})
        assert response.status_code == 422, box_ids              # a box in the body, not the path
        assert response.json()["error"] == "unknown_box"
    assert logged_in.get(f"{TINY}/images/img_a").json()["annotations"][0]["version"] == 1


@pytest.mark.parametrize("body", [
    {}, {"box_ids": []}, {"base_version": 1}, {"base_version": "1", "box_ids": []},
    {"base_version": 1.0, "box_ids": []}, {"base_version": 1, "box_ids": "img_a_b00"},
    {"base_version": 1, "box_ids": [5]}, {"base_version": 1, "box_ids": None},
])
def test_the_body_of_a_links_request_is_checked_strictly(logged_in, new_annotation, body):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()

    response = logged_in.put(f"{TINY}/annotations/{created['annotation_id']}/links", json=body)

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"


def test_the_mask_is_sent_back_with_its_place_in_the_image(logged_in, new_annotation):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"], box=(60, 70, 90, 90)).json()

    response = logged_in.get(f"{TINY}/annotations/{created['annotation_id']}/mask.png")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-bbox"] == "60,70,90,90"
    mask = Image.open(io.BytesIO(response.content))
    assert mask.size == (30, 20)                                  # the box, cut to its bounds
    assert (np.asarray(mask.convert("L")) >= 128).all()
    assert response.headers["cache-control"] == "no-store"        # never kept: always fetched anew


def test_the_mask_is_the_current_version(logged_in, new_annotation, png_rect):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"], box=(60, 70, 90, 90)).json()
    url = f"{TINY}/annotations/{created['annotation_id']}"
    logged_in.put(url, files=multipart({"base_version": 1, "offset_x": 10, "offset_y": 20},
                                       png_rect(12, 8)))

    after_a_new_drawing = logged_in.get(f"{url}/mask.png")
    logged_in.put(url, files=multipart({"base_version": 2, "unsure": True}))     # no new drawing
    after_a_flag = logged_in.get(f"{url}/mask.png")

    for response in (after_a_new_drawing, after_a_flag):
        assert response.headers["x-bbox"] == "10,20,22,28"
        assert Image.open(io.BytesIO(response.content)).size == (12, 8)


def test_the_mask_of_a_deleted_annotation_is_still_there(logged_in, new_annotation):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()
    logged_in.delete(f"{TINY}/annotations/{created['annotation_id']}", params={"base_version": 1})

    response = logged_in.get(f"{TINY}/annotations/{created['annotation_id']}/mask.png")
    assert response.status_code == 200


def test_a_mask_file_that_has_gone_is_404_with_a_message(logged_in, tiny_project, new_annotation):
    label = make_label(logged_in)
    created = new_annotation(logged_in, label["label_id"]).json()
    mask_file = tiny_project.state_dir / "instance_masks" / f"{created['annotation_id']}_v1.png"
    mask_file.unlink()

    response = logged_in.get(f"{TINY}/annotations/{created['annotation_id']}/mask.png")

    assert response.status_code == 404 and response.json()["error"] == "file_missing"


# --------------------------------------------------------------------------- box decisions


def test_a_box_decision_returns_the_status_of_the_boxes_of_its_image(logged_in):
    response = logged_in.post(f"{TINY}/boxes/img_a_b01/decision",
                              json={"decision": "wrong_box", "reason": "restoration"})

    assert response.status_code == 200
    first, second = response.json()
    assert (first["box_id"], first["decision"], first["resolved"]) == ("img_a_b00", None, False)
    assert (second["box_id"], second["decision"], second["resolved"]) == (
        "img_a_b01", "wrong_box", True)
    assert set(second) == {"box_id", "xmin", "ymin", "xmax", "ymax", "decision",
                           "linked_annotations", "resolved"}


def test_a_decision_can_be_taken_back(logged_in):
    logged_in.post(f"{TINY}/boxes/img_a_b01/decision", json={"decision": "wrong_box"})

    response = logged_in.post(f"{TINY}/boxes/img_a_b01/decision", json={"decision": "cleared"})

    second = response.json()[1]
    assert (second["decision"], second["resolved"]) == ("cleared", False)
    assert logged_in.post(f"{TINY}/images/img_a/done").status_code == 409       # open again


def test_a_decision_is_recorded_for_the_annotator_of_the_session(logged_in, tiny_project):
    log_in(logged_in, "filho")
    logged_in.post(f"{TINY}/boxes/img_c_b00/decision", json={"decision": "wrong_box",
                                                              "reason": "artefact"})

    with closing(open_db(tiny_project)) as conn:
        [row] = conn.execute("SELECT box_id, image_id, annotator, decision, reason "
                             "FROM box_decisions").fetchall()
    assert tuple(row) == ("img_c_b00", "img_c", "filho", "wrong_box", "artefact")


def test_a_decision_on_an_unknown_box_is_404(logged_in):
    for box in ("img_a_b99", "nope", "img_b"):
        response = logged_in.post(f"{TINY}/boxes/{box}/decision", json={"decision": "wrong_box"})
        assert response.status_code == 404 and response.json()["error"] == "unknown_box"


@pytest.mark.parametrize("body", [
    {}, {"decision": "maybe"}, {"decision": 1}, {"decision": None}, {"reason": "healthy"},
    {"decision": "wrong_box", "reason": 5}, {"decision": "wrong_box", "reason": "x" * 201},
])
def test_a_decision_of_the_wrong_shape_is_422(logged_in, body):
    response = logged_in.post(f"{TINY}/boxes/img_a_b00/decision", json=body)

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"
    assert logged_in.get(f"{TINY}/images/img_a").json()["boxes"][0]["decision"] is None


# --------------------------------------------------------------------------- review: done stays resolved


def finished_img_a(test_client, new_annotation):
    """Finish img_a: two annotations in img_a_b00 (returned), img_a_b01 flagged wrong, then done."""
    label = make_label(test_client)
    first = new_annotation(test_client, label["label_id"], box=(60, 60, 90, 90)).json()
    second = new_annotation(test_client, label["label_id"], box=(65, 65, 85, 85)).json()
    test_client.post(f"{TINY}/boxes/img_a_b01/decision", json={"decision": "wrong_box"})
    assert test_client.post(f"{TINY}/images/img_a/done").status_code == 200
    return first, second


@pytest.mark.parametrize("change", ["delete", "unlink", "redraw in another box", "clear the flag"])
def test_a_review_change_that_opens_a_box_sends_the_done_image_back_to_the_queue(
        logged_in, new_annotation, png_rect, change):
    # "Done" promises that every box is resolved. A change made while reviewing a done image that
    # leaves a box with no annotation and no flag sends the image back to the queue, until the
    # expert confirms it again with "Image done".
    first, second = finished_img_a(logged_in, new_annotation)
    logged_in.delete(f"{TINY}/annotations/{second['annotation_id']}", params={"base_version": 1})
    assert logged_in.get(f"{TINY}/images/img_a").json()["status"] == "done"   # first still holds it
    url = f"{TINY}/annotations/{first['annotation_id']}"

    response = {
        "delete": lambda: logged_in.delete(url, params={"base_version": 1}),
        "unlink": lambda: logged_in.put(f"{url}/links", json={"base_version": 1, "box_ids": []}),
        "redraw in another box": lambda: logged_in.put(url, files=multipart(
            {"base_version": 1, "offset_x": 160, "offset_y": 60}, png_rect(20, 20))),
        "clear the flag": lambda: logged_in.post(f"{TINY}/boxes/img_a_b01/decision",
                                                 json={"decision": "cleared"}),
    }[change]()

    assert response.status_code == 200
    image = logged_in.get(f"{TINY}/images/img_a").json()
    assert image["status"] == "in_progress"
    assert not all(box["resolved"] for box in image["boxes"])
    assert "img_a" in logged_in.get(f"{TINY}/queue").json()["next"]
    assert logged_in.get(f"{TINY}/review").json() == []


@pytest.mark.parametrize("change", ["delete one of two", "unlink one of two",
                                    "redraw in the same box", "relabel"])
def test_a_review_change_that_leaves_every_box_resolved_keeps_the_image_done(
        logged_in, new_annotation, png_rect, tiny_project, change):
    first, _ = finished_img_a(logged_in, new_annotation)
    before = image_row(tiny_project)
    other = make_label(logged_in, "Restauração")
    url = f"{TINY}/annotations/{first['annotation_id']}"

    response = {
        "delete one of two": lambda: logged_in.delete(url, params={"base_version": 1}),
        "unlink one of two": lambda: logged_in.put(f"{url}/links",
                                                   json={"base_version": 1, "box_ids": []}),
        "redraw in the same box": lambda: logged_in.put(url, files=multipart(
            {"base_version": 1, "offset_x": 70, "offset_y": 70}, png_rect(10, 10))),
        "relabel": lambda: logged_in.put(url, files=multipart(
            {"base_version": 1, "label_id": other["label_id"]})),
    }[change]()

    assert response.status_code == 200
    assert image_row(tiny_project) == before                  # done, by whom and when: unchanged
    assert "img_a" not in logged_in.get(f"{TINY}/queue").json()["next"]


def test_the_boxes_file_is_read_again_when_it_is_edited(logged_in, tiny_project):
    # (load_boxes keeps the parsed file while it is unchanged; a request after an edit sees it)
    assert logged_in.get(f"{TINY}/images/img_b").json()["boxes"] == []
    boxes = json.loads(tiny_project.boxes_file.read_text(encoding="utf-8"))
    boxes["img_b"] = [{"box_id": "img_b_b00", "xmin": 5, "ymin": 5, "xmax": 25, "ymax": 25}]
    tiny_project.boxes_file.write_text(json.dumps(boxes), encoding="utf-8")

    [box] = logged_in.get(f"{TINY}/images/img_b").json()["boxes"]

    assert box["box_id"] == "img_b_b00"
    assert logged_in.post(f"{TINY}/images/img_b/done").status_code == 409


# --------------------------------------------------------------------------- unknown things


def test_unknown_ids_are_404(logged_in, tiny_project):
    urls = [
        f"{TINY}/images/..%2Fetc",                       # a path as an image id
        f"{TINY}/images/..%2Fetc/display.png",
        f"{TINY}/images/..",
        f"{TINY}/images/img_a.png",                      # a file name is not an image id
        f"{TINY}/images/img_zz",
        f"{TINY}/images/img_zz/display.png",
        "/api/projects/nope/queue",                      # an unknown project
        "/api/projects/..%2F..%2Fetc/queue",
        "/api/projects/../queue",
        f"/api/projects/{tiny_project.dir}/queue",
        f"{TINY}/annotations/999/mask.png",              # an unknown annotation
        f"{TINY}/annotations/abc/mask.png",
    ]
    for url in urls:
        response = logged_in.get(url)
        assert response.status_code == 404, url
    assert logged_in.get("/api/projects/nope/queue").json()["error"] == "unknown_project"
    assert logged_in.get(f"{TINY}/images/img_zz").json()["error"] == "unknown_image"
    assert logged_in.get(f"{TINY}/annotations/999/mask.png").json()["error"] == "unknown_annotation"


@pytest.mark.parametrize("annotation_id", ["abc", "1.5", "-1", "+1", " 1", "١", "9" * 30, "0x1"])
def test_an_annotation_number_that_is_not_a_plain_number_is_404_not_a_complaint(
        logged_in, annotation_id):
    for response in (logged_in.get(f"{TINY}/annotations/{annotation_id}/mask.png"),
                     logged_in.delete(f"{TINY}/annotations/{annotation_id}",
                                      params={"base_version": 1}),
                     logged_in.put(f"{TINY}/annotations/{annotation_id}/links",
                                   json={"base_version": 1, "box_ids": []})):
        assert response.status_code == 404
        assert response.json()["error"] == "unknown_annotation"


def test_projects_isolated_over_api(logged_in_two_projects, new_annotation):
    client = logged_in_two_projects
    carie = make_label(client, "Cárie", "tiny")
    drawn = new_annotation(client, carie["label_id"], project="tiny").json()

    # the labels of one project are not the labels of the other
    assert client.get(f"{PLAIN}/labels").json() == []
    assert [label["name"] for label in client.get(f"{TINY}/labels").json()] == ["Cárie"]
    # nor are the annotations: both have an image "img_a", and only one has a drawing on it
    assert client.get(f"{PLAIN}/images/img_a").json()["annotations"] == []
    assert len(client.get(f"{TINY}/images/img_a").json()["annotations"]) == 1
    # a number from one project is unknown in the other: annotations ...
    assert client.get(f"{PLAIN}/annotations/{drawn['annotation_id']}/mask.png").status_code == 404
    deleted = client.delete(f"{PLAIN}/annotations/{drawn['annotation_id']}",
                            params={"base_version": 1})
    assert deleted.status_code == 404
    # ... labels ...
    refused = new_annotation(client, carie["label_id"], project="plain")
    assert refused.status_code == 422 and refused.json()["error"] == "unknown_label"
    assert client.delete(f"{PLAIN}/labels/{carie['label_id']}").status_code == 404
    # ... and boxes
    assert client.post(f"{PLAIN}/boxes/img_a_b00/decision",
                       json={"decision": "wrong_box"}).status_code == 404
    # the progress and the status of an image are kept apart too
    assert client.post(f"{PLAIN}/images/img_b/done").status_code == 200
    by_name = {entry["name"]: entry for entry in client.get("/api/projects").json()}
    assert (by_name["plain"]["images_done"], by_name["tiny"]["images_done"]) == (1, 0)
    assert client.get(f"{TINY}/images/img_b").json()["status"] == "todo"
    assert client.get(f"{TINY}/queue").json()["next"] == ["img_c", "img_a", "img_b"]


# --------------------------------------------------------------------------- the shape of errors


# One request for each kind of failure the API can answer with.
FAILURES = [
    ("GET", "/api/projects/nope/queue", {}),                                  # 404 project
    ("GET", f"{TINY}/images/img_zz", {}),                                     # 404 image
    ("GET", f"{TINY}/annotations/999/mask.png", {}),                          # 404 annotation
    ("POST", f"{TINY}/boxes/img_a_b99/decision", {"json": {"decision": "cleared"}}),   # 404 box
    ("DELETE", f"{TINY}/labels/99", {}),                                      # 404 label
    ("POST", f"{TINY}/labels", {"json": {"name": ""}}),                       # 422 label
    ("POST", f"{TINY}/labels", {"json": {}}),                                 # 422 request
    ("DELETE", f"{TINY}/annotations/1", {}),                                  # 422 request
    ("POST", f"{TINY}/images/img_a/done", {}),                                # 409 unresolved
    ("PUT", f"{TINY}/labels", {}),                                            # 405 method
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
    response = logged_in.post(f"{TINY}/labels", json={"force": "yes"})

    assert response.status_code == 422
    fields = {detail["field"] for detail in response.json()["details"]}
    assert fields == {"body.name", "body.force"}
    assert "name" in response.json()["message"]


def test_an_unexpected_failure_is_still_a_json_answer_without_internals(root, monkeypatch):
    def explode(conn):
        raise RuntimeError("boom: a secret detail")

    monkeypatch.setattr(server.labels, "list_labels", explode)
    with open_client(root, raise_server_exceptions=False) as test_client:
        log_in(test_client)
        response = test_client.get(f"{TINY}/labels")

    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    assert "secret detail" not in response.text


def test_even_the_answer_to_an_unexpected_failure_is_not_to_be_kept(root, monkeypatch):
    # Starlette sends this answer from outside every middleware, so it is given the header itself.
    monkeypatch.setattr(server.labels, "list_labels", lambda conn: 1 / 0)
    with open_client(root, raise_server_exceptions=False) as test_client:
        log_in(test_client)
        response = test_client.get(f"{TINY}/labels")

    assert response.status_code == 500
    assert response.headers.get_list("cache-control") == ["no-store"]


def test_a_damaged_boxes_file_is_a_500_that_names_the_file(logged_in, tiny_project):
    tiny_project.boxes_file.write_text("{not json", encoding="utf-8")

    response = logged_in.get(f"{TINY}/images/img_a")

    assert response.status_code == 500
    assert response.json()["error"] == "project_error"
    assert str(tiny_project.boxes_file) in response.json()["message"]
    assert logged_in.get(f"{TINY}/labels").status_code == 200       # the rest of the project works


# --------------------------------------------------------------------------- connections


def test_overlapping_requests_each_use_a_connection_of_their_own(root, tiny_project):
    # SQLite connections may only be used by the thread that made them, and a sync route of
    # FastAPI is run in a thread of a pool that need not be the same one twice (it also would
    # not be if the connection were made in a dependency). Many overlapping reads and writes
    # must all work, and none may be lost.
    app = server.create_app(root, PASSCODE, SECRET)
    cookie = make_session("pai", SECRET, time.time())

    async def overlapping_requests():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test",
                                     cookies={"annot_session": cookie}) as browser:
            calls = []
            for _ in range(12):
                calls += [browser.get(f"{TINY}/images/img_a"),
                          browser.post(f"{TINY}/images/img_a/heartbeat", json={"seconds": 1}),
                          browser.get(f"{TINY}/labels"),
                          browser.get(f"{TINY}/queue")]
            return await asyncio.gather(*calls)

    responses = asyncio.run(overlapping_requests())

    assert [response.status_code for response in responses] == [200] * 48
    assert image_row(tiny_project)["active_seconds"] == 12          # all 12 heartbeats counted

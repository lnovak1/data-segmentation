"""Tests for ``annotator/scripts/make_dev_project.py``, which makes the practice projects ``dev`` and ``dev-plain``.

The script runs on the Mac, beside the stack, and does two things: it writes the tiny made-up dataset into the data
folder (``data/dev/`` with boxes and a queue file, ``data/dev-plain/`` with pictures only), and it asks the running
server to make the two projects from it, through the admin API, as the admin screen does.

The second half talks HTTP through one function, ``call(method, path, body) -> (status, answer)``, which keeps the
cookies between calls as a browser does. That is what makes it testable without a server: a test hands in its own
``call``. Here it is ``AdminApi`` below: a ``call`` over the **real admin API**, the ``app`` fixture's whole app (the
routes of ``interfaces/web/admin_api.py``, the use cases and the test database) reached through a ``TestClient``. So
the projects these tests look at are made by the very code that makes the real one, and a change of the admin API that
the script cannot follow fails here.

What is checked: the files; the two projects and their settings; a second run that changes nothing; a refusal of
the server; where the admin passcode comes from (the environment, then ``.env``); the real ``call``, against a
tiny local server (JSON bodies, the cookie kept, error answers handed back); ``--data-only``, which needs no server;
and an unreachable server or a folder that cannot be written, each one line and not a traceback.

No test reads the repository's real ``.env``: it holds the user's passcodes (see ``no_real_settings``).
"""

import importlib.util
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import warnings
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

with warnings.catch_warnings():
    # Starlette 1.x would like its TestClient to run on the `httpx2` package and says so when it
    # finds `httpx`, the package that pyproject.toml lists for the tests. The warning is about
    # which package is installed, not about this code. Delete this block when the test
    # dependency is changed to httpx2.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from annotator.interfaces.web import login

from conftest import TEST_ADMIN_PASSCODE, TINY_QUEUE_ORDER

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_dev_project.py"

PICTURES = ("img_a.png", "img_b.png", "img_c.jpg")


def load_script():
    """The script as a module (it is a file in scripts/, not a package). Loading it runs none of its work."""
    spec = importlib.util.spec_from_file_location("make_dev_project", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load_script()


@pytest.fixture(autouse=True)
def no_real_settings(monkeypatch, tmp_path):
    """Keep every test away from the real ``.env`` of the repository: it holds the user's passcodes.

    The admin passcode comes from the environment, and the file the script would read when it is not there is a
    file of the test that does not exist.
    """
    monkeypatch.setenv("ANNOTATOR_ADMIN_PASSCODE", TEST_ADMIN_PASSCODE)
    monkeypatch.setattr(script, "ENV_FILE", tmp_path / "no-such" / ".env")


@pytest.fixture(autouse=True)
def no_pause_after_a_wrong_passcode(monkeypatch):
    """A wrong passcode is answered after a pause (a second), and every login waits for its turn, a second after the
    one before. The tests here are not about that, and the script logs in every time it runs, so the pause is taken
    away; the pacing is tested where it is written (``test_web_app.py``)."""
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0)


class AdminApi:
    """The ``call`` of the script over the real admin API: ``admin_api(method, path, body) -> (status, answer)``.

    It sends each request to the app through a ``TestClient``, a browser stand-in that keeps the cookies, so the
    admin's cookie from the login of the first call goes with the others, as it does with the script's own
    ``http_caller``. The answer is the status and the decoded JSON, an error's included. Each ``AdminApi`` is a
    browser of its own (its own cookies, as a second run of the script is); they share the app and its database.
    ``calls`` lists every request.
    """

    def __init__(self, app):
        self.browser = TestClient(app)
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, method: str, path: str, body: dict | None) -> tuple[int, object]:
        self.calls.append((method, path, body))
        response = self.browser.request(method, path, json=body)
        return response.status_code, response.json()

    def created(self) -> list[str]:
        """The names of the projects the script asked to make, in order."""
        return [body["name"] for method, path, body in self.calls if (method, path) == ("POST", "/api/admin/projects")]


def by_name(summaries: list[dict]) -> dict[str, dict]:
    return {summary["name"]: summary for summary in summaries}


# --------------------------------------------------------------------------- the files


def test_writes_dev_with_boxes_and_dev_plain_without(tmp_path):
    data = tmp_path / "data"

    folders = script.write_dev_data(data)

    assert folders == [data / "dev", data / "dev-plain"]
    for folder in folders:
        assert sorted(path.name for path in (folder / "images").iterdir()) == list(PICTURES)
    assert (data / "dev" / "boxes.json").is_file() and (data / "dev" / "splits.json").is_file()
    assert not (data / "dev-plain" / "boxes.json").exists() and not (data / "dev-plain" / "splits.json").exists()


# --------------------------------------------------------------------------- the projects


def test_creates_both_projects_through_the_admin_api(app, services, data_root, capsys):
    script.write_dev_data(data_root)
    admin_api = AdminApi(app)

    lines = script.create_dev_projects(admin_api)

    assert lines == ["made dev", "made dev-plain"]
    assert capsys.readouterr().out.splitlines() == lines
    assert admin_api.calls[0] == ("POST", "/api/admin/login", {"passcode": TEST_ADMIN_PASSCODE})
    projects = by_name(services.projects.summaries())
    dev, plain = projects["dev"], projects["dev-plain"]
    assert (dev["images_dir"], dev["boxes_file"], dev["queue_file"]) == ("dev/images", "dev/boxes.json",
                                                                          "dev/splits.json")
    assert dev["queue_order"] == TINY_QUEUE_ORDER
    assert (dev["images_total"], dev["boxes_total"]) == (3, 3)
    assert (plain["images_dir"], plain["boxes_file"], plain["queue_file"]) == ("dev-plain/images", None, None)
    assert (plain["queue_order"], plain["images_total"], plain["boxes_total"]) == ([], 3, 0)
    # The expert sees them, dev queued like the real project: img_c, then img_a, then img_b.
    assert {"dev", "dev-plain"} <= {project["name"] for project in services.work.projects()}
    assert services.work.queue("dev")["next"] == ["img_c", "img_a", "img_b"]


def test_a_second_run_changes_nothing_and_says_so(app, services, data_root, capsys):
    script.write_dev_data(data_root)
    script.create_dev_projects(AdminApi(app))
    before = services.projects.summaries()
    capsys.readouterr()

    second = AdminApi(app)
    lines = script.create_dev_projects(second)

    assert lines == ["dev already exists", "dev-plain already exists"]
    assert capsys.readouterr().out.splitlines() == lines
    assert second.created() == []                        # it did not even ask
    assert services.projects.summaries() == before


def test_only_the_project_that_is_missing_is_made(app, services, data_root, capsys):
    script.write_dev_data(data_root)
    script.create_dev_projects(AdminApi(app))
    services.projects.delete("dev-plain")

    admin_api = AdminApi(app)
    lines = script.create_dev_projects(admin_api)

    assert lines == ["dev already exists", "made dev-plain"]
    assert admin_api.created() == ["dev-plain"]


def test_a_refusal_of_the_server_is_an_error_that_says_what_it_answered(app, data_root):
    # No files written: the server finds no images folder, and says so.
    with pytest.raises(script.ScriptError) as refused:
        script.create_dev_projects(AdminApi(app))

    message = str(refused.value)
    assert "409" in message and "dev" in message and "\n" not in message


def test_a_wrong_admin_passcode_is_an_error(app, monkeypatch):
    monkeypatch.setenv("ANNOTATOR_ADMIN_PASSCODE", "not-the-passcode")

    with pytest.raises(script.ScriptError, match="401"):
        script.create_dev_projects(AdminApi(app))


# --------------------------------------------------------------------------- the admin passcode


def test_the_admin_passcode_comes_from_the_environment_first(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("ANNOTATOR_ADMIN_PASSCODE=from-the-file\n", encoding="utf-8")

    assert script.admin_passcode({"ANNOTATOR_ADMIN_PASSCODE": " from-the-environment "}, env_file) \
        == "from-the-environment"


@pytest.mark.parametrize("line, passcode", [
    ("ANNOTATOR_ADMIN_PASSCODE=admin-pass", "admin-pass"),
    ("ANNOTATOR_ADMIN_PASSCODE = admin-pass  # the admin's", "admin-pass"),
    ("export ANNOTATOR_ADMIN_PASSCODE=admin-pass", "admin-pass"),
    ("ANNOTATOR_ADMIN_PASSCODE='a #hash and $dollar'", "a #hash and $dollar"),
    ('ANNOTATOR_ADMIN_PASSCODE="with spaces"', "with spaces"),
])
def test_without_it_the_admin_passcode_is_read_from_the_env_file(tmp_path, line, passcode):
    env_file = tmp_path / ".env"
    env_file.write_text(f"# the settings\nPOSTGRES_PASSWORD=x\n\n{line}\nANNOTATOR_PASSCODE=1234\n", encoding="utf-8")

    assert script.admin_passcode({}, env_file) == passcode


def test_no_admin_passcode_anywhere_is_an_error_that_says_where_to_put_it(tmp_path):
    with pytest.raises(script.ScriptError, match="ANNOTATOR_ADMIN_PASSCODE"):
        script.admin_passcode({}, tmp_path / ".env")


# --------------------------------------------------------------------------- HTTP


class RecordingHandler(BaseHTTPRequestHandler):
    """A tiny server for one test: it notes every request down. The login sets a cookie; any GET is a 404."""

    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._note(body)
        self._answer(200, {}, cookie="annot_admin=token-1; Path=/; HttpOnly")

    def do_GET(self):
        self._note(None)
        self._answer(404, {"error": "not_found", "message": "Not Found"})

    def _note(self, body):
        self.seen.append((self.command, self.path, self.headers.get("Content-Type"), self.headers.get("Cookie"), body))

    def _answer(self, status, body, cookie=None):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):       # quiet: the test reads what was noted down
        pass


def test_http_caller_sends_json_keeps_the_cookie_and_hands_back_error_answers():
    RecordingHandler.seen = []
    # A plain TCP server under the handler: http.server's HTTPServer would first look up the computer's name,
    # which on some networks takes half a minute.
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), RecordingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        call = script.http_caller(f"http://127.0.0.1:{server.server_address[1]}/")

        assert call("POST", "/api/admin/login", {"passcode": "p"}) == (200, {})
        assert call("GET", "/api/admin/projects", None) == (404, {"error": "not_found", "message": "Not Found"})
    finally:
        server.shutdown()
        server.server_close()

    assert RecordingHandler.seen == [
        ("POST", "/api/admin/login", "application/json", None, {"passcode": "p"}),     # JSON, as admin writes must be
        ("GET", "/api/admin/projects", None, "annot_admin=token-1", None),             # the login's cookie goes along
    ]


# --------------------------------------------------------------------------- the script as a whole


def test_data_only_writes_the_files_and_calls_nothing(tmp_path, monkeypatch, capsys):
    def no_server(url):
        raise AssertionError(f"--data-only must not talk to a server ({url})")

    monkeypatch.setattr(script, "http_caller", no_server)

    code = script.main(["--data", str(tmp_path / "data"), "--data-only"])

    assert code == 0
    for name in ("dev", "dev-plain"):
        assert (tmp_path / "data" / name / "images" / "img_a.png").is_file()
    captured = capsys.readouterr()
    assert "dev" in captured.out and captured.err == ""


@pytest.mark.skipif(os.name == "nt", reason="the folder is made read-only with POSIX permissions")
def test_a_data_folder_that_cannot_be_written_is_one_line_not_a_traceback(tmp_path, capsys):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("this account can write to a read-only folder (root?)")
        code = script.main(["--data", str(locked / "data"), "--data-only"])
    finally:
        locked.chmod(0o700)

    assert code == 1
    error = capsys.readouterr().err
    assert error.startswith("error: the files could not be written") and error.count("\n") == 1


def free_port() -> int:
    """A port of this computer on which nothing listens (it was free a moment ago)."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_an_unreachable_server_is_one_line_not_a_traceback(tmp_path):
    # Run as a person runs it, as a program of its own, so that what is checked is what a person sees.
    url = f"http://127.0.0.1:{free_port()}"
    environment = {**os.environ, "ANNOTATOR_ADMIN_PASSCODE": TEST_ADMIN_PASSCODE}

    result = subprocess.run([sys.executable, str(SCRIPT), "--data", str(tmp_path / "data"), "--url", url],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, check=False)

    assert result.returncode == 1
    assert result.stderr.startswith("error: ") and result.stderr.count("\n") == 1
    assert url in result.stderr and "docker compose up -d" in result.stderr
    assert "Traceback" not in result.stderr
    assert (tmp_path / "data" / "dev" / "boxes.json").is_file()          # the data have been written all the same
    assert (tmp_path / "data" / "dev-plain" / "images" / "img_c.jpg").is_file()

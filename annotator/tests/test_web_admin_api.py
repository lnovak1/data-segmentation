"""Tests for the admin API (annotator.interfaces.web.admin_api): the routes of the admin screen, over PostgreSQL.

The admin screen (``web/admin/``) talks to these routes, so they are tested the way it uses them: through a
``TestClient`` (a browser stand-in that keeps cookies) in front of the whole app, which is the program itself, the
routes, the use cases (``ProjectSetup``) and the adapters over the test database and a data folder in ``tmp_path``,
wired by the composition root (``annotator.bootstrap``) as the program wires them. The fixtures are in ``conftest.py``:

    data_root    tmp_path/data, with the tiny dataset in tiny/ (images, boxes.json, splits.json) and in plain/
                 (the images only). Nothing in it is a project yet: these tests make them, through the API
    services     the use cases over the test database (emptied first) and that data folder
    app          the whole app, with the session secret of the test database; no project is made

and two of this module::

    admin        a browser logged in as the admin (``POST /api/admin/login`` with "admin-pass")
    expert       a second browser on the same app, logged in as the expert "pai": what the iPad would see

What is checked is what the admin screen counts on, in the order of the spec (section 7.2): the folders it offers,
the check that writes nothing, the creation, the change of the queue order and the archiving, the refresh, the
deletion, who may ask, and the rule that every write is JSON. (The export's three routes have a file of their
own, ``test_web_admin_export.py``, and the backups' two ``test_web_admin_backups.py``; here they are only part of the
lists of all the routes.) The checks of the
project set-up itself (every problem a request can have, every line of a report) are the use cases'
(``test_application_projects.py``); here a request is made only to see how a route turns one into its answer.

**A path outside the data root is told in two ways.** In the form, a path is part of a request that is *checked*: the
use case lists every problem of the request in the report (200 for the check, 409 ``project_problems`` for the
creation), so that the admin fixes them in one go. A project that exists is different: its images folder is looked at
again by Refresh, and when the folder cannot be read (it is gone, or a link has made it lead outside the data root) the
request cannot be carried out at all, which is 422 ``invalid_path``. Both are tested.

The pause after a wrong passcode, and the turns of the logins, are taken away by an autouse fixture: some tests log
in twice (the admin and the expert), and the pacing is tested where it is written (``test_web_app.py``).
"""

import os
import re
import shutil
import warnings
from html.parser import HTMLParser
from urllib.parse import urljoin

import pytest
from PIL import Image

with warnings.catch_warnings():
    # Starlette 1.x would like its TestClient to run on the `httpx2` package and says so when it
    # finds `httpx`, the package that pyproject.toml lists for the tests. The warning is about
    # which package is installed, not about this code. Delete this block when the test
    # dependency is changed to httpx2.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from annotator.interfaces.web import login
from annotator.interfaces.web.text import RequestBody

from conftest import TEST_ADMIN_PASSCODE, TEST_PASSCODE, TINY_QUEUE_ORDER

ADMIN = "/api/admin"
PROJECTS = f"{ADMIN}/projects"

# The two requests the tests make projects with: the tiny dataset with its boxes and its queue file, and the same
# pictures without either. The paths are relative to the data root, as the form sends them.
TINY = {"name": "tiny", "images_dir": "tiny/images", "boxes_file": "tiny/boxes.json",
        "queue_file": "tiny/splits.json", "queue_order": TINY_QUEUE_ORDER}
PLAIN = {"name": "plain", "images_dir": "plain/images"}

# The keys of a project's summary: the admin screen reads every one of them.
SUMMARY_KEYS = {"name", "archived", "created_at", "images_dir", "boxes_file", "queue_file", "queue_order", "groups",
                "images_total", "images_done", "images_missing", "boxes_total", "boxes_resolved", "annotations",
                "last_activity", "can_delete"}


@pytest.fixture(autouse=True)
def no_pause_after_a_wrong_passcode(monkeypatch):
    """A wrong passcode is answered after a pause (a second), and every login waits for its turn, a second
    after the one before. The tests here are not about that, and some log in twice, so the pause is taken away."""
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
    """A second browser on the same app, logged in as the expert ``pai``: what the iPad would see."""
    with TestClient(app) as browser:
        response = browser.post("/api/login", json={"passcode": TEST_PASSCODE, "annotator": "pai"})
        assert response.status_code == 200, response.text
        yield browser


def write(browser, method, path, body=None):
    """A request of the admin screen: every write says that it is JSON, even one that has nothing to say.

    (``TestClient.delete`` takes no ``json=``, hence ``request``.) The admin page's ``api()`` does the same: the
    middleware refuses any other write with 415 (spec 7.3).
    """
    return browser.request(method, f"{ADMIN}{path}", json={} if body is None else body)


def make(browser, body):
    """Make a project through the API and return its summary."""
    response = write(browser, "POST", "/projects", body)
    assert response.status_code == 201, response.text
    return response.json()


def names(browser) -> list[str]:
    """The names of the projects that the admin's list shows."""
    return [project["name"] for project in browser.get(PROJECTS).json()]


# --------------------------------------------------------------------------- the router


def test_the_router_has_the_routes_of_the_spec_and_no_others():
    # The admin page was written against these addresses (spec 7.2). The login is the app's own route. (A router adds
    # its prefix to the path it reports.)
    from annotator.interfaces.web import admin_api

    routes = {(method, route.path) for route in admin_api.router.routes for method in route.methods}

    assert routes == {
        ("GET", "/admin/data"),
        ("POST", "/admin/projects/check"),
        ("POST", "/admin/projects"),
        ("GET", "/admin/projects"),
        ("PATCH", "/admin/projects/{project}"),
        ("POST", "/admin/projects/{project}/refresh"),
        ("DELETE", "/admin/projects/{project}"),
        ("POST", "/admin/projects/{project}/exports"),
        ("GET", "/admin/projects/{project}/exports"),
        ("GET", "/admin/projects/{project}/exports/{file}"),
        ("POST", "/admin/backups"),
        ("GET", "/admin/backups"),
    }


def test_every_body_that_the_admin_api_reads_refuses_a_nul_and_is_strict():
    # One rule, inherited from one base model (``RequestBody`` of text.py, through ``StrictBody``): a body added
    # later cannot forget it. And strict, so that 5 is not taken for "5" and "yes" is not taken for true.
    from annotator.interfaces.web import admin_api

    bodies = [value for value in vars(admin_api).values()
              if isinstance(value, type) and issubclass(value, RequestBody) and value.__module__ == admin_api.__name__]

    assert {body.__name__ for body in bodies} == {"ProjectBody", "ProjectPatch", "ExportBody"}
    assert all(body.model_config.get("strict") is True for body in bodies)


class References(HTMLParser):
    """The addresses that a page loads: the ``href`` of its stylesheets and the ``src`` of its scripts."""

    def __init__(self):
        super().__init__()
        self.found: list[str] = []

    def handle_starttag(self, tag, attrs):
        wanted = {"link": "href", "script": "src"}.get(tag)
        self.found += [value for name, value in attrs if name == wanted and value]


def test_the_admin_page_is_served_at_admin_and_so_is_everything_it_loads(app):
    # The page holds no data, so it needs no login (the API behind it does). It is a file of the web folder; what it
    # loads is another: a stylesheet, and the modules of the admin's JavaScript, which import the iPad page's
    # (api.js, i18n.js, ui.js...). Every one must be served, or the page is blank: the walk follows each import.
    with TestClient(app) as stranger:
        page = stranger.get("/admin/")
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert page.headers["cache-control"] == "no-cache"
        assert stranger.get("/admin", follow_redirects=False).headers["location"].endswith("/admin/")

        references = References()
        references.feed(page.text)
        assert sorted(urljoin("/admin/", reference) for reference in references.found) \
            == ["/app.css", "/js/admin/main.js"]                       # nothing from another site

        served, pending = set(), ["/app.css", "/js/admin/main.js"]
        while pending:
            path = pending.pop()
            if path in served:
                continue
            served.add(path)
            response = stranger.get(path)
            assert response.status_code == 200, path
            if path.endswith(".js"):
                pending += [urljoin(path, name) for name in re.findall(r'from "(\.[^"]+)"', response.text)]

    assert {"/js/admin/logic.js", "/js/admin/actions.js", "/js/admin/project.js", "/js/admin/new-project.js",
            "/js/admin/projects.js", "/js/admin/login.js", "/js/api.js", "/js/i18n.js", "/js/ui.js",
            "/js/routes.js"} <= served


def test_the_answers_of_the_admin_api_are_not_to_be_kept(admin):
    # Every answer under /api/ says no-store (app.py: NoStore); the lists are the patients' project data.
    assert admin.get(f"{ADMIN}/data").headers.get_list("cache-control") == ["no-store"]
    assert admin.get(PROJECTS).headers.get_list("cache-control") == ["no-store"]


# --------------------------------------------------------------------------- what the form offers


def test_data_lists_the_folders_and_json_files_of_the_data_root(admin, data_root):
    # An extra dataset with a hidden folder and a deep one, which the listing leaves out, and a JSON file.
    (data_root / "extra").mkdir()
    (data_root / "extra" / "mapping.json").write_text("{}", encoding="utf-8")
    (data_root / ".hidden").mkdir()
    shutil.copy(data_root / "plain" / "images" / "img_a.png", data_root / ".hidden")
    deep = data_root / "a" / "b" / "c" / "d"
    deep.mkdir(parents=True)
    shutil.copy(data_root / "plain" / "images" / "img_a.png", deep)

    response = admin.get(f"{ADMIN}/data")

    assert response.status_code == 200
    assert response.json() == {
        "folders": [{"path": "plain/images", "images": 3}, {"path": "tiny/images", "images": 3}],
        "json_files": ["extra/mapping.json", "tiny/boxes.json", "tiny/splits.json"],
    }


# --------------------------------------------------------------------------- check


def test_check_returns_the_report_and_creates_nothing(admin, services):
    response = write(admin, "POST", "/projects/check", TINY)

    assert response.status_code == 200
    assert response.json() == {
        "name": "tiny", "images": 3, "boxes": 3,
        "groups": [{"name": "test_expert_priority", "images": 1}, {"name": "test", "images": 1},
                   {"name": "val", "images": 0}, {"name": "train", "images": 1}],
        "queue_order": TINY_QUEUE_ORDER,
        "problems": [],
        "warnings": ["the queue order names the group 'val', which the queue file does not have"],
    }
    assert names(admin) == []
    assert services.projects.summaries() == []


def test_check_fills_in_the_queue_order_from_the_queue_file(admin):
    # The form asks without an order and shows the file's groups, in the file's order, to be reordered.
    body = {key: value for key, value in TINY.items() if key != "queue_order"}

    report = write(admin, "POST", "/projects/check", body).json()

    assert report["queue_order"] == ["test_expert_priority", "test", "train"]
    assert [group["name"] for group in report["groups"]] == ["test_expert_priority", "test", "train"]
    assert report["problems"] == [] and report["warnings"] == []


def test_check_lists_the_problems_it_finds_and_is_still_a_200(admin):
    # A check is a question, not a command: "this has problems" is its answer, not a failure of the request.
    body = {"name": "bad name", "images_dir": "tiny/nowhere", "boxes_file": "tiny/boxes.json"}

    response = write(admin, "POST", "/projects/check", body)

    assert response.status_code == 200
    problems = response.json()["problems"]
    assert len(problems) >= 2                                     # the name and the folder, both at once
    assert any("project name" in line for line in problems)
    assert any(line.startswith("images folder:") for line in problems)
    assert names(admin) == []


@pytest.mark.parametrize("path", ["../outside", "/etc", "tiny/../../x", ".hidden/images", "tiny//images"])
def test_a_path_that_is_not_inside_the_data_root_is_a_problem_in_the_report(admin, path):
    report = write(admin, "POST", "/projects/check", {"name": "x", "images_dir": path}).json()

    assert report["problems"], path
    assert "is not a path inside the data folder" in report["problems"][0]
    assert names(admin) == []


# --------------------------------------------------------------------------- create


def test_create_makes_the_project_and_the_expert_sees_it(admin, expert):
    response = write(admin, "POST", "/projects", TINY)

    assert response.status_code == 201
    summary = response.json()
    assert set(summary) == SUMMARY_KEYS
    assert (summary["name"], summary["archived"], summary["images_total"], summary["boxes_total"]) \
        == ("tiny", False, 3, 3)
    assert (summary["images_dir"], summary["boxes_file"], summary["queue_file"]) \
        == ("tiny/images", "tiny/boxes.json", "tiny/splits.json")
    assert summary["queue_order"] == TINY_QUEUE_ORDER and summary["groups"] == ["test", "test_expert_priority", "train"]
    assert (summary["annotations"], summary["last_activity"], summary["can_delete"]) == (0, None, True)
    assert admin.get(PROJECTS).json() == [summary]
    # The iPad sees it, in the order of the queue file: img_c first, then img_a, then img_b.
    assert expert.get("/api/projects").json() == [
        {"name": "tiny", "images_total": 3, "images_done": 0, "boxes_total": 3, "boxes_resolved": 0}]
    assert expert.get("/api/projects/tiny/queue").json()["next"] == ["img_c", "img_a", "img_b"]


def test_create_takes_a_project_without_boxes_and_without_a_queue_file(admin, expert):
    summary = make(admin, PLAIN)

    assert (summary["boxes_file"], summary["queue_file"], summary["queue_order"], summary["boxes_total"]) \
        == (None, None, [], 0)
    assert expert.get("/api/projects/plain/queue").json()["next"] == ["img_a", "img_b", "img_c"]


def test_create_with_problems_is_409_project_problems_with_the_report(admin):
    body = {"name": "tiny", "images_dir": "tiny/nowhere", "boxes_file": "tiny/boxes.json"}

    response = write(admin, "POST", "/projects", body)

    assert response.status_code == 409
    answer = response.json()
    assert set(answer) == {"error", "message", "report"}
    assert answer["error"] == "project_problems"
    assert answer["message"].startswith("the project has ") and "images folder:" in answer["message"]
    # The report is the one a check gives (all the problems, not only the first), for the page to show.
    assert answer["report"] == write(admin, "POST", "/projects/check", body).json()
    assert any(line.startswith("images folder:") for line in answer["report"]["problems"])
    assert names(admin) == []                                     # and nothing was made


def test_a_name_taken_in_another_case_is_reported(admin):
    make(admin, PLAIN)
    taken = {**PLAIN, "name": "PLAIN"}

    report = write(admin, "POST", "/projects/check", taken).json()
    refused = write(admin, "POST", "/projects", taken)

    assert len(report["problems"]) == 1
    assert "'PLAIN' already exists" in report["problems"][0] and "ignoring case" in report["problems"][0]
    assert refused.status_code == 409 and refused.json()["error"] == "project_problems"
    assert refused.json()["report"]["problems"] == report["problems"]
    assert names(admin) == ["plain"]


def test_an_archived_project_keeps_its_name(admin):
    make(admin, PLAIN)
    write(admin, "PATCH", "/projects/plain", {"archived": True})

    report = write(admin, "POST", "/projects/check", {**PLAIN, "name": "Plain"}).json()

    assert any("already exists" in line for line in report["problems"])


def test_a_bad_queue_order_is_a_problem_of_the_request_not_a_failure(admin):
    body = {**TINY, "queue_order": ["test", "test"]}

    check = write(admin, "POST", "/projects/check", body)
    create = write(admin, "POST", "/projects", body)

    assert check.status_code == 200 and any("more than once" in line for line in check.json()["problems"])
    assert create.status_code == 409 and create.json()["error"] == "project_problems"
    assert names(admin) == []


# --------------------------------------------------------------------------- change: queue order and archive


def test_patch_changes_the_queue_order_and_the_expert_queue_follows(admin, expert):
    make(admin, TINY)
    assert expert.get("/api/projects/tiny/queue").json()["next"] == ["img_c", "img_a", "img_b"]

    new_order = ["train", "test", "test_expert_priority", "val"]

    response = write(admin, "PATCH", "/projects/tiny", {"queue_order": new_order})

    assert response.status_code == 200
    summary = response.json()
    assert summary["queue_order"] == new_order
    assert admin.get(PROJECTS).json() == [summary]
    # img_b is in the group that now comes first; img_c is in "test" before it is in the priority list.
    assert expert.get("/api/projects/tiny/queue").json()["next"] == ["img_b", "img_c", "img_a"]


def test_patch_refuses_a_queue_order_that_names_a_group_twice_and_changes_nothing(admin, expert):
    before = make(admin, TINY)

    for order in (["test", "test"], ["test", " "], ["test", ""]):
        response = write(admin, "PATCH", "/projects/tiny", {"queue_order": order})
        assert response.status_code == 422, order
        assert response.json()["error"] == "invalid_request"

    assert admin.get(PROJECTS).json() == [before]
    assert expert.get("/api/projects/tiny/queue").json()["next"] == ["img_c", "img_a", "img_b"]


def test_a_patch_with_nothing_in_it_changes_nothing(admin):
    before = make(admin, TINY)

    response = write(admin, "PATCH", "/projects/tiny", {})

    assert response.status_code == 200 and response.json() == before


def test_a_patch_can_change_the_order_and_archive_in_one_request(admin):
    make(admin, TINY)

    summary = write(admin, "PATCH", "/projects/tiny", {"queue_order": ["train"], "archived": True}).json()

    assert (summary["queue_order"], summary["archived"]) == (["train"], True)


def test_archive_hides_the_project_from_the_expert(admin, expert):
    make(admin, TINY)
    make(admin, PLAIN)

    archived = write(admin, "PATCH", "/projects/tiny", {"archived": True})

    assert archived.status_code == 200 and archived.json()["archived"] is True
    # The admin still lists it (with the flag); the expert's list has only the other, and its routes say "no such
    # project".
    assert {project["name"]: project["archived"] for project in admin.get(PROJECTS).json()} \
        == {"plain": False, "tiny": True}
    assert [project["name"] for project in expert.get("/api/projects").json()] == ["plain"]
    hidden = expert.get("/api/projects/tiny/queue")
    assert hidden.status_code == 404 and hidden.json()["error"] == "unknown_project"

    shown = write(admin, "PATCH", "/projects/tiny", {"archived": False})

    assert shown.json()["archived"] is False
    assert [project["name"] for project in expert.get("/api/projects").json()] == ["plain", "tiny"]
    assert expert.get("/api/projects/tiny/queue").status_code == 200


def test_archiving_an_archived_project_changes_nothing(admin):
    make(admin, PLAIN)
    first = write(admin, "PATCH", "/projects/plain", {"archived": True}).json()

    again = write(admin, "PATCH", "/projects/plain", {"archived": True})

    assert again.status_code == 200 and again.json() == first


# --------------------------------------------------------------------------- refresh


def test_refresh_reports_added_missing_and_requeued(admin, data_root):
    make(admin, PLAIN)
    path = "/projects/plain/refresh"

    # Nothing changed on the disk: every count is 0, and "problems" is there all the same (ruling R11), so the
    # page never has to ask whether it exists.
    quiet = write(admin, "POST", path)
    assert quiet.status_code == 200
    assert quiet.json() == {"added": 0, "missing": 0, "requeued": 0, "problems": []}

    # A picture comes (it sorts before the others, so they all move down one place in the queue), one goes,
    # and a file that is no picture is skipped and told.
    images = data_root / "plain" / "images"
    Image.new("L", (30, 20)).save(images / "img_0.png")
    (images / "img_a.png").unlink()
    (images / "notes.png").write_text("not a picture", encoding="utf-8")

    changed = write(admin, "POST", path)

    assert changed.status_code == 200
    answer = changed.json()
    assert (answer["added"], answer["missing"], answer["requeued"]) == (1, 1, 3)
    assert len(answer["problems"]) == 1 and answer["problems"][0].startswith("plain/images/notes.png")
    summary = admin.get(PROJECTS).json()[0]
    assert (summary["images_total"], summary["images_missing"]) == (4, 1)        # a missing image stays registered


def test_refresh_reads_the_queue_file_again(admin, data_root):
    make(admin, TINY)
    (data_root / "tiny" / "splits.json").write_text('{"test_expert_priority": ["img_b"], "test": ["img_a"]}',
                                                    encoding="utf-8")

    answer = write(admin, "POST", "/projects/tiny/refresh").json()

    assert answer["added"] == 0 and answer["missing"] == 0 and answer["requeued"] >= 1
    assert answer["problems"] == []


def test_refresh_of_a_damaged_queue_file_is_409_project_problems_and_changes_nothing(admin, expert, data_root):
    make(admin, TINY)
    (data_root / "tiny" / "splits.json").write_text("[1, 2]", encoding="utf-8")

    response = write(admin, "POST", "/projects/tiny/refresh")

    assert response.status_code == 409
    answer = response.json()
    assert answer["error"] == "project_problems"
    assert answer["report"]["problems"] and "tiny/splits.json" in answer["report"]["problems"][0]
    assert expert.get("/api/projects/tiny/queue").json()["next"] == ["img_c", "img_a", "img_b"]


def test_refresh_of_a_folder_that_is_gone_is_422_invalid_path_and_changes_nothing(admin, data_root):
    before = make(admin, PLAIN)
    shutil.rmtree(data_root / "plain" / "images")

    response = write(admin, "POST", "/projects/plain/refresh")

    assert response.status_code == 422
    assert response.json()["error"] == "invalid_path" and "plain/images" in response.json()["message"]
    # The project is not told that every picture has gone: nothing is changed.
    assert admin.get(PROJECTS).json() == [before]


def test_a_path_outside_the_data_root_is_422_invalid_path(admin, data_root, tmp_path):
    # A project made from a folder inside the data root. Later the folder is replaced by a link to a place outside
    # it. The path is still a plain relative path, as text; only the disk knows where it leads (the data folder
    # adapter follows it and refuses). The refresh cannot be carried out: 422 invalid_path, not "every picture has
    # gone", and nothing is changed.
    before = make(admin, PLAIN)
    elsewhere = tmp_path / "elsewhere"
    shutil.move(data_root / "plain" / "images", elsewhere)
    os.symlink(elsewhere, data_root / "plain" / "images")

    response = write(admin, "POST", "/projects/plain/refresh")

    assert response.status_code == 422
    answer = response.json()
    assert answer["error"] == "invalid_path"
    assert "plain/images" in answer["message"] and "outside" in answer["message"]
    assert str(tmp_path) not in answer["message"]                    # the absolute path of this computer stays out
    assert admin.get(PROJECTS).json() == [before]


# --------------------------------------------------------------------------- delete


def test_delete_is_409_in_use_while_the_project_has_work_and_works_without(admin, expert):
    make(admin, TINY)
    make(admin, PLAIN)
    # The expert flags a box as wrong: a verdict is work, and so is an annotation.
    flagged = expert.post("/api/projects/tiny/boxes/img_a_b00/decision",
                          json={"decision": "wrong_box", "reason": "restoration"})
    assert flagged.status_code == 200, flagged.text

    refused = write(admin, "DELETE", "/projects/tiny")

    assert refused.status_code == 409
    assert refused.json()["error"] == "in_use" and "cannot be deleted" in refused.json()["message"]
    assert names(admin) == ["plain", "tiny"]

    deleted = write(admin, "DELETE", "/projects/plain")

    assert deleted.status_code == 200
    assert deleted.json()["name"] == "plain" and set(deleted.json()) == SUMMARY_KEYS      # the project as it was
    assert names(admin) == ["tiny"]
    assert expert.get("/api/projects/plain/queue").status_code == 404
    # A name that is free again can be used again.
    assert make(admin, PLAIN)["name"] == "plain"


def test_summaries_say_when_a_project_can_be_deleted(admin, expert):
    make(admin, TINY)
    make(admin, PLAIN)
    assert {project["name"]: project["can_delete"] for project in admin.get(PROJECTS).json()} \
        == {"plain": True, "tiny": True}

    expert.post("/api/projects/tiny/boxes/img_a_b00/decision", json={"decision": "wrong_box", "reason": "other"})

    summaries = {project["name"]: project for project in admin.get(PROJECTS).json()}
    assert (summaries["plain"]["can_delete"], summaries["tiny"]["can_delete"]) == (True, False)
    assert summaries["tiny"]["boxes_resolved"] == 1 and summaries["tiny"]["last_activity"] is not None


# --------------------------------------------------------------------------- an unknown project, a wrong shape


@pytest.mark.parametrize("method, path", [
    ("PATCH", "/projects/nope"), ("POST", "/projects/nope/refresh"), ("DELETE", "/projects/nope"),
    # a name no project can have (PostgreSQL keeps no NUL: it is "no such project", not a failure of the server)
    ("PATCH", "/projects/ti%00ny"), ("POST", "/projects/ti%00ny/refresh"), ("DELETE", "/projects/ti%00ny"),
])
def test_an_unknown_project_is_404(admin, method, path):
    make(admin, TINY)

    response = write(admin, method, path)

    assert response.status_code == 404
    assert response.json()["error"] == "unknown_project"


@pytest.mark.parametrize("route, body", [
    ("/projects/check", {}),                                                   # name and images_dir are needed
    ("/projects/check", {"name": "x"}),
    ("/projects/check", {"name": 5, "images_dir": "plain/images"}),            # strict: 5 is not "5"
    ("/projects", {"name": "x", "images_dir": ["plain/images"]}),
    ("/projects", {**PLAIN, "boxes_file": 5}),
    ("/projects", {**PLAIN, "queue_order": "test"}),                            # a text is not a list of groups
    ("/projects", {**PLAIN, "queue_order": [1, 2]}),
    ("/projects/tiny", {"archived": "yes"}),                                    # strict: not a boolean
    ("/projects/tiny", {"archived": 1}),
    ("/projects/tiny", {"queue_order": "test"}),
    ("/projects/tiny", {"queue_order": [1]}),
])
def test_a_request_of_the_wrong_shape_is_422_invalid_request(admin, route, body):
    make(admin, TINY)
    before = admin.get(PROJECTS).json()
    method = "PATCH" if route == "/projects/tiny" else "POST"

    response = write(admin, method, route, body)

    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request" and response.json()["details"]
    assert admin.get(PROJECTS).json() == before


@pytest.mark.parametrize("route, body, field", [
    ("/projects/check", {**PLAIN, "name": "pl\u0000ain"}, "body.name"),
    ("/projects", {**PLAIN, "images_dir": "plain/images\u0000"}, "body.images_dir"),
    ("/projects", {**PLAIN, "boxes_file": "plain/\u0000.json"}, "body.boxes_file"),
    ("/projects", {**PLAIN, "queue_order": ["te\u0000st"]}, "body.queue_order"),
    ("/projects/tiny", {"queue_order": ["te\u0000st"]}, "body.queue_order"),
])
def test_a_nul_in_a_body_is_422_and_nothing_is_kept(admin, route, body, field):
    # PostgreSQL cannot keep the character NUL (see text.py): the request is refused before the database is asked.
    make(admin, TINY)
    before = admin.get(PROJECTS).json()
    method = "PATCH" if route == "/projects/tiny" else "POST"

    response = write(admin, method, route, body)

    assert response.status_code == 422, response.text
    assert response.json()["error"] == "invalid_request"
    assert [detail["field"] for detail in response.json()["details"]] == [field]
    assert admin.get(PROJECTS).json() == before


# --------------------------------------------------------------------------- who may ask, and how


# Every route of the admin API, each as a request that would do something if it were let through.
ALL_ROUTES = [("GET", "/data"), ("GET", "/projects"), ("POST", "/projects/check"), ("POST", "/projects"),
              ("PATCH", "/projects/tiny"), ("POST", "/projects/tiny/refresh"), ("DELETE", "/projects/tiny"),
              ("POST", "/projects/tiny/exports"), ("GET", "/projects/tiny/exports"),
              ("GET", "/projects/tiny/exports/tiny-coco-20261012-153000Z.json"),
              ("POST", "/backups"), ("GET", "/backups")]
WRITES = [(method, path) for method, path in ALL_ROUTES if method != "GET"]


@pytest.mark.parametrize("method, path", ALL_ROUTES)
def test_admin_routes_refuse_the_expert_cookie(expert, method, path):
    response = write(expert, method, path, PLAIN)

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"


@pytest.mark.parametrize("method, path", ALL_ROUTES)
def test_admin_routes_refuse_a_stranger(app, method, path):
    with TestClient(app) as stranger:
        response = write(stranger, method, path, PLAIN)

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"


def test_the_admin_cookie_does_not_open_the_experts_routes(admin, tiny, plain):
    # (the fixtures tiny and plain make the two projects, so that the routes refused here do exist)
    assert admin.get("/api/projects").status_code == 401
    assert admin.get("/api/projects/tiny/queue").status_code == 401
    assert admin.get(PROJECTS).status_code == 200                  # and its own routes still work


@pytest.mark.parametrize("method, path", WRITES)
def test_admin_writes_need_json(admin, method, path):
    # A form on another site cannot send JSON, so an admin request that changes something and does not say that it
    # is JSON is refused, whether or not it has a body (the middleware does it, once, for every route: app.py).
    attempts = [
        {},                                                                                  # no body, no type
        {"data": {"name": "plain", "images_dir": "plain/images"}},                           # a form
        {"content": b'{"name": "plain"}', "headers": {"Content-Type": "text/plain"}},        # JSON, not said
    ]
    for attempt in attempts:
        response = admin.request(method, f"{ADMIN}{path}", **attempt)

        assert response.status_code == 415, (attempt, response.text)
        assert response.json()["error"] == "unsupported_media_type"
    assert names(admin) == []                                       # nothing was made, whatever the route


def test_admin_writes_that_say_they_are_json_go_through(admin):
    # The same requests with the header are looked at by the route: a 422 for the empty body, not a 415.
    answers = [write(admin, "POST", "/projects/check", {}), write(admin, "POST", "/projects", {})]

    assert [answer.status_code for answer in answers] == [422, 422]
    assert admin.request("POST", f"{PROJECTS}/check", json=PLAIN,
                         headers={"Content-Type": "application/json; charset=utf-8"}).status_code == 200

"""Tests for the expert API (annotator.interfaces.web.expert_api): every route of the iPad, over PostgreSQL.

Almost every test talks to the API the way the iPad does, through a ``TestClient`` (a browser stand-in that keeps
cookies), and what answers is the program itself: the routes, the use cases and the adapters, over the test
database and a data folder in ``tmp_path``, wired by the composition root (``annotator.bootstrap``) as the
program wires them. The fixtures are in ``conftest.py``::

    data_root    tmp_path/data, with the tiny dataset in tiny/ (images, boxes.json, splits.json) and in plain/
                 (the images only)
    services     the use cases over the test database (emptied first) and that data folder
    tiny, plain  the two projects, made as the admin makes them (``ProjectSetup.create``)
    app          the whole app, with the session secret of the test database
    client       a browser stand-in for the app, logged in as the expert "pai", with both projects made

The tests are v1's (``test_api.py``): the same requests, and the same checks of the answers, their statuses,
error codes, keys and values. They follow v1's file and its order: the project list, the queue and the review
list, one image, open/skip/done/heartbeat, labels, annotations, masks, links, box decisions, unknown things,
and the connections taken as a whole. Where v1 looked into its SQLite file (who skipped an image, the seconds
spent on it), the test reads PostgreSQL with a query of its own (``image_row``).

Some tests had to change because the program changed under them, and each says how in its docstring:

* **A project is a row that the admin makes.** v1 read its projects from a folder when the app was made, and a
  project whose files were wrong was "broken" from the start. Now the admin's use case refuses to make such a
  project, so a project can only break *afterwards*, when its images folder goes. v1's four tests of broken
  projects are one test here, and the images are registered when the project is made, not when the app is.
* **The size of an image is read once**, when the image is registered, and kept in the database. The screen of
  an image and the saving of a drawing no longer open the picture: only ``display.png`` does. So the tests of
  pictures that are missing or cannot be read look at ``display.png``, and the rest is answered.
* **The boxes are read once**, when the project is made, and kept in the database: v1's tests of a boxes file
  that is edited or damaged while the server runs have no counterpart.
* **The masks are rows** of the database, not files: v1's test of a mask file that has gone has none either.

Other v1 tests were ported earlier, next to what they test: the login, the sessions, the web files and the
shape of errors with the web foundation (``test_web_app.py``, over routes made for the test), and the rules of
opening and finishing an image, and of reviewing a finished one, as tests of the domain
(``test_domain_image_task.py``). A few checks of the web foundation are run again here, on the real routes
(the section "the rules of the app, on the real routes").

A few tests are new, and say so: the routes and the limits of the router, how the app is made from the settings
and the database, archived projects (which v1 did not have), the order of the checks of a drawing, ids that no
row of PostgreSQL can hold, and an image and labels whose names have spaces and accents, carried through every
step.

The pause after a wrong passcode, and the turns of the logins, are taken away by an autouse fixture: some tests
log in a second time (as "filho"), and the pacing is tested where it is written.
"""

import asyncio
import io
import json
import time
import uuid
import warnings
from urllib.parse import quote

import httpx
import numpy as np
import pytest
import sqlalchemy as sa
from PIL import Image
from pydantic import BaseModel

with warnings.catch_warnings():
    # Starlette 1.x would like its TestClient to run on the `httpx2` package and says so when it
    # finds `httpx`, the package that pyproject.toml lists for the tests. The warning is about
    # which package is installed, not about this code. Delete this block when the test
    # dependency is changed to httpx2.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from annotator.application.projects import ProjectRequest
from annotator.bootstrap import build_services
from annotator.infrastructure.database import make_engine
from annotator.infrastructure.secrets import read_secret
from annotator.interfaces.web import expert_api, login
from annotator.interfaces.web.sessions import EXPERT, EXPERT_COOKIE, make_token
from annotator.interfaces.web.text import RequestBody

PASSCODE = "1234"
TINY = "/api/projects/tiny"
PLAIN = "/api/projects/plain"


@pytest.fixture(autouse=True)
def no_pause_after_a_wrong_passcode(monkeypatch):
    """A wrong passcode is answered after a pause (a second), and every login waits for its turn, a second
    after the one before. The tests here are not about that, and some log in twice, so the pause is taken
    away; the tests of the pacing are the web foundation's."""
    monkeypatch.setattr(login, "WRONG_PASSCODE_DELAY", 0)


def log_in(test_client, annotator="pai", passcode=PASSCODE):
    """``POST /api/login``; the client keeps the cookie that comes back."""
    response = test_client.post("/api/login", json={"passcode": passcode, "annotator": annotator})
    assert response.status_code == 200, response.text
    return response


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


def image_row(engine, image="img_a", project="tiny") -> dict:
    """One row of the ``images`` table, read with a connection of the test's own.

    The API does not tell who skipped an image or the seconds spent on it; the row does. ``image`` is the
    image's id in the API (``image_key`` in the table) and ``project`` the project's name.
    """
    with engine.connect() as connection:
        row = connection.execute(sa.text(
            "SELECT images.* FROM images JOIN projects USING (project_id) "
            "WHERE projects.name = :project AND images.image_key = :image"),
            {"project": project, "image": image}).mappings().one()
    return dict(row)


def blank_png(width, height) -> bytes:
    """The PNG of a picture of this size with nothing drawn on it (1 bit a pixel: it is small)."""
    buffer = io.BytesIO()
    Image.new("1", (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


def add_project(services, data_root, name, pictures) -> None:
    """Make the project ``name`` as the admin would, from a folder of pictures written for it.

    ``pictures`` maps file names to grey pixels (an array of ``uint8``, rows first); each is saved as a PNG in
    ``data/<name>/images/``. The project has no boxes and no queue file.
    """
    folder = data_root / name / "images"
    folder.mkdir(parents=True)
    for file_name, pixels in pictures.items():
        Image.fromarray(pixels).save(folder / file_name)
    services.projects.create(ProjectRequest(name, f"{name}/images"))


# --------------------------------------------------------------------------- the router


def test_the_router_has_the_routes_of_v1_and_no_others():
    # The iPad's page was written against these addresses, and it did not change when the server did.
    # (The login is the app's own route, with the admin's login and the health check.)
    routes = {(method, route.path) for route in expert_api.router.routes for method in route.methods}

    assert routes == {
        ("GET", "/projects"),
        ("GET", "/projects/{project}/queue"),
        ("GET", "/projects/{project}/review"),
        ("GET", "/projects/{project}/images/{image}"),
        ("GET", "/projects/{project}/images/{image}/display.png"),
        ("POST", "/projects/{project}/images/{image}/open"),
        ("POST", "/projects/{project}/images/{image}/skip"),
        ("POST", "/projects/{project}/images/{image}/done"),
        ("POST", "/projects/{project}/images/{image}/heartbeat"),
        ("GET", "/projects/{project}/labels"),
        ("POST", "/projects/{project}/labels"),
        ("PATCH", "/projects/{project}/labels/{label}"),
        ("DELETE", "/projects/{project}/labels/{label}"),
        ("POST", "/projects/{project}/images/{image}/annotations"),
        ("PUT", "/projects/{project}/annotations/{annotation}"),
        ("DELETE", "/projects/{project}/annotations/{annotation}"),
        ("PUT", "/projects/{project}/annotations/{annotation}/links"),
        ("GET", "/projects/{project}/annotations/{annotation}/mask.png"),
        ("POST", "/projects/{project}/boxes/{box}/decision"),
    }


def test_the_limits_of_what_a_request_may_say_are_v1s():
    assert expert_api.MAX_MASK_BYTES == 8 * 1024 * 1024
    assert (expert_api.MAX_OFFSET, expert_api.MAX_COUNT, expert_api.MAX_REASON_LENGTH,
            expert_api.MAX_CLIENT_UUID_LENGTH, expert_api.MAX_ANNOTATOR_LENGTH) == (100_000, 1_000_000, 200, 100, 80)


# --------------------------------------------------------------------------- the app, as the program makes it


def test_the_app_takes_its_passcodes_from_the_settings(app, test_settings):
    with TestClient(app) as browser:
        expert = browser.post("/api/login", json={"passcode": test_settings.passcode, "annotator": "pai"})
        admin = browser.post("/api/admin/login", json={"passcode": test_settings.admin_passcode})
        swapped = browser.post("/api/login", json={"passcode": test_settings.admin_passcode, "annotator": "pai"})

    assert (expert.status_code, admin.status_code, swapped.status_code) == (200, 200, 401)


def test_the_health_check_asks_the_database_of_the_services(app, test_settings):
    with TestClient(app) as browser:
        answer = browser.get("/api/health")
    assert (answer.status_code, answer.json()) == (200, {"status": "ok"})

    nowhere = make_engine("postgresql+psycopg://nobody:nothing@127.0.0.1:1/none")     # nothing listens there
    try:
        assert build_services(test_settings, nowhere).is_healthy() is False
    finally:
        nowhere.dispose()


def test_the_pictures_it_makes_go_to_the_cache_folder_and_the_data_is_only_read(client, test_settings, data_root):
    # The data folder is mounted read-only in the container; the display pictures belong in the cache.
    before = sorted(data_root.rglob("*"))

    assert client.get(f"{TINY}/images/img_a/display.png").status_code == 200

    assert sorted(data_root.rglob("*")) == before
    assert len(list(test_settings.cache_dir.rglob("*.png"))) == 1


# --------------------------------------------------------------------------- the project list


def test_projects_lists_every_project_with_its_progress(client):
    response = client.get("/api/projects")

    assert response.status_code == 200
    assert response.json() == [
        {"name": "plain", "images_total": 3, "images_done": 0, "boxes_total": 0,
         "boxes_resolved": 0},
        {"name": "tiny", "images_total": 3, "images_done": 0, "boxes_total": 3,
         "boxes_resolved": 0},
    ]


def test_the_images_are_registered_when_the_project_is_created(client, db):
    """v1: ``test_the_images_are_registered_when_the_app_is_made``. A project is now made by the admin's use case,
    which registers its images there and then; making the app registers nothing. The count is read from the
    ``images`` table of PostgreSQL, where v1 read its SQLite file."""
    with db.connect() as connection:
        registered = connection.execute(sa.text(
            "SELECT COUNT(*) FROM images JOIN projects USING (project_id) WHERE projects.name = 'tiny'")).scalar_one()

    assert registered == 3
    assert client.get(f"{TINY}/queue").json()["next"] == ["img_c", "img_a", "img_b"]


@pytest.mark.parametrize("breakage", ["folder renamed away", "folder unreadable"])
def test_a_project_whose_images_folder_cannot_be_read_is_listed_with_its_error_and_404s(
        client, data_root, unreadable, breakage):
    """v1 had four tests of broken projects: a ``project.yaml`` that named a folder that is not there, a
    ``project.yaml`` that could not be read, images that could not be registered, and a boxes file damaged while
    the server ran. In v2 the admin's use case refuses to make a project whose files are wrong, so the only way
    for a project to break is for its images folder to go after it was made: here it is renamed away, or its
    permissions are taken. The checks are v1's: the project is listed with its error and the others with their
    progress; each of its routes is 404 ``project_broken`` with the reason in the message (now inside the
    sentence "the project 'plain' cannot be used: ..."); the healthy project is untouched. v1 also checked that
    the server's log had one line about it: v2 logs nothing, since the error is part of the answer. New: the
    folder comes back and the project works again, without a restart (v1 read its projects once, when it
    started)."""
    folder = data_root / "plain" / "images"
    elsewhere = data_root / "plain" / "elsewhere"
    if breakage == "folder renamed away":
        folder.rename(elsewhere)
    else:
        unreadable(folder)

    listing = client.get("/api/projects").json()
    client.get("/api/projects")                                     # looking again changes nothing
    broken_routes = {url: client.get(url) for url in (
        f"{PLAIN}/queue", f"{PLAIN}/labels", f"{PLAIN}/images/img_a", f"{PLAIN}/review")}
    healthy = client.get(f"{TINY}/queue")

    assert [entry["name"] for entry in listing] == ["plain", "tiny"]
    assert set(listing[0]) == {"name", "error"}
    assert "plain/images" in listing[0]["error"]
    assert listing[1]["images_total"] == 3                          # the healthy one is untouched
    for url, response in broken_routes.items():                     # the routes say why: not found
        assert response.status_code == 404, url
        assert response.json()["error"] == "project_broken"
        assert listing[0]["error"] in response.json()["message"]
    assert healthy.status_code == 200

    if breakage == "folder renamed away":
        elsewhere.rename(folder)
    else:
        folder.chmod(0o755)
    assert client.get("/api/projects").json()[0] == {
        "name": "plain", "images_total": 3, "images_done": 0, "boxes_total": 0, "boxes_resolved": 0}
    assert client.get(f"{PLAIN}/queue").status_code == 200


def test_things_in_the_projects_folder_that_are_not_projects_are_not_listed(client, data_root):
    """In v2 a project is a row that the admin makes, and the folder that projects are made from is the data
    folder. A folder of pictures that no project was made from, and a file, are put there: they are not listed.
    (The list has ``plain`` beside ``tiny``, because the client of these tests has both projects; v1's had
    ``tiny`` alone.)"""
    (data_root / "not_a_project" / "images").mkdir(parents=True)
    Image.new("L", (30, 20)).save(data_root / "not_a_project" / "images" / "picture.png")
    (data_root / "notes.txt").write_text("hello", encoding="utf-8")

    assert [entry["name"] for entry in client.get("/api/projects").json()] == ["plain", "tiny"]


def test_an_archived_project_is_not_listed_and_its_routes_are_404(client, services):
    # New in v2: the admin can archive a project. The list shows only the active ones, and an archived project
    # is unknown to the expert's routes, as if it did not exist, until the admin brings it back.
    services.projects.update("plain", archived=True)

    assert [entry["name"] for entry in client.get("/api/projects").json()] == ["tiny"]
    for url in (f"{PLAIN}/queue", f"{PLAIN}/review", f"{PLAIN}/labels", f"{PLAIN}/images/img_a"):
        response = client.get(url)
        assert response.status_code == 404, url
        assert response.json()["error"] == "unknown_project"

    services.projects.update("plain", archived=False)
    assert client.get(f"{PLAIN}/queue").status_code == 200


# --------------------------------------------------------------------------- queue and review


def test_queue_lists_the_images_still_to_do_in_order_with_the_progress(client):
    assert client.get(f"{TINY}/queue").json() == {
        "next": ["img_c", "img_a", "img_b"],
        "progress": {"images_total": 3, "images_done": 0, "boxes_total": 3, "boxes_resolved": 0},
    }


def test_skipping_an_image_sends_it_behind_the_others(client):
    client.post(f"{TINY}/images/img_c/skip")

    assert client.get(f"{TINY}/queue").json()["next"] == ["img_a", "img_b", "img_c"]


def test_review_lists_the_finished_images_latest_first(client):
    """v1 replaced the clock with one that moved a second at each reading, so that two images were never done in
    the same millisecond. The times are kept to the microsecond now, and two requests are never that close."""
    assert client.get(f"{TINY}/review").json() == []
    assert client.post(f"{TINY}/images/img_b/done").status_code == 200       # no boxes
    client.post(f"{TINY}/boxes/img_c_b00/decision", json={"decision": "wrong_box"})
    assert client.post(f"{TINY}/images/img_c/done").status_code == 200

    review = client.get(f"{TINY}/review").json()

    assert [entry["image_id"] for entry in review] == ["img_c", "img_b"]
    assert all(set(entry) == {"image_id", "done_at"} and entry["done_at"] for entry in review)


# --------------------------------------------------------------------------- one image


def test_the_image_comes_with_its_size_status_boxes_and_annotations(client):
    response = client.get(f"{TINY}/images/img_a")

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


def test_an_image_of_a_project_without_boxes_has_none(client):
    body = client.get(f"{PLAIN}/images/img_a").json()
    assert body["boxes"] == [] and body["status"] == "todo"


def test_display_png_has_expected_size(client, data_root):
    response = client.get(f"{TINY}/images/img_a/display.png")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    shown = Image.open(io.BytesIO(response.content))
    assert shown.size == (300, 200)
    with Image.open(data_root / "tiny" / "images" / "img_a.png") as original:   # shown as it is
        assert np.array_equal(np.asarray(shown), np.asarray(original))


def test_a_large_image_is_shown_smaller_and_the_json_says_by_how_much(client, services, data_root):
    add_project(services, data_root, "wide", {"wide.png": np.full((100, 5000), 90, dtype=np.uint8)})

    body = client.get("/api/projects/wide/images/wide").json()
    shown = Image.open(io.BytesIO(client.get("/api/projects/wide/images/wide/display.png").content))

    # width and height are the original's (masks and boxes are in its pixels); the picture that
    # is sent is 4096 pixels wide, and display_scale is the factor between the two.
    assert (body["width"], body["height"]) == (5000, 100)
    assert body["display_scale"] == pytest.approx(4096 / 5000)
    assert shown.size == (4096, 81)


def test_a_missing_image_file_is_404_with_a_message(client, data_root):
    """v1 asked for the screen of the image too, and got the same 404. The screen no longer opens the picture
    (the size is kept in the database), so it is answered; the picture itself is what is missing."""
    (data_root / "tiny" / "images" / "img_b.png").unlink()

    response = client.get(f"{TINY}/images/img_b/display.png")

    assert response.status_code == 404
    assert response.json()["error"] == "file_missing"
    assert "img_b.png" in response.json()["message"]
    assert client.get(f"{TINY}/images/img_b").status_code == 200


def test_a_file_that_is_not_a_picture_is_422(client, data_root):
    """The file is replaced after the project was made (a project cannot be made with it). v1 asked for the screen
    of the image too, and got the same 422: the screen no longer opens the picture, so only ``display.png``
    does, and the screen is answered."""
    (data_root / "tiny" / "images" / "img_b.png").write_bytes(b"this is not a picture")

    response = client.get(f"{TINY}/images/img_b/display.png")

    assert response.status_code == 422
    assert response.json()["error"] == "unreadable_image"
    assert client.get(f"{TINY}/images/img_b").status_code == 200


def test_a_picture_cut_short_is_422(client, data_root):
    """The file is cut short after the project was made (a project cannot be made with it)."""
    path = data_root / "tiny" / "images" / "img_b.png"
    path.write_bytes(path.read_bytes()[:200])            # the header is there, the pixels are not

    response = client.get(f"{TINY}/images/img_b/display.png")

    assert response.status_code == 422 and response.json()["error"] == "unreadable_image"


def test_a_16_bit_picture_is_422_with_its_own_code(client, data_root):
    """The file is replaced after the project was made (a project cannot be made with it)."""
    Image.fromarray(np.zeros((20, 30), dtype=np.uint16)).save(data_root / "tiny" / "images" / "img_b.png")

    response = client.get(f"{TINY}/images/img_b/display.png")

    assert response.status_code == 422
    assert response.json()["error"] == "unsupported_image"
    assert "16 bits" in response.json()["message"]
    assert client.get(f"{TINY}/images/img_b").status_code == 200       # its size can still be told


def test_a_picture_that_cannot_be_opened_is_422_wherever_it_is_read(
        client, data_root, new_annotation, png_rect, unreadable):
    """v1 made the reading of the picture fail ("Permission denied") and asked for the screen of the image, a new
    drawing and a new version of one: all three read the picture then, and all three were 422. Now the size of
    the picture is kept in the database and only ``display.png`` reads the file, so it is the one place where the
    picture is read. Here the file is really made unreadable, after the project was made and a drawing saved: the
    picture is 422 with the system's reason, and the three others are answered."""
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()      # while the picture is fine
    unreadable(data_root / "tiny" / "images" / "img_a.png")

    picture = client.get(f"{TINY}/images/img_a/display.png")
    answers = {
        "image": client.get(f"{TINY}/images/img_a"),
        "new drawing": new_annotation(client, label["label_id"]),
        "new version": client.put(
            f"{TINY}/annotations/{created['annotation_id']}",
            files=multipart({"base_version": 1, "offset_x": 0, "offset_y": 0}, png_rect(10, 10))),
    }

    assert picture.status_code == 422
    assert picture.json()["error"] == "unreadable_image"
    assert "Permission denied" in picture.json()["message"]
    for route, response in answers.items():
        assert response.status_code == 200, route


# --------------------------------------------------------------------------- open, skip, done


def test_skip_puts_the_image_aside(client, db):
    response = client.post(f"{TINY}/images/img_a/skip")

    assert response.json() == {"image_id": "img_a", "status": "skipped"}
    row = image_row(db)
    assert (row["status"], row["annotator"]) == ("skipped", "pai") and row["skipped_at"]


def test_done_in_a_project_without_boxes_is_always_allowed(client):
    assert client.post(f"{PLAIN}/images/img_a/done").status_code == 200


@pytest.mark.parametrize("action", ["open", "skip", "done", "heartbeat"])
def test_actions_on_an_unknown_image_are_404(client, action):
    response = client.post(f"{TINY}/images/img_zz/{action}",
                           json={"seconds": 5} if action == "heartbeat" else None)

    assert response.status_code == 404 and response.json()["error"] == "unknown_image"


def test_heartbeat_adds_the_time_spent(client, db):
    first = client.post(f"{TINY}/images/img_a/heartbeat", json={"seconds": 30})
    client.post(f"{TINY}/images/img_a/heartbeat", json={"seconds": 12.5})

    assert first.status_code == 200 and first.json() == {"image_id": "img_a"}
    assert image_row(db)["active_seconds"] == 42.5


@pytest.mark.parametrize("body", [
    {}, {"seconds": "30"}, {"seconds": None}, {"seconds": -1}, {"seconds": True},
    {"seconds": [5]}, {"secs": 5},
])
def test_heartbeat_needs_a_non_negative_number_of_seconds(client, db, body):
    response = client.post(f"{TINY}/images/img_a/heartbeat", json=body)

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"
    assert image_row(db)["active_seconds"] == 0


@pytest.mark.parametrize("text", ['{"seconds": NaN}', '{"seconds": Infinity}'])
def test_heartbeat_refuses_numbers_that_are_not_finite(client, text):
    response = client.post(f"{TINY}/images/img_a/heartbeat", content=text,
                           headers={"content-type": "application/json"})
    assert response.status_code == 422


# --------------------------------------------------------------------------- labels


def test_labels_start_empty(client):
    assert client.get(f"{TINY}/labels").json() == []


def test_a_created_label_is_returned_and_listed(client):
    response = client.post(f"{TINY}/labels", json={"name": "  Cárie   oclusal "})

    assert response.status_code == 200
    label = response.json()
    assert (label["label_id"], label["name"], label["n_uses"]) == (1, "Cárie oclusal", 0)
    assert label["color"].startswith("#") and len(label["color"]) == 7
    assert client.get(f"{TINY}/labels").json() == [label]


def test_the_same_name_again_is_409_and_returns_the_label_that_exists(client):
    existing = make_label(client, "Cárie")

    for spelling in ("Cárie", "carie", "  CÁRIE "):                  # accents, case and spaces
        response = client.post(f"{TINY}/labels", json={"name": spelling, "force": True})
        assert response.status_code == 409
        assert response.json()["error"] == "exists"
        assert response.json()["label"] == existing
    assert len(client.get(f"{TINY}/labels").json()) == 1


def test_a_name_close_to_another_is_409_with_the_candidates_unless_forced(client):
    caries = make_label(client, "caries")

    response = client.post(f"{TINY}/labels", json={"name": "cariess"})
    assert response.status_code == 409
    assert response.json()["error"] == "near_match"
    assert response.json()["candidates"] == [caries]

    forced = client.post(f"{TINY}/labels", json={"name": "cariess", "force": True})
    assert forced.status_code == 200 and forced.json()["name"] == "cariess"


@pytest.mark.parametrize("name", ["", "   ", "x" * 41, "́"])    # the last: only an accent mark
def test_a_name_that_is_not_a_name_is_422(client, name):
    response = client.post(f"{TINY}/labels", json={"name": name})

    assert response.status_code == 422 and response.json()["error"] == "invalid_label"
    assert client.get(f"{TINY}/labels").json() == []


@pytest.mark.parametrize("body", [{}, {"name": 5}, {"name": None}, {"name": "x", "force": "yes"},
                                  {"name": "x", "force": 1}])
def test_a_label_request_of_the_wrong_shape_is_422(client, body):
    response = client.post(f"{TINY}/labels", json=body)
    assert response.status_code == 422 and response.json()["error"] == "invalid_request"


def test_a_project_that_used_all_its_label_numbers_is_409(client, services):
    """The 254 labels are made through the use case, as the API makes them; v1 wrote them into its SQLite file."""
    for number in range(254):
        services.labels.create("tiny", f"label {number}", "pai", force=True)

    response = client.post(f"{TINY}/labels", json={"name": "one too many"})

    assert response.status_code == 409 and response.json()["error"] == "limit"


def test_renaming_a_label_keeps_it_and_shows_in_the_annotations(client, new_annotation):
    label = make_label(client, "Carie")
    new_annotation(client, label["label_id"])

    response = client.patch(f"{TINY}/labels/{label['label_id']}", json={"name": "Cárie"})

    assert response.status_code == 200
    renamed = response.json()
    assert (renamed["label_id"], renamed["name"], renamed["color"], renamed["n_uses"]) == (
        label["label_id"], "Cárie", label["color"], 1)
    [annotation] = client.get(f"{TINY}/images/img_a").json()["annotations"]
    assert annotation["label_name"] == "Cárie"           # every annotation shows the new name


def test_renaming_to_the_name_of_another_label_is_409(client):
    make_label(client, "Cárie")
    restoration = make_label(client, "Restauração")

    response = client.patch(f"{TINY}/labels/{restoration['label_id']}", json={"name": "carie"})

    assert response.status_code == 409 and response.json()["error"] == "exists"
    assert response.json()["label"]["name"] == "Cárie"


def test_renaming_to_an_invalid_name_is_422(client):
    label = make_label(client)

    response = client.patch(f"{TINY}/labels/{label['label_id']}", json={"name": "  "})

    assert response.status_code == 422 and response.json()["error"] == "invalid_label"
    assert client.patch(f"{TINY}/labels/{label['label_id']}", json={}).status_code == 422


def test_a_label_in_use_cannot_be_deleted_but_an_unused_one_can(client, new_annotation):
    used = make_label(client, "Cárie")
    unused = make_label(client, "Restauração")
    annotation = new_annotation(client, used["label_id"]).json()

    refused = client.delete(f"{TINY}/labels/{used['label_id']}")
    assert refused.status_code == 409 and refused.json()["error"] == "in_use"

    # (deleting the annotation is only a soft delete: the label stays in use, as documented)
    client.delete(f"{TINY}/annotations/{annotation['annotation_id']}",
                  params={"base_version": annotation["version"]})
    assert client.delete(f"{TINY}/labels/{used['label_id']}").status_code == 409

    deleted = client.delete(f"{TINY}/labels/{unused['label_id']}")
    assert deleted.status_code == 200 and deleted.json()["name"] == "Restauração"   # as it was
    assert [label["name"] for label in client.get(f"{TINY}/labels").json()] == ["Cárie"]


@pytest.mark.parametrize("label_id", ["99", "0", "abc", "1.5", "-1", "+1", "١", "9" * 30,
                                      # numbers at and past 254, past what a column holds, and longer
                                      # than Python's int() will read (4300 digits)
                                      "254", "255", "2147483647", "2147483648", "9" * 10, "9" * 18,
                                      pytest.param("9" * 5000, id="5000 digits")])
def test_a_label_that_does_not_exist_is_404_in_the_path(client, label_id):
    make_label(client)

    for response in (client.patch(f"{TINY}/labels/{label_id}", json={"name": "x"}),
                     client.delete(f"{TINY}/labels/{label_id}")):
        assert response.status_code == 404
        assert response.json()["error"] == "unknown_label"


def test_labels_are_listed_with_the_most_recently_used_first(client, new_annotation):
    first = make_label(client, "Primeira")
    second = make_label(client, "Segunda")
    new_annotation(client, first["label_id"])                 # the first one is used

    assert [label["name"] for label in client.get(f"{TINY}/labels").json()] == [
        "Primeira", "Segunda"]
    new_annotation(client, second["label_id"])                # now the second one is
    assert [label["name"] for label in client.get(f"{TINY}/labels").json()] == [
        "Segunda", "Primeira"]


# --------------------------------------------------------------------------- annotations


def test_full_flow(client, new_annotation):
    """The client has the project ``plain`` beside ``tiny``, so tiny's entry is picked out of the project list by
    its name (v1's list had tiny alone, and the test took its only entry)."""
    label = make_label(client, "Cárie")
    assert (label["label_id"], label["name"]) == (1, "Cárie")

    # a drawing inside the box img_a_b00 ...
    created = new_annotation(client, label["label_id"], box=(60, 60, 90, 90))
    assert created.status_code == 200
    annotation = created.json()
    assert annotation["version"] == 1 and annotation["bbox"] == [60, 60, 90, 90]
    assert annotation["label_name"] == "Cárie" and annotation["unsure"] is False
    assert annotation["linked_boxes"] == ["img_a_b00"] and annotation["source"] == "box"

    # ... is listed with its image, and resolves the box
    image = client.get(f"{TINY}/images/img_a").json()
    assert [a["annotation_id"] for a in image["annotations"]] == [annotation["annotation_id"]]
    b00, b01 = image["boxes"]
    assert b00["resolved"] and b00["linked_annotations"] == [annotation["annotation_id"]]
    assert not b01["resolved"]

    # the other box is a wrong box, and then the image can be finished
    decided = client.post(f"{TINY}/boxes/img_a_b01/decision",
                          json={"decision": "wrong_box", "reason": "artefact"})
    assert decided.status_code == 200
    assert all(box["resolved"] for box in decided.json())
    done = client.post(f"{TINY}/images/img_a/done")
    assert done.status_code == 200
    assert done.json() == {"image_id": "img_a", "status": "done"}

    # the queue, the review list, the progress and the label counts all moved
    assert client.get(f"{TINY}/queue").json()["next"] == ["img_c", "img_b"]
    assert [entry["image_id"] for entry in client.get(f"{TINY}/review").json()] == ["img_a"]
    project = {entry["name"]: entry for entry in client.get("/api/projects").json()}["tiny"]
    assert (project["images_done"], project["boxes_resolved"]) == (1, 2)
    assert client.get(f"{TINY}/labels").json()[0]["n_uses"] == 1


def test_posting_the_same_client_uuid_twice_saves_one_annotation(client, new_annotation):
    label = make_label(client)

    first = new_annotation(client, label["label_id"], client_uuid="draft-1").json()
    again = new_annotation(client, label["label_id"], client_uuid="draft-1",
                           box=(10, 10, 20, 20))                 # a Save tapped twice, or retried
    assert again.status_code == 200
    assert again.json() == first
    annotations = client.get(f"{TINY}/images/img_a").json()["annotations"]
    assert len(annotations) == 1


def test_an_annotation_is_attributed_to_the_annotator_of_the_session(client, db, new_annotation):
    """The annotation's row and the label's are read from PostgreSQL, where v1 read its SQLite file."""
    log_in(client, "filho")
    label = make_label(client)
    annotation = new_annotation(client, label["label_id"]).json()

    with db.connect() as connection:
        row = connection.execute(sa.text(
            "SELECT annotator, active_seconds, stroke_count FROM annotations WHERE annotation_id = :number"),
            {"number": annotation["annotation_id"]}).one()
        created_by = connection.execute(sa.text(
            "SELECT created_by FROM labels JOIN projects USING (project_id) "
            "WHERE projects.name = 'tiny' AND label_id = :number"), {"number": label["label_id"]}).scalar_one()
    assert tuple(row) == ("filho", 12.0, 3) and created_by == "filho"


def test_the_unsure_flag_and_a_drawing_outside_every_box_are_kept(client, new_annotation):
    label = make_label(client)

    annotation = new_annotation(client, label["label_id"], box=(110, 110, 130, 130),
                                unsure=True).json()

    assert annotation["unsure"] is True
    assert annotation["linked_boxes"] == [] and annotation["source"] == "expert_added"


def test_in_a_project_without_boxes_the_source_is_null(client, new_annotation):
    label = make_label(client, project="plain")

    annotation = new_annotation(client, label["label_id"], project="plain").json()

    assert annotation["source"] is None and annotation["linked_boxes"] == []


def test_optional_fields_of_the_meta_have_defaults(client, png_rect):
    label = make_label(client)
    meta = {"client_uuid": "minimal", "offset_x": 60, "offset_y": 60, "label_id": label["label_id"]}

    response = client.post(f"{TINY}/images/img_a/annotations",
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
def test_the_meta_of_a_new_annotation_is_checked_strictly(client, png_rect, meta):
    make_label(client)                                          # label 1 exists

    response = client.post(f"{TINY}/images/img_a/annotations",
                           files=multipart(meta, png_rect(10, 10)))

    assert response.status_code == 422, response.text
    assert response.json()["error"] == "invalid_meta"
    assert client.get(f"{TINY}/images/img_a").json()["annotations"] == []


@pytest.mark.parametrize("text", ['{"active_seconds": NaN}', '{"active_seconds": Infinity}'])
def test_meta_numbers_must_be_finite(client, png_rect, text):
    make_label(client)
    meta = json.dumps(GOOD_META).replace('"active_seconds": 12.0', text[1:-1])

    response = client.post(f"{TINY}/images/img_a/annotations",
                           files=multipart(meta, png_rect(10, 10)))

    assert response.status_code == 422 and response.json()["error"] == "invalid_meta"


def test_the_mask_and_the_meta_must_both_be_sent(client, png_rect):
    make_label(client)
    url = f"{TINY}/images/img_a/annotations"

    only_mask = client.post(url, files={"mask": ("mask.png", png_rect(10, 10), "image/png")})
    only_meta = client.post(url, files=multipart(GOOD_META))
    empty_meta = client.post(url, files=multipart("", png_rect(10, 10)))
    nothing = client.post(url)

    for response in (only_mask, only_meta, empty_meta, nothing):
        assert response.status_code == 422 and response.json()["error"] == "invalid_request"


def test_a_label_number_that_does_not_exist_in_the_body_is_422_not_404(client, new_annotation):
    make_label(client)

    response = new_annotation(client, 99)

    assert response.status_code == 422
    assert response.json()["error"] == "unknown_label"
    assert client.get(f"{TINY}/images/img_a").json()["annotations"] == []


def test_a_drawing_with_nothing_inside_the_image_is_422(client, new_annotation, png_of):
    label = make_label(client)

    outside = new_annotation(client, label["label_id"], box=(1000, 1000, 1020, 1020))
    assert outside.status_code == 422 and outside.json()["error"] == "empty_mask"

    blank = png_of(np.zeros((20, 20), dtype=bool))
    meta = {**GOOD_META, "label_id": label["label_id"], "client_uuid": "blank"}
    response = client.post(f"{TINY}/images/img_a/annotations", files=multipart(meta, blank))
    assert response.status_code == 422 and response.json()["error"] == "empty_mask"


@pytest.mark.parametrize("data", [b"", b"not a png at all", b"GIF89a" + bytes(100),
                                  b"\x89PNG\r\n\x1a\n" + bytes(30)])
def test_a_mask_that_is_not_a_png_is_422(client, data):
    label = make_label(client)
    meta = {**GOOD_META, "label_id": label["label_id"]}

    response = client.post(f"{TINY}/images/img_a/annotations", files=multipart(meta, data))

    assert response.status_code == 422 and response.json()["error"] == "invalid_mask"


def test_a_mask_over_8_mb_is_413_without_being_decoded(client):
    label = make_label(client)
    meta = {**GOOD_META, "label_id": label["label_id"]}
    url = f"{TINY}/images/img_a/annotations"

    too_big = client.post(url, files=multipart(meta, bytes(8 * 1024 * 1024 + 1)))
    # (if it had been decoded the answer would be 422 "invalid_mask", as for any non-PNG bytes)
    assert too_big.status_code == 413
    assert too_big.json()["error"] == "mask_too_large"

    exactly_8_mb = client.post(url, files=multipart(meta, bytes(8 * 1024 * 1024)))
    assert exactly_8_mb.status_code == 422 and exactly_8_mb.json()["error"] == "invalid_mask"


def test_a_big_mask_is_refused_when_a_drawing_is_replaced_too(client, new_annotation):
    label = make_label(client)
    annotation = new_annotation(client, label["label_id"]).json()

    response = client.put(f"{TINY}/annotations/{annotation['annotation_id']}",
                          files=multipart({"base_version": 1, "offset_x": 0, "offset_y": 0},
                                          bytes(8 * 1024 * 1024 + 1)))

    assert response.status_code == 413


def test_a_drawing_bigger_than_the_display_image_is_422(client, png_rect):
    label = make_label(client)
    url = f"{TINY}/images/img_a/annotations"
    meta = {**GOOD_META, "label_id": label["label_id"], "offset_x": 0, "offset_y": 0}

    wider = client.post(url, files=multipart({**meta, "client_uuid": "a"}, png_rect(301, 10)))
    taller = client.post(url, files=multipart({**meta, "client_uuid": "b"}, png_rect(10, 201)))
    whole = client.post(url, files=multipart({**meta, "client_uuid": "c"}, png_rect(300, 200)))

    for refused in (wider, taller):
        assert refused.status_code == 422 and refused.json()["error"] == "crop_too_large"
    assert whole.status_code == 200                              # the whole image is not too big
    assert len(client.get(f"{TINY}/images/img_a").json()["annotations"]) == 1


def test_the_size_limit_of_a_drawing_follows_the_display_image_of_a_shrunk_picture(
        client, services, data_root, png_rect):
    add_project(services, data_root, "wide", {"wide.png": np.full((100, 5000), 90, dtype=np.uint8)})
    label = make_label(client, project="wide")
    meta = {"offset_x": 0, "offset_y": 0, "label_id": label["label_id"]}
    url = "/api/projects/wide/images/wide/annotations"

    fits = client.post(url, files=multipart({**meta, "client_uuid": "a"}, png_rect(4096, 81)))
    too_wide = client.post(url, files=multipart({**meta, "client_uuid": "b"}, png_rect(4100, 10)))
    one_wider = client.post(url, files=multipart({**meta, "client_uuid": "c"}, png_rect(4097, 10)))
    one_taller = client.post(url, files=multipart({**meta, "client_uuid": "d"}, png_rect(4096, 82)))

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
        client, services, data_root, original, display):
    width, height = original
    add_project(services, data_root, "sized", {"sized.png": np.full((height, width), 90, dtype=np.uint8)})
    url = "/api/projects/sized/images/sized/annotations"

    def draw(drawing_width, drawing_height, client_uuid):
        # (nothing is drawn on the picture: an acceptable size then gets as far as "empty")
        meta = {"client_uuid": client_uuid, "offset_x": 0, "offset_y": 0, "label_id": 1}
        response = client.post(url, files=multipart(
            meta, blank_png(drawing_width, drawing_height)))
        return response.json()["error"]

    make_label(client, project="sized")
    exactly = draw(*display, "exactly")
    one_wider = draw(display[0] + 1, display[1], "wider")
    one_taller = draw(display[0], display[1] + 1, "taller")

    assert exactly == "empty_mask"        # the size was accepted: the mask is what is wrong
    assert one_wider == "crop_too_large"
    assert one_taller == "crop_too_large"


def test_a_drawing_on_an_image_that_does_not_exist_is_404(client, new_annotation):
    label = make_label(client)

    response = new_annotation(client, label["label_id"], image="img_zz")

    assert response.status_code == 404 and response.json()["error"] == "unknown_image"


def test_the_checks_of_a_new_drawing_come_in_their_order(client, png_rect):
    # A request that is wrong in several ways is told the first thing, in this order: no such image
    # (before the upload is even looked at), an upload that is too large (before anything is
    # decoded), a meta that does not fit, and only then what the use case finds (no such label).
    make_label(client)
    too_big, bad_meta = bytes(8 * 1024 * 1024 + 1), {**GOOD_META, "offset_x": "60"}

    def post(image, meta, mask):
        response = client.post(f"{TINY}/images/{image}/annotations", files=multipart(meta, mask))
        return response.status_code, response.json()["error"]

    assert post("img_zz", bad_meta, too_big) == (404, "unknown_image")
    assert post("img_a", bad_meta, too_big) == (413, "mask_too_large")
    assert post("img_a", bad_meta, png_rect(10, 10)) == (422, "invalid_meta")
    assert post("img_a", {**GOOD_META, "label_id": 99}, png_rect(10, 10)) == (422, "unknown_label")


def test_the_checks_of_a_new_version_come_in_their_order(client, new_annotation):
    # An update reads its meta first, then the size of a new mask, then whether the mask comes with
    # its offsets; only then is the annotation looked for. A new mask without its offsets must be
    # refused here: the use case cannot place it.
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()
    too_big, small = bytes(8 * 1024 * 1024 + 1), blank_png(10, 10)

    def put(annotation, meta, mask):
        response = client.put(f"{TINY}/annotations/{annotation}", files=multipart(meta, mask))
        return response.status_code, response.json()["error"]

    assert put(999, {"base_version": "1"}, too_big) == (422, "invalid_meta")
    assert put(999, {"base_version": 1}, too_big) == (413, "mask_too_large")
    assert put(999, {"base_version": 1}, small) == (422, "invalid_meta")
    assert put(999, {"base_version": 1, "offset_x": 0, "offset_y": 0}, small) == (404, "unknown_annotation")
    assert put(created["annotation_id"], {"base_version": 1, "offset_x": 0, "offset_y": 0},
               small) == (422, "empty_mask")


def test_updating_with_a_new_drawing_makes_a_new_version(client, new_annotation, png_rect):
    label = make_label(client)
    created = new_annotation(client, label["label_id"], box=(60, 60, 80, 80)).json()
    meta = {"base_version": 1, "offset_x": 55, "offset_y": 65, "active_seconds": 8.5,
            "stroke_count": 2}

    response = client.put(f"{TINY}/annotations/{created['annotation_id']}",
                          files=multipart(meta, png_rect(40, 20)))

    assert response.status_code == 200
    updated = response.json()
    assert updated["version"] == 2 and updated["bbox"] == [55, 65, 95, 85]
    assert updated["annotation_id"] == created["annotation_id"]
    assert updated["label_id"] == created["label_id"]                # what was not sent is kept


def test_changing_only_the_label_or_the_flag_needs_no_drawing(client, new_annotation):
    first = make_label(client, "Cárie")
    second = make_label(client, "Restauração")
    created = new_annotation(client, first["label_id"]).json()
    url = f"{TINY}/annotations/{created['annotation_id']}"

    relabelled = client.put(url, files=multipart({"base_version": 1,
                                                  "label_id": second["label_id"]})).json()
    unsure = client.put(url, files=multipart({"base_version": 2, "unsure": True})).json()

    assert (relabelled["version"], relabelled["label_name"]) == (2, "Restauração")
    assert relabelled["bbox"] == created["bbox"]                     # the drawing did not change
    assert (unsure["version"], unsure["unsure"], unsure["label_name"]) == (3, True, "Restauração")


def test_a_new_drawing_needs_its_offsets(client, new_annotation, png_rect):
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()

    response = client.put(f"{TINY}/annotations/{created['annotation_id']}",
                          files=multipart({"base_version": 1}, png_rect(10, 10)))

    assert response.status_code == 422 and response.json()["error"] == "invalid_meta"
    assert response.json()["message"] == "meta needs offset_x and offset_y to go with a new mask"
    assert client.get(f"{TINY}/images/img_a").json()["annotations"][0]["version"] == 1


@pytest.mark.parametrize("offset", ["offset_x", "offset_y"])
def test_a_new_drawing_needs_both_of_its_offsets(client, new_annotation, png_rect, offset):
    # One offset without the other places the drawing no better than none: the same 422, and not a
    # failure of the use case that would be given half a corner.
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()

    response = client.put(f"{TINY}/annotations/{created['annotation_id']}",
                          files=multipart({"base_version": 1, offset: 5}, png_rect(10, 10)))

    assert response.status_code == 422 and response.json()["error"] == "invalid_meta"
    assert response.json()["message"] == "meta needs offset_x and offset_y to go with a new mask"
    assert client.get(f"{TINY}/images/img_a").json()["annotations"][0]["version"] == 1


@pytest.mark.parametrize("meta", [
    "{not json", "[]", {},
    {"base_version": "1"}, {"base_version": 1.0}, {"base_version": True}, {"base_version": None},
    {"base_version": 1, "label_id": "1"}, {"base_version": 1, "label_id": 99999},
    {"base_version": 1, "unsure": "yes"}, {"base_version": 1, "unsure": 0},
    {"base_version": 1, "active_seconds": -5}, {"base_version": 1, "stroke_count": 1.5},
    {"base_version": 1, "offset_x": 1.5, "offset_y": 0},
], ids=lambda meta: (meta if isinstance(meta, str) else json.dumps(meta))[:60])
def test_the_meta_of_an_update_is_checked_strictly(client, new_annotation, png_rect, meta):
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()

    response = client.put(f"{TINY}/annotations/{created['annotation_id']}",
                          files=multipart(meta, png_rect(10, 10)))

    assert response.status_code == 422, response.text
    assert response.json()["error"] == "invalid_meta"


def test_an_update_with_a_label_that_does_not_exist_is_422(client, new_annotation):
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()

    response = client.put(f"{TINY}/annotations/{created['annotation_id']}",
                          files=multipart({"base_version": 1, "label_id": 99}))

    assert response.status_code == 422 and response.json()["error"] == "unknown_label"


def test_version_conflict_is_409(client, new_annotation):
    label = make_label(client)
    other = make_label(client, "Restauração")
    created = new_annotation(client, label["label_id"]).json()
    url = f"{TINY}/annotations/{created['annotation_id']}"
    assert client.put(url, files=multipart({"base_version": 1,
                                            "label_id": other["label_id"]})).status_code == 200

    # another tab still believes that the annotation is at version 1
    stale_update = client.put(url, files=multipart({"base_version": 1, "unsure": True}))
    stale_delete = client.delete(url, params={"base_version": 1})
    stale_links = client.put(f"{url}/links", json={"base_version": 1, "box_ids": []})

    for response in (stale_update, stale_delete, stale_links):
        assert response.status_code == 409
        assert response.json()["error"] == "version_conflict"
        assert response.json()["current_version"] == 2
    [annotation] = client.get(f"{TINY}/images/img_a").json()["annotations"]
    assert (annotation["version"], annotation["unsure"], annotation["deleted"]) == (2, False, False)


def test_updating_an_unknown_annotation_is_404(client, png_rect):
    plain_update = client.put(f"{TINY}/annotations/999",
                              files=multipart({"base_version": 1, "unsure": True}))
    with_drawing = client.put(f"{TINY}/annotations/999", files=multipart(
        {"base_version": 1, "offset_x": 0, "offset_y": 0}, png_rect(10, 10)))

    for response in (plain_update, with_drawing):
        assert response.status_code == 404 and response.json()["error"] == "unknown_annotation"


def test_deleting_an_annotation_hides_it_and_frees_its_box(client, new_annotation):
    label = make_label(client)
    created = new_annotation(client, label["label_id"], box=(60, 60, 90, 90)).json()
    assert client.get(f"{TINY}/images/img_a").json()["boxes"][0]["resolved"]

    response = client.delete(f"{TINY}/annotations/{created['annotation_id']}",
                             params={"base_version": 1})

    assert response.status_code == 200
    assert (response.json()["deleted"], response.json()["version"]) == (True, 2)
    image = client.get(f"{TINY}/images/img_a").json()
    assert image["annotations"] == [] and not image["boxes"][0]["resolved"]


@pytest.mark.parametrize("params", [{}, {"base_version": "abc"}, {"base_version": "1.5"}])
def test_deleting_needs_the_base_version_as_a_whole_number(client, new_annotation, params):
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()

    response = client.delete(f"{TINY}/annotations/{created['annotation_id']}", params=params)

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"
    assert len(client.get(f"{TINY}/images/img_a").json()["annotations"]) == 1


def test_links_can_be_set_by_hand(client, new_annotation):
    label = make_label(client)
    created = new_annotation(client, label["label_id"], box=(110, 110, 130, 130)).json()
    assert created["linked_boxes"] == [] and created["source"] == "expert_added"
    url = f"{TINY}/annotations/{created['annotation_id']}/links"

    response = client.put(url, json={"base_version": 1, "box_ids": ["img_a_b01"]})

    assert response.status_code == 200
    linked = response.json()
    assert (linked["version"], linked["linked_boxes"], linked["source"]) == (
        2, ["img_a_b01"], "box")
    boxes = client.get(f"{TINY}/images/img_a").json()["boxes"]
    assert [box["resolved"] for box in boxes] == [False, True]

    cleared = client.put(url, json={"base_version": 2, "box_ids": []}).json()
    assert (cleared["linked_boxes"], cleared["source"]) == ([], "expert_added")


def test_links_to_a_box_that_is_not_on_the_image_are_422(client, new_annotation):
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()
    url = f"{TINY}/annotations/{created['annotation_id']}/links"

    for box_ids in (["img_c_b00"], ["nope"], ["img_a_b00", "nope"]):
        response = client.put(url, json={"base_version": 1, "box_ids": box_ids})
        assert response.status_code == 422, box_ids              # a box in the body, not the path
        assert response.json()["error"] == "unknown_box"
    assert client.get(f"{TINY}/images/img_a").json()["annotations"][0]["version"] == 1


@pytest.mark.parametrize("body", [
    {}, {"box_ids": []}, {"base_version": 1}, {"base_version": "1", "box_ids": []},
    {"base_version": 1.0, "box_ids": []}, {"base_version": 1, "box_ids": "img_a_b00"},
    {"base_version": 1, "box_ids": [5]}, {"base_version": 1, "box_ids": None},
])
def test_the_body_of_a_links_request_is_checked_strictly(client, new_annotation, body):
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()

    response = client.put(f"{TINY}/annotations/{created['annotation_id']}/links", json=body)

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"


def test_the_mask_is_sent_back_with_its_place_in_the_image(client, new_annotation):
    label = make_label(client)
    created = new_annotation(client, label["label_id"], box=(60, 70, 90, 90)).json()

    response = client.get(f"{TINY}/annotations/{created['annotation_id']}/mask.png")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-bbox"] == "60,70,90,90"
    mask = Image.open(io.BytesIO(response.content))
    assert mask.size == (30, 20)                                  # the box, cut to its bounds
    assert (np.asarray(mask.convert("L")) >= 128).all()
    assert response.headers["cache-control"] == "no-store"        # never kept: always fetched anew


def test_the_mask_is_the_current_version(client, new_annotation, png_rect):
    label = make_label(client)
    created = new_annotation(client, label["label_id"], box=(60, 70, 90, 90)).json()
    url = f"{TINY}/annotations/{created['annotation_id']}"
    client.put(url, files=multipart({"base_version": 1, "offset_x": 10, "offset_y": 20},
                                    png_rect(12, 8)))

    after_a_new_drawing = client.get(f"{url}/mask.png")
    client.put(url, files=multipart({"base_version": 2, "unsure": True}))     # no new drawing
    after_a_flag = client.get(f"{url}/mask.png")

    for response in (after_a_new_drawing, after_a_flag):
        assert response.headers["x-bbox"] == "10,20,22,28"
        assert Image.open(io.BytesIO(response.content)).size == (12, 8)


def test_the_mask_of_a_deleted_annotation_is_still_there(client, new_annotation):
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()
    client.delete(f"{TINY}/annotations/{created['annotation_id']}", params={"base_version": 1})

    response = client.get(f"{TINY}/annotations/{created['annotation_id']}/mask.png")
    assert response.status_code == 200


# --------------------------------------------------------------------------- box decisions


def test_a_box_decision_returns_the_status_of_the_boxes_of_its_image(client):
    response = client.post(f"{TINY}/boxes/img_a_b01/decision",
                           json={"decision": "wrong_box", "reason": "restoration"})

    assert response.status_code == 200
    first, second = response.json()
    assert (first["box_id"], first["decision"], first["resolved"]) == ("img_a_b00", None, False)
    assert (second["box_id"], second["decision"], second["resolved"]) == (
        "img_a_b01", "wrong_box", True)
    assert set(second) == {"box_id", "xmin", "ymin", "xmax", "ymax", "decision",
                           "linked_annotations", "resolved"}


def test_a_decision_can_be_taken_back(client):
    client.post(f"{TINY}/boxes/img_a_b01/decision", json={"decision": "wrong_box"})

    response = client.post(f"{TINY}/boxes/img_a_b01/decision", json={"decision": "cleared"})

    second = response.json()[1]
    assert (second["decision"], second["resolved"]) == ("cleared", False)
    assert client.post(f"{TINY}/images/img_a/done").status_code == 409       # open again


def test_a_decision_is_recorded_for_the_annotator_of_the_session(client, db):
    """The decision's row is read from PostgreSQL, where v1 read its SQLite file. The row names its image by the
    database's number for it, so the query looks up the image's id in the API (``image_key``)."""
    log_in(client, "filho")
    client.post(f"{TINY}/boxes/img_c_b00/decision", json={"decision": "wrong_box",
                                                           "reason": "artefact"})

    with db.connect() as connection:
        [row] = connection.execute(sa.text(
            "SELECT box_decisions.box_id, images.image_key, box_decisions.annotator, box_decisions.decision, "
            "box_decisions.reason FROM box_decisions JOIN images USING (project_id, image_id)")).all()
    assert tuple(row) == ("img_c_b00", "img_c", "filho", "wrong_box", "artefact")


def test_a_decision_on_an_unknown_box_is_404(client):
    for box in ("img_a_b99", "nope", "img_b"):
        response = client.post(f"{TINY}/boxes/{box}/decision", json={"decision": "wrong_box"})
        assert response.status_code == 404 and response.json()["error"] == "unknown_box"


@pytest.mark.parametrize("body", [
    {}, {"decision": "maybe"}, {"decision": 1}, {"decision": None}, {"reason": "healthy"},
    {"decision": "wrong_box", "reason": 5}, {"decision": "wrong_box", "reason": "x" * 201},
])
def test_a_decision_of_the_wrong_shape_is_422(client, body):
    response = client.post(f"{TINY}/boxes/img_a_b00/decision", json=body)

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"
    assert client.get(f"{TINY}/images/img_a").json()["boxes"][0]["decision"] is None


# --------------------------------------------------------------------------- unknown things


def test_unknown_ids_are_404(client, data_root):
    """v1's list named the folder of its project in one address; v2 has no project folder, so the address names
    the folder of the project's data instead (an absolute path is no project name either way)."""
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
        f"/api/projects/{data_root / 'tiny'}/queue",
        f"{TINY}/annotations/999/mask.png",              # an unknown annotation
        f"{TINY}/annotations/abc/mask.png",
    ]
    for url in urls:
        response = client.get(url)
        assert response.status_code == 404, url
    assert client.get("/api/projects/nope/queue").json()["error"] == "unknown_project"
    assert client.get(f"{TINY}/images/img_zz").json()["error"] == "unknown_image"
    assert client.get(f"{TINY}/annotations/999/mask.png").json()["error"] == "unknown_annotation"


@pytest.mark.parametrize("method, url, code", [
    ("GET", "/api/projects/ti%00ny/queue", "unknown_project"),
    ("GET", f"{TINY}/images/img%00a", "unknown_image"),
    ("GET", f"{TINY}/images/img%00a/display.png", "unknown_image"),
    ("POST", f"{TINY}/images/img%00a/annotations", "unknown_image"),
    ("POST", f"{TINY}/boxes/img_a%00b00/decision", "unknown_box"),
])
def test_an_id_that_no_row_can_have_is_404_not_a_failure(client, png_rect, method, url, code):
    # New in v2: PostgreSQL keeps no text with the character NUL in it, and refuses a query that
    # names one. Such an id is no id of anything, and is answered as every unknown id is.
    if url.endswith("/decision"):
        options = {"json": {"decision": "wrong_box"}}
    elif url.endswith("/annotations"):
        options = {"files": multipart(GOOD_META, png_rect(10, 10))}
    else:
        options = {}

    response = client.request(method, url, **options)

    assert response.status_code == 404
    assert response.json()["error"] == code


# PostgreSQL keeps no text with the character NUL in it, where v1's SQLite kept it. So a NUL in any
# text of a body is refused, as a body of the wrong shape is, before the database is asked: 422
# invalid_request for a JSON body, 422 invalid_meta for the meta of a drawing. Nothing is kept.
# (A NUL in an id of the address is "no such one", above; one in the expert's name at the login is
# the web foundation's, tested in test_web_app.py.)


@pytest.mark.parametrize("method, path, body, field", [
    ("POST", "labels", {"name": "Restau\u0000ração"}, "body.name"),       # close to no label: it would be kept
    ("PATCH", "labels/1", {"name": "Cá\u0000rie"}, "body.name"),
    ("POST", "boxes/img_a_b01/decision", {"decision": "wrong_box", "reason": "arte\u0000fact"}, "body.reason"),
    ("PUT", "annotations/1/links", {"base_version": 1, "box_ids": ["img_a_b01\u0000"]}, "body.box_ids"),
], ids=["new label", "renamed label", "reason of a decision", "box id of the links"])
def test_text_with_a_nul_in_a_json_body_is_422_and_nothing_is_kept(client, new_annotation, method, path, body,
                                                                   field):
    label = make_label(client)                                      # label 1
    new_annotation(client, label["label_id"])                       # annotation 1, on img_a
    before = (client.get(f"{TINY}/labels").json(), client.get(f"{TINY}/images/img_a").json())

    response = client.request(method, f"{TINY}/{path}", json=body)

    assert response.status_code == 422, response.text
    assert response.json()["error"] == "invalid_request"
    assert [detail["field"] for detail in response.json()["details"]] == [field]
    assert (client.get(f"{TINY}/labels").json(), client.get(f"{TINY}/images/img_a").json()) == before


def test_a_client_uuid_with_a_nul_is_422_and_nothing_is_kept(client, png_rect):
    make_label(client)

    response = client.post(f"{TINY}/images/img_a/annotations",
                           files=multipart({**GOOD_META, "client_uuid": "u-\u00001"}, png_rect(10, 10)))

    assert response.status_code == 422, response.text
    assert response.json()["error"] == "invalid_meta"
    assert [detail["field"] for detail in response.json()["details"]] == ["client_uuid"]
    assert client.get(f"{TINY}/images/img_a").json()["annotations"] == []


def test_every_body_that_the_expert_api_reads_refuses_a_nul():
    # One rule, inherited from one base model: a body added later cannot forget it.
    bodies = [value for value in vars(expert_api).values()
              if isinstance(value, type) and issubclass(value, BaseModel) and value.__module__ == expert_api.__name__]

    assert {body.__name__ for body in bodies} >= {"LabelBody", "RenameBody", "HeartbeatBody", "LinksBody",
                                                  "DecisionBody", "NewAnnotationMeta", "AnnotationChanges"}
    assert all(issubclass(body, RequestBody) for body in bodies)


@pytest.mark.parametrize("annotation_id", ["abc", "1.5", "-1", "+1", " 1", "١", "9" * 30, "0x1",
                                           # the largest PostgreSQL integer and numbers past it, and one
                                           # longer than Python's int() will read (4300 digits)
                                           "2147483647", "2147483648", "9" * 10, "9" * 18,
                                           pytest.param("9" * 5000, id="5000 digits")])
def test_an_annotation_number_that_is_not_a_plain_number_is_404_not_a_complaint(
        client, annotation_id):
    """New in v2: the numbers that are too large for the database are "no such annotation" too, and the
    change of an annotation (``PUT``) is asked as well as v1's three routes."""
    for response in (client.get(f"{TINY}/annotations/{annotation_id}/mask.png"),
                     client.delete(f"{TINY}/annotations/{annotation_id}",
                                   params={"base_version": 1}),
                     client.put(f"{TINY}/annotations/{annotation_id}/links",
                                json={"base_version": 1, "box_ids": []}),
                     client.put(f"{TINY}/annotations/{annotation_id}",
                                files=multipart({"base_version": 1, "unsure": True}))):
        assert response.status_code == 404
        assert response.json()["error"] == "unknown_annotation"


def test_projects_isolated_over_api(client, new_annotation):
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


def test_names_with_spaces_and_accents_work_end_to_end(client, services, data_root, png_rect):
    # An image whose file name has a space and an accent, and labels with accents, go through every step that
    # the iPad takes, from the queue to the mask: the names are only ever looked up (in the database, and in the
    # data folder for the picture), so they must come back exactly as they were given. The page writes an id
    # into an address with encodeURIComponent, which is what quote(..., safe="") does.
    grey = np.full((48, 64), 120, dtype=np.uint8)
    add_project(services, data_root, "acentos", {"cárie 01.png": grey, "b.png": grey})
    image = "cárie 01"
    at = f"/api/projects/acentos/images/{quote(image, safe='')}"

    answers = {"queue": client.get("/api/projects/acentos/queue"),
               "label": client.post("/api/projects/acentos/labels", json={"name": "Cárie Oclusal"}),
               "open": client.post(f"{at}/open")}
    label = answers["label"].json()
    answers["annotation"] = client.post(f"{at}/annotations", files=multipart(
        {"client_uuid": "acentos-1", "offset_x": 10, "offset_y": 10, "label_id": label["label_id"]},
        png_rect(20, 15)))
    annotation = answers["annotation"].json()
    answers["image"] = client.get(at)
    answers["display.png"] = client.get(f"{at}/display.png")
    answers["mask.png"] = client.get(f"/api/projects/acentos/annotations/{annotation['annotation_id']}/mask.png")
    answers["rename"] = client.patch(f"/api/projects/acentos/labels/{label['label_id']}",
                                     json={"name": "Lesão Proximal"})
    answers["image after the rename"] = client.get(at)

    for step, response in answers.items():
        assert response.status_code == 200, (step, response.text)
    assert answers["queue"].json()["next"] == ["b", image]
    assert label["name"] == "Cárie Oclusal"
    assert answers["open"].json() == {"image_id": image, "status": "in_progress"}
    assert (annotation["image_id"], annotation["label_name"]) == (image, "Cárie Oclusal")
    assert answers["image"].json()["image_id"] == image
    assert answers["image"].json()["annotations"] == [annotation]
    assert Image.open(io.BytesIO(answers["display.png"].content)).size == (64, 48)
    assert answers["mask.png"].headers["x-bbox"] == "10,10,30,25"
    assert answers["rename"].json()["name"] == "Lesão Proximal"
    assert answers["image after the rename"].json()["annotations"][0]["label_name"] == "Lesão Proximal"


# --------------------------------------------------------------------------- the rules of the app, on the real routes
#
# The web foundation's tests (test_web_app.py) check these rules on routes made for the test. They are checked
# again here, as v1 wrote them, on the routes that the iPad uses: a route that escaped the rules would be a gap in
# the program, whatever the foundation's tests say.

# Every route of the expert API, and a path that is no route at all: none may answer without a login.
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
def test_every_api_route_but_login_needs_the_session(app, tiny, method, url):
    with TestClient(app) as stranger:
        response = stranger.request(method, url)

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"
    assert isinstance(response.json()["message"], str)


def test_login_is_checked_before_anything_is_read(app, tiny):
    # A body that could not be read at all. If the server read it before looking at the cookie,
    # the answer would be about the body (400 or 422); it is the refusal to talk to a stranger.
    with TestClient(app) as stranger:
        response = stranger.post(f"{TINY}/images/img_a/annotations", content=b"--x\r\nnot a part",
                                 headers={"content-type": "multipart/form-data; boundary=nothing"})
    assert response.status_code == 401


def test_the_browser_is_told_to_keep_no_copy_of_any_answer_of_the_api(client, new_annotation):
    # No image may be stored on the iPad (spec, section 1). "no-cache" is not enough: it lets
    # Safari keep a copy on its disk and only makes it ask before using it. "no-store" forbids
    # keeping one, for the X-ray and the masks as for every other answer of the API.
    label = make_label(client)
    created = new_annotation(client, label["label_id"]).json()
    answers = {
        "display.png": client.get(f"{TINY}/images/img_a/display.png"),
        "mask.png": client.get(f"{TINY}/annotations/{created['annotation_id']}/mask.png"),
        "JSON": client.get(f"{TINY}/images/img_a"),
        "an error": client.get(f"{TINY}/images/img_zz"),
    }

    assert answers["display.png"].status_code == 200 and answers["mask.png"].status_code == 200
    for what, response in answers.items():
        assert response.headers.get_list("cache-control") == ["no-store"], what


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
def test_every_error_is_json_with_a_code_and_a_message(client, method, url, options):
    response = client.request(method, url, **options)

    assert 400 <= response.status_code < 500
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert isinstance(body["error"], str) and body["error"]
    assert isinstance(body["message"], str) and body["message"]


def test_a_request_of_the_wrong_shape_says_which_field_is_wrong(client):
    response = client.post(f"{TINY}/labels", json={"force": "yes"})

    assert response.status_code == 422
    fields = {detail["field"] for detail in response.json()["details"]}
    assert fields == {"body.name", "body.force"}
    assert "name" in response.json()["message"]


# --------------------------------------------------------------------------- connections


def test_overlapping_requests_each_use_a_connection_of_their_own(app, tiny, db):
    """v1 sent 48 requests at once (12 rounds of 4). There are 30 here, in 6 rounds of 5 (the list of projects is
    the fifth), and every one must be answered 200. Each use case borrows a connection from the engine's pool and
    gives it back before it returns, so the requests that run at the same time, in threads of FastAPI's pool,
    never share one; and the heartbeats, which write, take the project's lock one after the other, so none is
    lost."""
    cookie = make_token(EXPERT, "pai", read_secret(db), time.time())

    async def overlapping_requests():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test",
                                     cookies={EXPERT_COOKIE: cookie}) as browser:
            calls = []
            for _ in range(6):
                calls += [browser.get(f"{TINY}/images/img_a"),
                          browser.post(f"{TINY}/images/img_a/heartbeat", json={"seconds": 1}),
                          browser.get(f"{TINY}/labels"),
                          browser.get(f"{TINY}/queue"),
                          browser.get("/api/projects")]
            return await asyncio.gather(*calls)

    responses = asyncio.run(overlapping_requests())

    assert [response.status_code for response in responses] == [200] * 30
    assert image_row(db)["active_seconds"] == 6          # all 6 heartbeats counted

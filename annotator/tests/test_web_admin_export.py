"""Tests for the export routes of the admin API (annotator.interfaces.web.admin_api), over PostgreSQL and a real folder.

The admin screen's Export panel calls three routes (spec 7.2), and they are tested the way the panel uses them, through
a ``TestClient`` in front of the whole app: the routes, the use case (``Exports``), the SQL reader and the file store,
wired by the composition root, over the test database and an ``exports/`` folder in ``tmp_path``::

    POST /api/admin/projects/{p}/exports            {include_unfinished} -> {file, images, annotations, bytes}
    GET  /api/admin/projects/{p}/exports            [{file, created_at, bytes}], newest first
    GET  /api/admin/projects/{p}/exports/{file}     the file, as an attachment

What is in the file is ``test_infrastructure_coco.py``'s; here it is the HTTP side: the answers, the headers of a
download (an attachment, never kept), a name that is no export (404), a project that is not there (404), a body of the
wrong shape (422), and a folder that cannot be written (500 ``export_failed`` with the system's words and no path).
That the routes are the admin's (the expert's cookie is refused) and that a write must say it is JSON are tested for
every admin route together, in ``test_web_admin_api.py``.
"""

import json
import re
import warnings

import numpy as np
import pytest

with warnings.catch_warnings():
    # Starlette 1.x would like its TestClient to run on the `httpx2` package and says so when it
    # finds `httpx`, the package that pyproject.toml lists for the tests. The warning is about
    # which package is installed, not about this code. Delete this block when the test
    # dependency is changed to httpx2.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from annotator.interfaces.web import login

from application_support import png_of
from conftest import TEST_ADMIN_PASSCODE

ADMIN = "/api/admin"
EXPORTS = f"{ADMIN}/projects/tiny/exports"
NAME = re.compile(r"tiny-coco-\d{8}-\d{6}Z(-\d+)?\.json")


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
def worked(services, tiny):
    """The tiny project after some work: one label; ``img_a`` is done with two drawings, ``img_b`` has one drawing and
    is in progress. (So the default export has 1 image and 2 annotations, and the other 3 images and 3 annotations.)"""
    services.labels.create(tiny, "Cárie", "pai")
    services.work.open(tiny, "img_a", "pai")
    lesion = png_of(np.ones((20, 30), dtype=bool))
    for index, offset in enumerate([(60, 55), (155, 60)]):
        services.annotating.create(tiny, "img_a", "pai", client_uuid=f"a{index}", mask_png=lesion,
                                   offset_xy=offset, label_id=1, active_seconds=10.0, stroke_count=2)
    services.work.finish(tiny, "img_a", "pai")
    services.work.open(tiny, "img_b", "pai")
    services.annotating.create(tiny, "img_b", "pai", client_uuid="b0", mask_png=lesion, offset_xy=(10, 100),
                               label_id=1)
    return tiny


def export(browser, project="tiny", **body):
    """``POST .../exports`` as the panel sends it: a JSON body, with ``include_unfinished`` as the checkbox says."""
    return browser.post(f"{ADMIN}/projects/{project}/exports", json={"include_unfinished": False, **body})


# --------------------------------------------------------------------------- export, list, download


def test_export_then_list_then_download(admin, worked, test_settings):
    made = export(admin)

    assert made.status_code == 200
    answer = made.json()
    assert set(answer) == {"file", "images", "annotations", "bytes"}
    assert NAME.fullmatch(answer["file"])
    assert (answer["images"], answer["annotations"]) == (1, 2)
    on_disk = test_settings.exports_dir / "tiny" / answer["file"]
    assert answer["bytes"] == on_disk.stat().st_size

    listed = admin.get(EXPORTS)

    assert listed.status_code == 200
    assert listed.json() == [{"file": answer["file"], "created_at": listed.json()[0]["created_at"],
                              "bytes": answer["bytes"]}]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.000\+00:00", listed.json()[0]["created_at"])

    download = admin.get(f"{EXPORTS}/{answer['file']}")

    assert download.status_code == 200
    assert download.content == on_disk.read_bytes()
    document = download.json()
    assert document["info"]["scope"] == "finished" and len(document["annotations"]) == 2
    assert "Cárie" in download.content.decode("utf-8")                     # the accents are the file's, as bytes


def test_include_unfinished_is_in_the_body_and_changes_what_is_exported(admin, worked):
    everything = export(admin, include_unfinished=True).json()
    finished = export(admin, include_unfinished=False).json()

    assert (everything["images"], everything["annotations"]) == (3, 3)
    assert (finished["images"], finished["annotations"]) == (1, 2)


def test_the_list_is_empty_before_the_first_export_and_newest_first_after(admin, worked):
    assert admin.get(EXPORTS).json() == []

    first = export(admin).json()["file"]
    second = export(admin, include_unfinished=True).json()["file"]
    third = export(admin).json()["file"]

    assert [item["file"] for item in admin.get(EXPORTS).json()] == [third, second, first]
    assert len({first, second, third}) == 3


def test_the_download_is_an_attachment_with_the_name_of_the_file_and_is_not_to_be_kept(admin, worked):
    name = export(admin).json()["file"]

    download = admin.get(f"{EXPORTS}/{name}")

    assert download.headers["content-disposition"] == f'attachment; filename="{name}"'
    assert download.headers["content-type"].startswith("application/json")
    # Every answer of the API says no-store, a download too: the file is the patient-derived data of the study.
    assert download.headers.get_list("cache-control") == ["no-store"]
    assert admin.get(EXPORTS).headers.get_list("cache-control") == ["no-store"]
    assert export(admin).headers.get_list("cache-control") == ["no-store"]


def test_a_project_without_a_boxes_file_exports_too(admin, services, plain, test_settings):
    services.labels.create(plain, "Cárie", "pai")

    answer = admin.post(f"{ADMIN}/projects/plain/exports", json={"include_unfinished": True}).json()

    assert answer["images"] == 3 and answer["annotations"] == 0
    assert (test_settings.exports_dir / "plain" / answer["file"]).is_file()


def test_exports_of_one_project_are_not_the_exports_of_another(admin, worked, plain):
    name = export(admin).json()["file"]

    assert admin.get(f"{ADMIN}/projects/plain/exports").json() == []
    other = admin.get(f"{ADMIN}/projects/plain/exports/{name}")
    assert other.status_code == 404 and other.json()["error"] == "not_found"


# --------------------------------------------------------------------------- the name in the address


@pytest.mark.parametrize("file", [
    "..%2Fx",                                                    # a way up, as the address can write it
    "..%2F..%2Fetc%2Fpasswd",
    "..%5Cx",                                                    # ... and with a backslash
    "x.json",                                                    # not an export name
    "tiny-coco-20261012-153000Z.json.bak",
    "TINY-COCO-20261012-153000Z.JSON",
    "tiny-coco-20261012-153000Z.json%00",                        # a NUL
    "tiny-coco-20261012-153000Z.json%0A",                        # a line break at the end
    "tiny-coco-20261012-153000Z.json%20",
    "%E2%80%AEnosj.Z000351-21016202-ococ-ynit",                  # text that runs backwards
    "tiny-coco-20261012-153000Z.json",                           # a name that looks right and is not there
    "tiny-coco-20261012-153000Z-2.json",
    "other-coco-20261012-153000Z.json",
])
def test_a_file_name_that_is_not_an_export_is_404(admin, worked, file):
    export(admin)                                                # there is one export, with another name

    response = admin.get(f"{EXPORTS}/{file}")

    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_the_message_of_a_missing_file_names_it_and_never_a_path_of_this_computer(admin, worked, tmp_path):
    response = admin.get(f"{EXPORTS}/tiny-coco-20261012-153000Z.json")

    assert response.status_code == 404
    message = response.json()["message"]
    assert "tiny-coco-20261012-153000Z.json" in message and "tiny" in message
    assert str(tmp_path) not in message


def test_a_path_through_the_exports_folder_leads_nowhere_else(admin, worked, test_settings):
    # A file that is in the exports folder but not in this project's: reached by the way up from the folder of the
    # project. The address is taken apart by the router before the route is called, so the name never gets to be
    # joined into a path as it came.
    export(admin)                                              # so that exports/ and exports/tiny/ are there
    (test_settings.exports_dir / "elsewhere-coco-20261012-153000Z.json").write_text("{}", encoding="utf-8")

    for file in ("..%2Felsewhere-coco-20261012-153000Z.json", "%2e%2e/elsewhere-coco-20261012-153000Z.json"):
        response = admin.get(f"{EXPORTS}/{file}")
        assert response.status_code == 404, file


# --------------------------------------------------------------------------- an unknown project


@pytest.mark.parametrize("method, path", [
    ("POST", "/projects/nope/exports"),
    ("GET", "/projects/nope/exports"),
    ("GET", "/projects/nope/exports/nope-coco-20261012-153000Z.json"),
    ("POST", "/projects/ti%00ny/exports"),                       # a name no project can have (PostgreSQL: no NUL)
    ("GET", "/projects/ti%00ny/exports"),
    ("GET", "/projects/ti%00ny/exports/tiny-coco-20261012-153000Z.json"),
    ("GET", "/projects/TINY/exports"),                           # names are looked up exactly
    ("POST", "/projects/%2e%2e%2e/exports"),
])
def test_an_unknown_project_is_404_unknown_project(admin, worked, test_settings, method, path):
    body = {"json": {"include_unfinished": False}} if method == "POST" else {}
    response = admin.request(method, f"{ADMIN}{path}", **body)

    assert response.status_code == 404, path
    assert response.json()["error"] == "unknown_project"
    assert not (test_settings.exports_dir / "nope").exists()           # no folder was made for it


def test_an_archived_project_can_be_exported_and_its_files_downloaded(admin, worked):
    admin.patch(f"{ADMIN}/projects/tiny", json={"archived": True})

    answer = export(admin)

    assert answer.status_code == 200
    assert admin.get(f"{EXPORTS}/{answer.json()['file']}").status_code == 200


# --------------------------------------------------------------------------- the body


def test_the_body_may_leave_out_include_unfinished_which_then_means_no(admin, worked):
    answer = admin.post(EXPORTS, json={})

    assert answer.status_code == 200 and answer.json()["images"] == 1
    assert admin.post(EXPORTS, json={"include_unfinished": None}).status_code == 422       # but null is not false


@pytest.mark.parametrize("body", [
    {"include_unfinished": "yes"},                               # strict: a text is not a boolean
    {"include_unfinished": "true"},
    {"include_unfinished": 1},
    {"include_unfinished": 0},
    {"include_unfinished": []},
    [True],
    "true",
])
def test_a_body_of_the_wrong_shape_is_422_and_exports_nothing(admin, worked, test_settings, body):
    response = admin.post(EXPORTS, json=body)

    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert not test_settings.exports_dir.exists()


def test_a_request_with_no_body_at_all_is_422_not_an_export_nobody_asked_for(admin, worked, test_settings):
    # It says it is JSON (the middleware lets it through) and has nothing to say.
    response = admin.post(EXPORTS, headers={"Content-Type": "application/json"})

    assert response.status_code == 422 and response.json()["error"] == "invalid_request"
    assert not test_settings.exports_dir.exists()


def test_extra_keys_in_the_body_are_ignored_as_everywhere_in_the_api(admin, worked):
    answer = admin.post(EXPORTS, json={"include_unfinished": True, "format": "yolo"})

    assert answer.status_code == 200 and answer.json()["images"] == 3


# --------------------------------------------------------------------------- when the folder cannot be written


def test_a_folder_that_cannot_be_written_is_500_export_failed_with_the_systems_words_and_no_path(
        admin, worked, test_settings, unwritable):
    exports = test_settings.exports_dir
    exports.mkdir()
    unwritable(exports)

    response = export(admin)

    assert response.status_code == 500
    answer = response.json()
    assert answer["error"] == "export_failed"
    assert "Permission denied" in answer["message"]
    assert str(exports) not in answer["message"] and "/" not in answer["message"]       # never a path of this computer
    assert response.headers.get_list("cache-control") == ["no-store"]
    assert list(exports.iterdir()) == []                          # not even the folder of the project


def test_the_same_request_works_once_the_folder_can_be_written_again(admin, worked, test_settings, unwritable):
    exports = test_settings.exports_dir
    exports.mkdir()
    unwritable(exports)
    assert export(admin).status_code == 500
    exports.chmod(0o700)                                          # (the fixture puts it back at the end anyway)

    assert export(admin).status_code == 200
    assert len(admin.get(EXPORTS).json()) == 1


def test_a_listing_that_cannot_be_read_is_500_export_failed_too(admin, worked, test_settings, unreadable):
    first = export(admin).json()["file"]
    folder = test_settings.exports_dir / "tiny"
    unreadable(folder)

    listing = admin.get(EXPORTS)
    download = admin.get(f"{EXPORTS}/{first}")

    for response in (listing, download):
        assert response.status_code == 500 and response.json()["error"] == "export_failed"
        assert "Permission denied" in response.json()["message"]
        assert str(folder) not in response.json()["message"]


# --------------------------------------------------------------------------- what the screen reads, in the answer


def test_the_answer_is_what_the_screen_shows_and_the_file_is_what_the_answer_says(admin, worked, test_settings):
    answer = export(admin, include_unfinished=True).json()

    document = json.loads(admin.get(f"{EXPORTS}/{answer['file']}").content)

    assert answer["images"] == len(document["images"]) and answer["annotations"] == len(document["annotations"])
    assert answer["bytes"] == len((test_settings.exports_dir / "tiny" / answer["file"]).read_bytes())

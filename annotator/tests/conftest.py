"""Shared pytest fixtures for the annotator tests.

Almost every test needs a project to work on, so the fixtures below build small ones inside
pytest's temporary folder (``tmp_path``). Nothing is ever written to the real
``annotator/projects/`` folder, and every test gets a fresh, empty ``tmp_path``.

The fixtures, and what they create inside ``tmp_path``::

    tiny_files      tiny_files/images/  boxes.json  splits.json     the raw input data
    tiny_project    projects/tiny/     a project with boxes and a priority queue
    plain_project   projects/plain/    a project with no boxes and no queue
                    (its three images live in plain_files/images/)
    conn            an open connection to tiny_project's database, projects/tiny/state/
                    (a test that needs the database of another project opens its own)
    png_of, draw    two helpers for tests that need an annotation, given as functions: one makes
                    the PNG the iPad uploads, the other saves a rectangle as an annotation
    unreadable      a function that takes every permission away from a file or folder, for one
                    test (the permissions come back when it ends)

The tests of the PostgreSQL code use four more fixtures, defined at the end of this file. They
need a PostgreSQL server for tests (``docker compose --profile test up -d test-db``) whose address
is in ``ANNOTATOR_TEST_DATABASE_URL``::

    database_url        a database made for the whole test run, migrated, dropped at the end
    engine              an engine on that database
    db                  the same engine with every table emptied first (the secret is kept)
    empty_database_url  a database with no tables, made for one test and dropped after it

A test that uses any of them is marked ``postgres``. Without the server such a test fails (it is
not skipped: a skipped test looks like a passing run), unless it is left out with
``pytest -m "not postgres"``.

The tests of the web app run the whole program over that database: the real use cases and the
real adapters, wired by the composition root (``annotator.bootstrap``) exactly as the program
wires them. The last fixtures of this file build that stack, again inside ``tmp_path``::

    data_root       data/tiny/   images/  boxes.json  splits.json     the folder that projects
                    data/plain/  images/                              are made from (./data)
    test_settings   the settings: passcode "1234", admin passcode "admin-pass", and the four
                    folders under tmp_path
    services        the use cases over the test database (``db``) and that data folder
    tiny, plain     the projects "tiny" and "plain", made as the admin makes them: their names
    app             the whole app, with the session secret of the test database
    client          a browser stand-in for the app, logged in as the expert "pai", with both
                    projects made

They all stand on ``db``, so a test that uses one of them is marked ``postgres`` as well.

``tiny_project`` and ``plain_project`` deliberately share one ``projects/`` root. Later tests
use both in a single test and check that what happens in one project (labels, annotations)
is invisible from the other, which is only a meaningful check if both sit side by side.

The data comes from ``annotator.devdata.make_dev_files``: the same tiny dataset that is used
to try the app in a browser, so the tests and the manual checks look at the same images.
"""

import functools
import io
import os
import secrets
import sqlite3
import stat
import uuid
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from fastapi import FastAPI
from PIL import Image
from sqlalchemy import URL, Engine, text
from sqlalchemy.engine import make_url

with warnings.catch_warnings():
    # Starlette 1.x would like its TestClient to run on the `httpx2` package and says so when it
    # finds `httpx`, the package that pyproject.toml lists for the tests. The warning is about
    # which package is installed, not about this code. Delete this block when the test
    # dependency is changed to httpx2.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from annotator.db import open_db
from annotator.devdata import make_dev_files
from annotator.project import ProjectConfig, create_project
from annotator.settings import Settings, load_settings

if TYPE_CHECKING:
    # Only for the type hints of the fixtures below. The fixtures import the program's modules
    # when they run, not when this file is loaded (see `draw`).
    from annotator.application.services import Services

# The order in which the real CariesXrays project is queued. The splits file made by
# make_dev_files has no "val" group on purpose: code must cope with a group that is named
# in the order but absent from the file.
TINY_QUEUE_ORDER = ["test_expert_priority", "test", "val", "train"]


@pytest.fixture
def tiny_files(tmp_path: Path) -> Path:
    """A folder with ``images/``, ``boxes.json`` and ``splits.json`` (3 images, 3 boxes).

    The raw material a project is created from; it stands in for ``data/cariesxrays/``.
    """
    return make_dev_files(tmp_path / "tiny_files")


@pytest.fixture
def tiny_project(tmp_path: Path, tiny_files: Path) -> ProjectConfig:
    """Project ``tiny``: three images, three boxes and a priority queue.

    Images ``img_a.png`` and ``img_b.png`` are 300x200 grey and ``img_c.jpg`` is 300x200
    colour. Boxes (xmin, ymin, xmax, ymax): ``img_a_b00`` (50, 50, 100, 100) and
    ``img_a_b01`` (150, 50, 200, 100) on img_a, none on img_b, ``img_c_b00`` (10, 10, 40, 40)
    on img_c. The queue puts img_c first, then img_a, then img_b.
    """
    return create_project(
        tmp_path / "projects",
        "tiny",
        images=tiny_files / "images",
        boxes=tiny_files / "boxes.json",
        queue=tiny_files / "splits.json",
        queue_order=TINY_QUEUE_ORDER,
    )


@pytest.fixture
def plain_project(tmp_path: Path) -> ProjectConfig:
    """Project ``plain``: the same three images, but no boxes and no queue file."""
    files = make_dev_files(tmp_path / "plain_files", with_boxes=False)
    return create_project(tmp_path / "projects", "plain", images=files / "images")


@pytest.fixture
def conn(tiny_project: ProjectConfig) -> Iterator[sqlite3.Connection]:
    """An open connection to the tiny project's database; it is closed when the test ends."""
    connection = open_db(tiny_project)
    yield connection
    connection.close()


@pytest.fixture
def png_of() -> Callable[..., bytes]:
    """The function ``png_of(mask, size=None) -> bytes``: the PNG the iPad uploads for a drawing.

    ``mask`` is a boolean array (rows, then columns). The picture is RGBA, like what a browser
    canvas exports: opaque white where the mask is set and fully transparent elsewhere. It has the
    size ``(width, height)`` that is given, with the mask at its top-left corner, or the size of
    the mask itself when no size is given.
    """

    def make(mask, size=None) -> bytes:
        mask = np.asarray(mask, dtype=bool)
        width, height = size if size is not None else (mask.shape[1], mask.shape[0])
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
        pixels[:mask.shape[0], :mask.shape[1]][mask] = 255
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        return buffer.getvalue()

    return make


@pytest.fixture
def draw(png_of) -> Callable[..., dict]:
    """The function ``draw(conn, cfg, label, x0, y0, x1, y1, ...) -> dict``: save a rectangle.

    It creates an annotation shaped like the filled rectangle with corners (x0, y0) and (x1, y1),
    x1 and y1 not included, and returns it as ``create_annotation`` does. ``label`` is a label
    as ``create_label`` returns it. The rectangle is drawn on ``image_id`` (default ``img_a``)
    with its corner at the pixel (x0, y0) of the *display*; the tiny images are shown as they are
    (scale 1), so those are also the pixels of the image. Every call is a new drawing, unless
    ``client_uuid`` repeats an earlier one. The remaining options are those of the API:
    ``unsure``, ``annotator``, ``active_seconds`` and ``stroke_count``.

    ``create_annotation`` is imported when the function runs, not when this file is loaded, so
    that a mistake in ``annotator.annotations`` breaks the tests that use it and not every test.
    """

    def make(conn, cfg, label, x0, y0, x1, y1, *, image_id="img_a", client_uuid=None,
             unsure=False, annotator="pai", active_seconds=12.0, stroke_count=3) -> dict:
        from annotator.annotations import create_annotation  # not at the top: see the docstring

        mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
        return create_annotation(
            conn, cfg, image_id, client_uuid or uuid.uuid4().hex, png_of(mask), (x0, y0),
            label["label_id"], unsure, annotator, active_seconds, stroke_count)

    return make


@pytest.fixture
def unreadable() -> Iterator[Callable[[Path], None]]:
    """The function ``unreadable(path)``: take every permission away from a file or a folder.

    For a folder that also means that nothing in it can be looked at. The permissions come back
    when the test ends (a folder without them cannot even be deleted with the rest of the test's
    files). A test that uses this checks what the program does when the operating system says
    "permission denied", and it can only do that if the account that runs the tests is really
    refused: root is not (it reads everything), and then the test is skipped, since it would
    test nothing.
    """
    changed: list[tuple[Path, int]] = []

    def take_away(path: Path) -> None:
        changed.append((path, stat.S_IMODE(path.stat().st_mode)))
        path.chmod(0o000)
        try:
            if path.is_dir():
                os.listdir(path)
            else:
                path.read_bytes()
        except PermissionError:
            return
        pytest.skip("this account is not refused access to a path with no permissions (root?)")

    yield take_away

    # Outer folders first: a path inside a folder with no permissions cannot be reached to change.
    for path, mode in sorted(changed, key=lambda item: len(item[0].parts)):
        path.chmod(mode)


# --------------------------------------------------------------------------- PostgreSQL
#
# One server is shared by the whole run, but each fixture below works in a database of its own
# on it (``annotator_test_<random>``), so the tests never touch the data of the real stack, and
# a test run that is killed halfway leaves behind, at worst, a few empty scratch databases.

TEST_DATABASE_ENV = "ANNOTATOR_TEST_DATABASE_URL"

# A test that uses one of these fixtures needs the server. The marker is what lets
# ``pytest -m "not postgres"`` leave those tests out.
POSTGRES_FIXTURES = frozenset({"database_url", "engine", "db", "empty_database_url"})

NO_TEST_DATABASE = (
    f"{TEST_DATABASE_ENV} is not set, so the tests that need PostgreSQL cannot run.\n"
    "  Start the test database:  docker compose --profile test up -d test-db\n"
    "  then point the tests at it:\n"
    f"      export {TEST_DATABASE_ENV}=postgresql+psycopg://test:test@127.0.0.1:55432/postgres\n"
    '  or leave those tests out:  pytest -m "not postgres"')


def pytest_collection_modifyitems(items) -> None:
    """Mark as ``postgres`` every test that uses a PostgreSQL fixture, directly or through another.

    ``item.fixturenames`` lists the fixtures a test needs *including* the ones that its fixtures
    need in turn, so a test that asks for a fixture built on ``db`` is marked too.
    """
    for item in items:
        if POSTGRES_FIXTURES & set(item.fixturenames):
            item.add_marker(pytest.mark.postgres)


def server_url() -> URL:
    """The address of the test server, or a failing test whose message says how to start one."""
    given = os.environ.get(TEST_DATABASE_ENV, "").strip()
    if not given:
        pytest.fail(NO_TEST_DATABASE, pytrace=False)
    return make_url(given)


@functools.cache
def server_problem(server: str) -> str | None:
    """Wait for the test server, once per run: what is wrong with it, or ``None`` if it answers.

    The server may have said "healthy" a moment before it really accepts connections, so this
    waits up to 10 seconds. Doing it once per run (``functools.cache``) matters when the server
    is not there at all: every test would otherwise wait those 10 seconds before failing.
    """
    # (imported here, not at the top: see `draw` above)
    from annotator.infrastructure.database import DatabaseUnavailable, make_engine, wait_for_database

    probe = make_engine(server)
    try:
        wait_for_database(probe, timeout=10)
    except DatabaseUnavailable as error:
        return f"{error}\n  Is the test database running?  docker compose --profile test up -d test-db"
    finally:
        probe.dispose()
    return None


@contextmanager
def scratch_database() -> Iterator[str]:
    """Make an empty database on the test server, give its URL, and drop it afterwards.

    The URL is a string with the password in it, which is what ``create_engine`` and ``make_url``
    take (``str(url)`` of a SQLAlchemy URL would hide the password as ``***``). CREATE and DROP
    DATABASE cannot run inside a transaction, hence AUTOCOMMIT; ``WITH (FORCE)`` also drops the
    database if a test left a connection to it open.
    """
    from annotator.infrastructure.database import make_engine  # see `draw` above

    server = server_url()
    problem = server_problem(server.render_as_string(hide_password=False))
    if problem:
        pytest.fail(problem, pytrace=False)

    name = f"annotator_test_{secrets.token_hex(4)}"
    admin = make_engine(server).execution_options(isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{name}"'))
        try:
            yield server.set(database=name).render_as_string(hide_password=False)
        finally:
            with admin.connect() as connection:
                connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """The URL of a database made for this test run: migrated, and dropped when the run ends."""
    from annotator.infrastructure.database import make_engine  # imported here, not at the top: see `draw`
    from annotator.infrastructure.migrate import upgrade

    with scratch_database() as url:
        engine = make_engine(url)
        upgrade(engine)
        engine.dispose()
        yield url


@pytest.fixture(scope="session")
def engine(database_url: str) -> Iterator[Engine]:
    """An engine on that database; every test of the run shares it."""
    from annotator.infrastructure.database import make_engine

    engine = make_engine(database_url)
    yield engine
    engine.dispose()


@pytest.fixture
def db(engine: Engine) -> Engine:
    """The engine, after every table of the data has been emptied.

    So each test starts from nothing, whatever the tests before it left. ``app_secrets`` is not
    emptied: it holds the session secret that the migration put there, and nothing else makes
    one. ``RESTART IDENTITY`` numbers the rows from 1 again, which makes the ids a test sees the
    same however many tests ran before it, and ``CASCADE`` lets the tables be emptied together.
    The lock timeout turns a test that left a transaction open (and so would make this wait
    forever) into an error that says so.
    """
    from annotator.infrastructure.orm import DATA_TABLES

    with engine.begin() as connection:
        connection.execute(text("SET LOCAL lock_timeout = '10s'"))
        connection.execute(text(f"TRUNCATE {', '.join(DATA_TABLES)} RESTART IDENTITY CASCADE"))
    return engine


@pytest.fixture
def empty_database_url() -> Iterator[str]:
    """The URL of a database with no tables at all, for a test that runs the migration itself."""
    with scratch_database() as url:
        yield url


# --------------------------------------------------------------------------- the app, over PostgreSQL
#
# The program as it runs, made small: a data folder in tmp_path, the test database, and the use
# cases and the app built over them by the composition root (annotator.bootstrap), the code the
# program itself builds them with. A test that asks for `client` gets an iPad that is logged in,
# in front of a server with two projects.

# The passcodes of the test's app. The admin's has to be 8 characters or more, and differ from the
# expert's: the settings refuse anything else, as they do when the program starts.
TEST_PASSCODE = "1234"
TEST_ADMIN_PASSCODE = "admin-pass"


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """The data folder of the test, ``tmp_path/data``, with the tiny dataset in it twice::

        data/tiny/    images/ (img_a.png, img_b.png, img_c.jpg), boxes.json, splits.json
        data/plain/   images/ (the same three pictures), and nothing else

    It stands in for ``./data``, the folder that projects are made from. Nothing in it is a
    project yet: ``tiny`` and ``plain`` make them.
    """
    root = tmp_path / "data"
    make_dev_files(root / "tiny")
    make_dev_files(root / "plain", with_boxes=False)
    return root


@pytest.fixture
def test_settings(tmp_path: Path, data_root: Path) -> Settings:
    """The settings of the test's app, read by ``load_settings`` from a made-up environment.

    The expert's passcode is ``1234`` and the admin's ``admin-pass``. The four folders are inside
    ``tmp_path``: ``data/`` (``data_root``) and ``exports/``, ``backups/`` and ``cache/``, which do
    not exist yet (the program makes them when it first writes there). The settings of the database
    keep their defaults and are never used to connect: the tests hand the engine of the test
    database to the program themselves (``services``).
    """
    return load_settings({
        "ANNOTATOR_PASSCODE": TEST_PASSCODE,
        "ANNOTATOR_ADMIN_PASSCODE": TEST_ADMIN_PASSCODE,
        "POSTGRES_PASSWORD": "not used by the tests",
        "ANNOTATOR_DATA_ROOT": str(data_root),
        "ANNOTATOR_EXPORTS_DIR": str(tmp_path / "exports"),
        "ANNOTATOR_BACKUPS_DIR": str(tmp_path / "backups"),
        "ANNOTATOR_CACHE_DIR": str(tmp_path / "cache"),
    })


@pytest.fixture
def services(db: Engine, test_settings: Settings) -> "Services":
    """The use cases over the test database and the test's data folder, wired as the program wires
    them (``bootstrap.build_services``). ``db`` has emptied the tables: there is no project yet."""
    from annotator.bootstrap import build_services  # imported here, not at the top: see `draw`

    return build_services(test_settings, db)


@pytest.fixture
def tiny(services: "Services") -> str:
    """The project ``tiny``, made from ``data/tiny`` as the admin makes it. Returns its name.

    Images ``img_a`` and ``img_b`` are 300x200 grey PNGs and ``img_c`` a 300x200 colour JPEG.
    Boxes (xmin, ymin, xmax, ymax): ``img_a_b00`` (50, 50, 100, 100) and ``img_a_b01``
    (150, 50, 200, 100) on img_a, none on img_b, ``img_c_b00`` (10, 10, 40, 40) on img_c. The
    queue of ``splits.json``, in ``TINY_QUEUE_ORDER``, puts img_c first, then img_a, then img_b.
    """
    from annotator.application.projects import ProjectRequest

    services.projects.create(ProjectRequest("tiny", "tiny/images", "tiny/boxes.json", "tiny/splits.json",
                                            TINY_QUEUE_ORDER))
    return "tiny"


@pytest.fixture
def plain(services: "Services") -> str:
    """The project ``plain``, made from ``data/plain``: the same three images, no boxes and no
    queue file. Returns its name."""
    from annotator.application.projects import ProjectRequest

    services.projects.create(ProjectRequest("plain", "plain/images"))
    return "plain"


@pytest.fixture
def app(test_settings: Settings, services: "Services", db: Engine) -> FastAPI:
    """The whole app over ``services``, made as the program makes it (``bootstrap.build_app``), with
    the secret that signs the session cookies read from the test database, where the migration put
    it. No project is made: a test that wants them asks for ``tiny`` or ``plain`` too."""
    from annotator.bootstrap import build_app
    from annotator.infrastructure.secrets import read_secret

    return build_app(test_settings, services, read_secret(db))


@pytest.fixture
def client(app: FastAPI, tiny: str, plain: str) -> Iterator[TestClient]:
    """A browser stand-in for ``app``, logged in as the expert ``pai``, with both projects made.

    It keeps its cookies as a browser does; ``client.cookies.clear()`` makes it a stranger again.
    """
    with TestClient(app) as test_client:
        response = test_client.post("/api/login", json={"passcode": TEST_PASSCODE, "annotator": "pai"})
        assert response.status_code == 200, response.text
        yield test_client

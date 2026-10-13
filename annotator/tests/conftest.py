"""Shared pytest fixtures for the annotator tests.

Every test gets a fresh, empty temporary folder from pytest (``tmp_path``), and the fixtures below
build what a test needs inside it. Nothing is ever written to the real ``data/``, ``exports/`` or
``backups/`` folders.

First, three helpers that need no database::

    TINY_QUEUE_ORDER  the order in which the real CariesXrays project is queued; the tiny project
                      below is queued in it too
    png_of            a function that makes the PNG the iPad uploads for a drawing
    unreadable        a function that takes every permission away from a file or folder, for one
                      test (the permissions come back when it ends)
    unwritable        a function that takes only the right to write away from a folder, for one
                      test: the folder can still be read and entered (it comes back when it ends)

The tests of the PostgreSQL code use four more fixtures, defined after those. They need a
PostgreSQL server for tests (``docker compose --profile test up -d test-db``) whose address is in
``ANNOTATOR_TEST_DATABASE_URL``::

    database_url        a database made for the whole test run, migrated, dropped at the end
    engine              an engine on that database
    db                  the same engine with every table emptied first (the secret is kept)
    empty_database_url  a database with no tables, made for one test and dropped after it

A test that uses any of them is marked ``postgres``. Without the server such a test fails (it is
not skipped: a skipped test looks like a passing run), unless it is left out with
``pytest -m "not postgres"``.

The tests of the backups run the real ``pg_dump`` and ``pg_restore``. They ask for one more fixture::

    pg_tools            nothing to use: it fails the test when pg_dump or pg_restore is not installed

and are marked ``pg_tools``, with the same rule: fail, never skip, unless left out with ``pytest -m "not pg_tools"``.
The Docker image of the tests has the tools (it is built with postgresql-client-18); the Mac usually has not.
``settings_for_database(url)`` makes the settings that tell the tools, and the lock, where a database is.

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

They all stand on ``db``, so a test that uses one of them is marked ``postgres`` as well. ``tiny``
and ``plain`` sit side by side, in one database and one data folder, so that a test can check that
what happens in one project (labels, annotations) is invisible from the other.

The data comes from ``annotator.devdata.make_dev_files``: the same tiny dataset that is used
to try the app in a browser, so the tests and the manual checks look at the same images.

**The program's modules are imported inside the fixtures**, when they run, and not at the top of
this file. pytest loads this file before every test, so an import here that failed (a mistake in
one module of the program) would stop every test from running, also those that never touch that
module; inside a fixture, it fails only the tests that use it. (``annotator.settings`` and
``annotator.devdata``, small and needed by most tests, are imported at the top.)
"""

import dataclasses
import functools
import io
import os
import secrets
import shutil
import stat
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

from annotator.devdata import make_dev_files
from annotator.settings import Settings, load_settings

if TYPE_CHECKING:
    # Only for the type hints of the fixtures below (see the end of the module docstring).
    from annotator.application.services import Services

# The order in which the real CariesXrays project is queued. The splits file made by
# make_dev_files has no "val" group on purpose: code must cope with a group that is named
# in the order but absent from the file.
TINY_QUEUE_ORDER = ["test_expert_priority", "test", "val", "train"]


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


@pytest.fixture
def unwritable() -> Iterator[Callable[[Path], None]]:
    """The function ``unwritable(folder)``: take the right to write away from a folder, and only that.

    Files in it can still be read and listed; nothing can be made, renamed or removed in it. The right
    comes back when the test ends. A test that uses this checks what the program does when the operating
    system says "permission denied" to a write, and it can only do that if the account that runs the tests
    is really refused: root is not (it writes anywhere), and then the test is skipped, as ``unreadable``'s
    are, since it would test nothing.
    """
    changed: list[tuple[Path, int]] = []

    def take_away(folder: Path) -> None:
        changed.append((folder, stat.S_IMODE(folder.stat().st_mode)))
        folder.chmod(0o500)
        probe = folder / ".probe-for-the-right-to-write"
        try:
            probe.touch()
        except PermissionError:
            return
        probe.unlink()
        pytest.skip("this account is not refused the right to write into a folder without it (root?)")

    yield take_away

    for folder, mode in sorted(changed, key=lambda item: len(item[0].parts)):
        folder.chmod(mode)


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


# The tools that the backups run, and the fixture that tests which run them ask for. As with the database, a test that
# needs them fails (it is not skipped) when they are missing; ``pytest -m "not pg_tools"`` leaves those tests out.
PG_TOOLS = ("pg_dump", "pg_restore")
PG_TOOLS_FIXTURES = frozenset({"pg_tools"})

NO_PG_TOOLS = (
    "{missing} not found, so the tests of the backups, which run the PostgreSQL client tools, cannot run.\n"
    "  They are in the Docker image of the tests (it has postgresql-client-18):\n"
    "      docker compose --profile test run --rm --build tests\n"
    "  or install the PostgreSQL 18 client tools here (they must be of the same major version as the server),\n"
    '  or leave those tests out:  pytest -m "not pg_tools"')


def pytest_collection_modifyitems(items) -> None:
    """Mark as ``postgres`` every test that uses a PostgreSQL fixture, and as ``pg_tools`` every test that uses the
    ``pg_tools`` fixture, directly or through another.

    ``item.fixturenames`` lists the fixtures a test needs *including* the ones that its fixtures
    need in turn, so a test that asks for a fixture built on ``db`` is marked too.
    """
    for item in items:
        names = set(item.fixturenames)
        if POSTGRES_FIXTURES & names:
            item.add_marker(pytest.mark.postgres)
        if PG_TOOLS_FIXTURES & names:
            item.add_marker(pytest.mark.pg_tools)


def require_pg_tools() -> None:
    """Fail the running test, with the way out in the message, unless ``pg_dump`` and ``pg_restore`` are installed."""
    missing = [tool for tool in PG_TOOLS if shutil.which(tool) is None]
    if missing:
        pytest.fail(NO_PG_TOOLS.format(missing=" and ".join(missing) + (" is" if len(missing) == 1 else " are")),
                    pytrace=False)


@pytest.fixture
def pg_tools() -> None:
    """Ask for this in a test that runs ``pg_dump`` or ``pg_restore``: it fails the test when they are missing."""
    require_pg_tools()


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
    # (imported here, not at the top: see the end of the module docstring)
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
    from annotator.infrastructure.database import make_engine  # see the end of the module docstring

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
    from annotator.infrastructure.database import make_engine  # imported here: see the module docstring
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


def settings_for_database(url, **replacements) -> Settings:
    """The settings of a program that uses the database at ``url`` (a SQLAlchemy ``URL`` or a string), as ``load_settings``
    makes them; ``replacements`` replace fields of the result (``dataclasses.replace``).

    The runner of the backups tells ``pg_dump`` and ``pg_restore`` where the database is from these (the host, port,
    user, password and name of the database), so a test that uses it puts the database it is about here: the test
    server's address is not the one the defaults of the settings name (``db``).
    """
    url = make_url(url) if isinstance(url, str) else url
    settings = load_settings({
        "ANNOTATOR_PASSCODE": TEST_PASSCODE,
        "ANNOTATOR_ADMIN_PASSCODE": TEST_ADMIN_PASSCODE,
        "POSTGRES_PASSWORD": url.password,
        "ANNOTATOR_DB_HOST": url.host,
        "ANNOTATOR_DB_PORT": str(url.port),
        "ANNOTATOR_DB_NAME": url.database,
        "ANNOTATOR_DB_USER": url.username,
    })
    return dataclasses.replace(settings, **replacements)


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
    keep their defaults, which name the Compose service (``db``), and are not used to connect: the
    tests hand the engine of the test database to the program themselves, and ``services`` puts the
    test database's address in a copy of these settings for the one thing that needs it, the tools
    of the backups (``pg_dump`` and ``pg_restore`` take the address as options, not from an engine).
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
    them (``bootstrap.build_services``). ``db`` has emptied the tables: there is no project yet.

    The settings that the use cases are built from say where the test database is: the program gives them
    the same address as its engine (``bootstrap.prepare_database`` makes the engine from them), and the
    backups' tools read it from them."""
    from annotator.bootstrap import build_services  # imported here: see the module docstring

    url = db.url
    pointing_at_the_test_database = dataclasses.replace(
        test_settings, db_host=url.host, db_port=url.port, db_name=url.database, db_user=url.username,
        db_password=url.password)
    return build_services(pointing_at_the_test_database, db)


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

"""The composition root: the one place that knows every layer, and plugs the real adapters into the use cases.

The program is built in layers (``domain``, ``application``, ``infrastructure``, ``interfaces``), and a layer may
only know the layers inside it. A use case asks for what it needs in its own words, through *ports*: "a unit of
work", "the read queries", "the data folder", "a clock" (``application/ports.py``). It never says which ones. A
route asks for the use cases, through ``Services``, and never says how they were made. So somebody has to choose,
once, the real objects: PostgreSQL for the units of work and the queries, the folder of the datasets for the data,
the computer's clock for the time. That somebody is this module, and it is the only one::

    settings ─┬─ LocalDataFolder(data_root) ──────────────┐
              ├─ CachedDisplayImages(data_root, cache) ───┤
              ├─ FileExportStore(exports_dir) ────────────┤
              └─ PgBackupRunner(settings, engine) ────────┤
    engine ───┬─ unit_of_work_factory(engine) ────────────┤
              ├─ SqlQueries(engine) ──────────────────────┼─► ProjectSetup, LabelService, ImageWork, Annotating,
              └─ SqlExportReader(engine) ─────────────────┤   Exports, Backups
                 PngMaskCodec(), SystemClock(), build_coco ┘                        │
                                                                                   ▼
                       Services(..., is_healthy) ─► create_app(services, ..., routers=[expert, admin])

(``expert`` and ``admin`` are the routers of ``expert_api`` and ``admin_api``: the routes the iPad calls and the
routes the admin screen calls.)

This is *dependency injection by hand*: no framework and no registry, only constructors called in order, each
handed the objects the one before made. ``prepare_database`` makes the engine and gets the database ready,
``build_services`` makes the adapters and the use cases over them, and ``build_app`` makes the web app over the use
cases.

**Why one place, and why only here.** If a route made its own database connection, that route could only ever
run against PostgreSQL, and every route would have to agree with every other on how. Here the choice is made
once, in plain sight, and everything else stays ignorant of it: the use cases are tested over in-memory fakes
(``tests/fakes.py``), and a route can be tested over those fakes as well as over the real database, because a
test builds its own ``Services`` and hands it to ``create_app``. The price is that this module imports every layer,
which no other module may do; ``tests/test_architecture.py`` checks the four layer folders and leaves this file
(and ``__main__.py``, which runs it) out on purpose.

**The backups need both the settings and the engine.** ``PgBackupRunner`` starts ``pg_dump`` and ``pg_restore``, which are
told where the database is from the settings (host, port, user, name and password), and reads the server's lock through the
engine. ``Backups`` is handed the folder the files go to (``settings.backups_dir``) and the clock, and nothing else: it
never learns that the copies are made by ``pg_dump``.

**A function is handed over too.** ``Exports`` needs the function that makes the COCO document from a snapshot, and
that function needs ``pycocotools``, which the application layer may not import. So the composition root passes it in,
``infrastructure.coco.build_coco``, with the reader and the store (``application/export.py`` says why).

**One adapter of each kind, shared.** The use cases share the adapters, and every request uses them at once,
from the threads that FastAPI runs the routes in. That is safe because no adapter keeps anything of a request: the
data folder and the display images hold only folder paths (and write each display picture atomically), the units
of work and the queries borrow a connection from the engine's pool for each piece of work (the pool is made for
threads), and the codec and the clock hold nothing. Making the objects connects to nothing either: the engine
opens its first connection when a use case first asks for one.

**How it is used.** ``__main__.py`` first gets the database ready with ``prepare_database``, which makes the engine,
waits for PostgreSQL and runs the migration, and then builds everything in two lines; the tests do the same over the
test database (``tests/conftest.py``), which their fixtures have made ready already::

    engine = prepare_database(settings)
    services = build_services(settings, engine)
    app = build_app(settings, services, read_secret(engine))     # the secret that signs the session cookies
"""

from fastapi import FastAPI
from sqlalchemy import Engine

from annotator.application.annotating import Annotating
from annotator.application.backups import Backups
from annotator.application.export import Exports
from annotator.application.labels import LabelService
from annotator.application.projects import ProjectSetup
from annotator.application.services import Services
from annotator.application.work import ImageWork
from annotator.infrastructure.clock import SystemClock
from annotator.infrastructure.coco import FileExportStore, SqlExportReader, build_coco
from annotator.infrastructure.data_folder import LocalDataFolder
from annotator.infrastructure.database import database_answers, database_url, make_engine, wait_for_database
from annotator.infrastructure.display_images import CachedDisplayImages
from annotator.infrastructure.migrate import upgrade
from annotator.infrastructure.pg_backup import PgBackupRunner
from annotator.infrastructure.png_codec import PngMaskCodec
from annotator.infrastructure.queries import SqlQueries
from annotator.infrastructure.unit_of_work import unit_of_work_factory
from annotator.interfaces.web import admin_api, expert_api
from annotator.interfaces.web.app import create_app
from annotator.settings import Settings


def prepare_database(settings: Settings) -> Engine:
    """The engine of the database that ``settings`` name, once PostgreSQL answers and the tables are there.

    This is steps 2 and 3 of the start-up (see ``__main__.py``). It makes the engine (``make_engine``), which
    connects to nothing yet. Then it waits for PostgreSQL to answer (``wait_for_database``): when the stack starts,
    the database may need a few seconds more than the program, so it tries once a second for up to 30 seconds, and
    then raises ``DatabaseUnavailable``, whose message says where it looked. Last, it brings the tables to the
    latest migration (``upgrade``, which is ``alembic upgrade head``): the first time, that builds every table and
    the key that signs the session cookies; after that, it does nothing.
    """
    engine = make_engine(database_url(settings))
    wait_for_database(engine)
    upgrade(engine)
    return engine


def build_services(settings: Settings, engine: Engine) -> Services:
    """The use cases of the program, over PostgreSQL (``engine``) and the folders that ``settings`` names.

    Each use case is given what its constructor asks for, and nothing more: the admin's ``ProjectSetup`` does not
    need the display images, and only ``Annotating`` decodes masks; ``Exports`` has its own reader and store and the
    function that builds the document, and ``Backups`` its runner and the folder of the backups (see the module
    docstring). ``is_healthy`` is the question the health check asks (``GET /api/health``): whether the database
    answers right now. It is a function of the engine and not the engine itself, so that the web layer, which asks
    it, never learns that there is a database.
    """
    units = unit_of_work_factory(engine)         # a new unit of work, one transaction, at each call
    queries = SqlQueries(engine)
    data = LocalDataFolder(settings.data_root)
    display = CachedDisplayImages(settings.data_root, settings.cache_dir)
    codec = PngMaskCodec()
    clock = SystemClock()
    return Services(
        projects=ProjectSetup(units, queries, data, clock),
        labels=LabelService(units, queries, data, clock),
        work=ImageWork(units, queries, data, display, clock),
        annotating=Annotating(units, queries, data, codec, clock),
        is_healthy=lambda: database_answers(engine),
        exports=Exports(SqlExportReader(engine), FileExportStore(settings.exports_dir), clock, build_coco),
        backups=Backups(PgBackupRunner(settings, engine), settings.backups_dir, clock),
    )


def build_app(settings: Settings, services: Services, secret: bytes) -> FastAPI:
    """The web app over ``services``: the expert's and the admin's routes, the logins, the health check and the
    page's files.

    The passcodes come from ``settings`` (the expert's and the admin's). ``secret`` signs the session cookies; it is
    kept in the database (``annotator.infrastructure.secrets.read_secret`` reads it), so that a restart of the
    server logs nobody out. The routers are the expert's API (``interfaces/web/expert_api.py``, which the iPad calls)
    and the admin's (``interfaces/web/admin_api.py``, which the admin screen at ``/admin/`` calls).
    """
    return create_app(services, passcode=settings.passcode, admin_passcode=settings.admin_passcode,
                      secret=secret, routers=[expert_api.router, admin_api.router])

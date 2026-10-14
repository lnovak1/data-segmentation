"""Shared scaffolding of the persistence tests: the tiny project in PostgreSQL, and a statement counter.

The tests of the repositories, the unit of work and the queries (``test_infrastructure_repositories.py``,
``test_infrastructure_unit_of_work.py`` and ``test_infrastructure_queries.py``) build their data the
way the program does: through the repositories, inside units of work, starting from the same small
project. That project is written once, here, so that the three files cannot drift apart.

What is here::

    TINY_QUEUE_ORDER, SPLITS     the tiny project's queue order and queue file (``annotator.devdata``)
    seed_tiny(uow)               add the project "tiny": three 300 x 200 images and their three boxes
                                 (``seed_tiny(uow, "twin")``: the same project under another name)
    seed_plain(uow)              add the project "plain": the same images, no boxes and no queue file
    add_labels(uow, project, *names)   create labels in a project's catalogue, and save it
    count_statements(engine)     the SQL statements an engine sends while a ``with`` block runs
    engine_in_time_zone(url, tz)       an engine whose connections give times in another time zone
    unit_of_work, queries        pytest fixtures: the factory of units of work, and the read queries,
                                 both on the test database (``db``: every table emptied first)

The images have no files: the database keeps their names and their sizes, which is all these tests
need. The image keys, the file names, the boxes and the moments (``NOW``, ``at(seconds)``) are the
ones the domain tests use, from ``domain_support.py``.

A test module that wants the fixtures imports them, and pytest finds them by their names there::

    from persistence_support import queries, unit_of_work  # noqa: F401  (pytest fixtures)
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest
from sqlalchemy import Engine, create_engine, event

from annotator.application.ports import NewBox, NewImage
from annotator.domain.labels import Label
from annotator.domain.projects import Project
from annotator.domain.queue import assign_positions
from annotator.infrastructure.queries import SqlQueries
from annotator.infrastructure.unit_of_work import SqlUnitOfWork, unit_of_work_factory

from domain_support import BOXES, FILES, NOW

# The real queue order of CariesXrays. The queue file of the tiny project has no "val" group, on
# purpose: a group named in the order and missing from the file simply has no images.
TINY_QUEUE_ORDER = ("test_expert_priority", "test", "val", "train")
SPLITS = {"test_expert_priority": ["img_c"], "test": ["img_c", "img_a"], "train": ["img_b"]}

WIDTH, HEIGHT = 300, 200          # every image of the tiny project, given as numbers: there are no files


def seed_tiny(uow: SqlUnitOfWork, name: str = "tiny") -> Project:
    """Add the project ``tiny`` to the open unit of work and return it, numbered. Nothing is committed.

    Its images are those of ``annotator.devdata``: ``img_a.png``, ``img_b.png`` and ``img_c.jpg``,
    300 x 200 each, queued img_c first, then img_a, then img_b. Its boxes (x0, y0, x1, y1, the far
    edges not included) are ``img_a_b00`` (50, 50, 100, 100) and ``img_a_b01`` (150, 50, 200, 100)
    on img_a, none on img_b, and ``img_c_b00`` (10, 10, 40, 40) on img_c.

    With another ``name`` it adds the same project under that name, its folder and files named after it
    (``twin/images``, ``twin/boxes.json``...): a project made from a copy of the same dataset, whose box ids
    are the very ids of ``tiny``'s boxes.
    """
    project = uow.projects.add(Project.new(
        name, f"{name}/images", f"{name}/boxes.json", f"{name}/splits.json", TINY_QUEUE_ORDER, SPLITS, NOW))
    _add_the_images(uow, project)
    # A box's position is its place in the boxes file, which lists img_a's boxes, then img_c's.
    in_file_order = [(key, box) for key in FILES for box in BOXES[key]]
    uow.images.add_boxes(project.project_id, [
        NewBox(box.box_id, key, box.bbox, position) for position, (key, box) in enumerate(in_file_order)])
    return project


def seed_plain(uow: SqlUnitOfWork) -> Project:
    """Add the project ``plain`` and return it: the same three images, no boxes and no queue file."""
    project = uow.projects.add(Project.new("plain", "plain/images", None, None, (), {}, NOW))
    _add_the_images(uow, project)
    return project


def _add_the_images(uow: SqlUnitOfWork, project: Project) -> None:
    """Register the three images of the tiny dataset in ``project``, placed by its queue."""
    positions = assign_positions(FILES, project.queue_groups, project.queue_order)
    uow.images.add_images(project.project_id, [
        NewImage(key, file_name, WIDTH, HEIGHT, positions[key]) for key, file_name in FILES.items()])


def add_labels(uow: SqlUnitOfWork, project: Project, *names: str, now=NOW) -> list[Label]:
    """Create labels with these names in the project's catalogue, save it, and return the labels.

    They are made by "pai" at ``now``, and numbered in the order given (1, 2, ... in a new project).
    ``force=True`` skips the near-match question: these are test names, not typos.
    """
    catalog = uow.labels.get(project.project_id)
    labels = [catalog.create(name, "pai", now, force=True) for name in names]
    uow.labels.save(catalog)
    return labels


@contextmanager
def count_statements(engine: Engine) -> Iterator[list[str]]:
    """Note every SQL statement that ``engine`` sends to the server while the block runs.

    It gives a list that fills up as the block runs: one entry per call to the driver, so a bulk
    statement sent with ``executemany`` counts once, however many rows it carries.
    ``before_cursor_execute`` is SQLAlchemy's event for "a statement is about to be sent".
    """
    statements: list[str] = []

    def note(connection, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", note)
    try:
        yield statements
    finally:
        event.remove(engine, "before_cursor_execute", note)


@contextmanager
def engine_in_time_zone(database_url: str, time_zone: str) -> Iterator[Engine]:
    """An engine on the test database whose connections are set to another time zone.

    PostgreSQL gives a ``timestamptz`` back in the time zone of the connection (its ``TimeZone``
    setting), and psycopg keeps that zone in the ``datetime`` it makes. The test server's is UTC;
    this engine's is not, so a test can check that the times still come out in UTC.
    """
    engine = create_engine(database_url, connect_args={"options": f"-c timezone={time_zone}"})
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def unit_of_work(db: Engine) -> Callable[[], SqlUnitOfWork]:
    """The factory of units of work on the emptied test database: ``with unit_of_work() as uow: ...``."""
    return unit_of_work_factory(db)


@pytest.fixture
def queries(db: Engine) -> SqlQueries:
    """The read queries, on the emptied test database."""
    return SqlQueries(db)

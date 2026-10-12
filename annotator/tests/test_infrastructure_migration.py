"""Tests for the PostgreSQL schema: the ORM models, the single Alembic migration and the secret.

The schema is written twice: as Python classes (``infrastructure/orm.py``) and as the one
migration that builds it (``infrastructure/migrations/versions/0001_initial.py``). A migration is
the only thing that ever creates the tables of the real database, so these tests check that the
two descriptions agree, and that the rules the schema promises are really enforced by PostgreSQL:
a bad row is refused by the database itself, whatever the program above it does.

They need the test database (``ANNOTATOR_TEST_DATABASE_URL``, see ``tests/conftest.py``):

* ``engine`` is a database that the fixtures migrated once for the whole run;
* ``db`` is that same engine with every table emptied (the secret is kept);
* ``empty_engine`` is an empty database of the test's own, so a test can run the migration itself.
"""

from datetime import datetime, timezone

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import delete, insert, inspect, select
from sqlalchemy.exc import IntegrityError

from annotator.infrastructure.database import make_engine
from annotator.infrastructure.migrate import revisions, upgrade
from annotator.infrastructure.orm import (
    DATA_TABLES,
    AnnotationRow,
    Base,
    ImageRow,
    LabelCatalogRow,
    LabelRow,
    MaskRow,
    ProjectRow,
)
from annotator.infrastructure.secrets import read_secret

NOW = datetime(2026, 10, 12, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def empty_engine(empty_database_url):
    """An engine on a database with no tables at all, nothing migrated yet."""
    engine = make_engine(empty_database_url)
    yield engine
    engine.dispose()


# --------------------------------------------------------------------------- rows to insert
# The smallest rows the schema accepts. Each helper gives a column only what it must have, so a
# test that leaves a column out is leaving it out on purpose, and the database fills it in.


def add_project(connection, name: str = "Caries") -> int:
    return connection.execute(
        insert(ProjectRow).values(name=name, name_key=name.lower(), images_dir="images", created_at=NOW)
        .returning(ProjectRow.project_id)).scalar_one()


def add_label(connection, project_id: int, label_id: int) -> None:
    connection.execute(insert(LabelRow).values(
        project_id=project_id, label_id=label_id, name=f"label {label_id}", norm_name=f"label {label_id}",
        color="#e6194b", created_at=NOW))


def add_image(connection, project_id: int, image_key: str = "000001", **more) -> int:
    return connection.execute(
        insert(ImageRow).values(project_id=project_id, image_key=image_key, file_name=f"{image_key}.png",
                                width=300, height=200, queue_group="train", queue_rank=0, **more)
        .returning(ImageRow.image_id)).scalar_one()


def add_mask(connection, project_id: int) -> int:
    return connection.execute(
        insert(MaskRow).values(project_id=project_id, png=b"png bytes", x0=0, y0=0, x1=10, y1=10, area=100,
                               created_at=NOW).returning(MaskRow.mask_id)).scalar_one()


def add_annotation(connection, project_id: int, image_id: int, label_id: int, mask_id: int,
                   client_uuid: str = "uuid-1") -> int:
    return connection.execute(
        insert(AnnotationRow).values(project_id=project_id, image_id=image_id, label_id=label_id,
                                     client_uuid=client_uuid, mask_id=mask_id, created_at=NOW, updated_at=NOW,
                                     version=1).returning(AnnotationRow.annotation_id)).scalar_one()


def broken_constraint(engine, work) -> str:
    """Run ``work(connection)`` in a transaction of its own; return the name of the constraint it breaks.

    The name is checked, not just the error: a row refused for some other reason (a column left
    out, say) would raise ``IntegrityError`` too, and the test would pass without showing that
    the rule it is about holds.
    """
    with pytest.raises(IntegrityError) as error:
        with engine.begin() as connection:
            work(connection)
    return error.value.orig.diag.constraint_name


# --------------------------------------------------------------------------- the migration


def test_upgrade_creates_every_table(empty_engine):
    upgrade(empty_engine)

    assert set(inspect(empty_engine).get_table_names()) == set(DATA_TABLES) | {"app_secrets", "alembic_version"}


def test_there_is_exactly_one_migration():
    assert revisions() == ["0001_initial"]


def test_upgrading_twice_changes_nothing(engine):
    # The server runs `upgrade` every time it starts; the second run must find nothing to do,
    # and above all must not seed a new secret, which would sign every expert out.
    secret = read_secret(engine)

    upgrade(engine)

    assert read_secret(engine) == secret


def test_the_session_secret_is_seeded_with_32_random_bytes(db, empty_engine):
    upgrade(empty_engine)

    assert len(read_secret(db)) == 32
    assert read_secret(db) != read_secret(empty_engine)     # two fresh databases, two secrets


def test_an_unknown_secret_is_an_error_not_an_empty_value(engine):
    with pytest.raises(LookupError, match="nothing"):
        read_secret(engine, "nothing")


# --------------------------------------------------------------------------- models and migration agree


def test_the_models_and_the_migration_describe_the_same_schema(engine):
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []


def reflect(engine) -> dict[str, dict]:
    """Everything the database says about the tables of the models, in a form two databases can be compared in."""
    inspector = inspect(engine)
    return {
        table: {
            "columns": [(c["name"], str(c["type"]), c["nullable"], c["default"], c.get("identity"))
                        for c in inspector.get_columns(table)],
            "primary_key": inspector.get_pk_constraint(table),
            "foreign_keys": sorted(inspector.get_foreign_keys(table), key=lambda fk: fk["name"]),
            "unique": sorted(inspector.get_unique_constraints(table), key=lambda uq: uq["name"]),
            "checks": sorted(inspector.get_check_constraints(table), key=lambda ck: ck["name"]),
        }
        for table in Base.metadata.tables
    }


def test_the_migrated_database_is_identical_to_one_built_from_the_models(engine, empty_engine):
    # compare_metadata cannot see CHECK constraints, and by default it ignores the DEFAULTs of the
    # columns. So build a second database straight from the models (create_all) and compare what
    # PostgreSQL reports for both: columns and their defaults, keys, and every CHECK expression.
    Base.metadata.create_all(empty_engine)

    migrated, from_models = reflect(engine), reflect(empty_engine)

    for table in migrated:
        assert migrated[table] == from_models[table], table


def test_the_cascades_are_the_designed_ones(engine):
    # Deleting a project removes everything it owns, and deleting an annotation removes its
    # versions and links. Nothing else cascades: a label that is in use must not vanish.
    inspector = inspect(engine)
    cascading = {(table, tuple(fk["constrained_columns"]), fk["referred_table"])
                 for table in DATA_TABLES
                 for fk in inspector.get_foreign_keys(table)
                 if fk["options"].get("ondelete") == "CASCADE"}

    assert cascading == {
        ("label_catalogs", ("project_id",), "projects"),
        ("labels", ("project_id",), "projects"),
        ("images", ("project_id",), "projects"),
        ("reference_boxes", ("project_id",), "projects"),
        ("box_decisions", ("project_id",), "projects"),
        ("masks", ("project_id",), "projects"),
        ("annotations", ("project_id",), "projects"),
        ("box_links", ("project_id",), "projects"),
        ("annotation_versions", ("annotation_id",), "annotations"),
        ("box_links", ("annotation_id",), "annotations"),
    }


# --------------------------------------------------------------------------- rules PostgreSQL enforces


def test_the_constraints_hold(db):
    with db.begin() as connection:
        caries = add_project(connection, "Caries")
        other = add_project(connection, "Other")
        add_label(connection, caries, 1)
        add_label(connection, other, 2)                 # label 2 exists, but only in "Other"
        image = add_image(connection, caries)
        mask = add_mask(connection, caries)
        add_annotation(connection, caries, image, 1, mask)           # a good annotation, as a control

    # Label numbers run from 1 to 254: they are also the pixel values of the exported masks.
    assert broken_constraint(db, lambda c: add_label(c, caries, 255)) == "ck_labels_label_id"
    # An image has one of four statuses.
    assert broken_constraint(db, lambda c: add_image(c, caries, "000002", status="bogus")) == "ck_images_status"
    # Project names are unique ignoring case: "Caries" and "caries" have the same name_key.
    assert broken_constraint(db, lambda c: add_project(c, "caries")) == "uq_projects_name_key"
    # An annotation can only use a label of its own project.
    assert broken_constraint(db, lambda c: add_annotation(c, caries, image, 2, mask, "uuid-2")) \
        == "annotations_project_id_label_id_fkey"


def test_a_label_that_an_annotation_uses_cannot_be_deleted(db):
    with db.begin() as connection:
        project = add_project(connection)
        add_label(connection, project, 1)
        add_annotation(connection, project, add_image(connection, project), 1, add_mask(connection, project))

    def delete_the_labels(connection):
        connection.execute(delete(LabelRow).where(LabelRow.project_id == project))

    assert broken_constraint(db, delete_the_labels) == "annotations_project_id_label_id_fkey"


def test_the_database_fills_in_the_defaults(db):
    with db.begin() as connection:
        project = add_project(connection)
        connection.execute(insert(LabelCatalogRow).values(project_id=project))
        add_label(connection, project, 1)
        image = add_image(connection, project)
        add_annotation(connection, project, image, 1, add_mask(connection, project))

    with db.connect() as connection:
        project_row = connection.execute(select(ProjectRow)).one()
        catalog_row = connection.execute(select(LabelCatalogRow)).one()
        label_row = connection.execute(select(LabelRow)).one()
        image_row = connection.execute(select(ImageRow)).one()
        annotation_row = connection.execute(select(AnnotationRow)).one()

    assert (project_row.queue_order, project_row.queue_groups, project_row.archived) == ([], {}, False)
    assert (project_row.boxes_file, project_row.queue_file) == (None, None)
    assert catalog_row.labels_created == 0
    assert (label_row.renamed_from, label_row.created_by) == ([], None)
    assert (image_row.status, image_row.active_seconds, image_row.file_missing) == ("todo", 0, False)
    assert (image_row.annotator, image_row.opened_at, image_row.done_at, image_row.skipped_at) == (None,) * 4
    assert (annotation_row.unsure, annotation_row.deleted, annotation_row.links_manual) == (False, False, False)
    assert (annotation_row.active_seconds, annotation_row.stroke_count) == (0, 0)
    assert (annotation_row.annotator, annotation_row.source) == (None, None)

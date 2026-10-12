"""Building the database: the one Alembic migration, run from inside the program.

Alembic is the tool that builds the tables of a database and, over time, changes them. It keeps
a list of *migrations*, small scripts that each move the database one step forward, and a table
in the database (``alembic_version``) that says which step it is at. ``upgrade head`` runs every
step that has not been run yet, and nothing if there is none.

This project has exactly one migration, ``0001_initial``, which creates every table and seeds the
session secret. There is no data to carry over from the first version of the annotator and no
later change to the tables planned, so one step is all there is. That is also why the test of
the migration only has to check that it builds an empty database, and that it builds the same
tables as the classes of ``orm.py`` describe.

``upgrade`` runs on every start of the server (step 3 of ``python -m annotator serve``), so it
must be safe to run again: on a database that is already at ``0001_initial`` it does nothing, and
in particular it does not seed a second secret.

How Alembic is driven
---------------------

Alembic is usually run from a shell with the command ``alembic`` and an ``alembic.ini`` file. Here
it is run from Python. ``upgrade`` builds the configuration in code (``Config()`` with no file),
points ``script_location`` at the ``migrations`` folder beside this file, and hands over the
connection to use through ``config.attributes["connection"]``. ``migrations/env.py`` picks it up.
Using the program's own connection means that the migration runs in the one transaction: if a
step fails halfway, PostgreSQL (whose DDL is transactional) undoes it, and the database is left
as it was, not half built.
"""

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Connection, Engine

# The name, in ``app_secrets``, of the key that signs the session cookies. The migration seeds a
# row with this name ("session" is written out there too: a migration does not import the program).
SESSION_SECRET = "session"

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _config(connection: Connection | None = None) -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    if connection is not None:
        config.attributes["connection"] = connection
    return config


def upgrade(engine: Engine) -> None:
    """Bring the database of ``engine`` to the latest migration (``alembic upgrade head``)."""
    with engine.begin() as connection:
        command.upgrade(_config(connection), "head")


def revisions() -> list[str]:
    """The ids of the migrations, oldest first. There is one: ``["0001_initial"]``."""
    scripts = ScriptDirectory.from_config(_config())
    return [revision.revision for revision in reversed(list(scripts.walk_revisions()))]

"""Alembic's environment: how a migration gets hold of the database.

Alembic runs this file every time it is asked to do something (see ``annotator.infrastructure.migrate``).
The env.py that ``alembic init`` writes builds its own engine from an ``alembic.ini`` file. This
program has no such file and no need of one: ``migrate.upgrade`` hands over the connection it has
already opened, through ``config.attributes["connection"]``, and this file uses it.

There is no "offline" mode (writing the SQL out instead of running it) and no ``target_metadata``,
which only ``alembic revision --autogenerate`` needs: the one migration is written by hand, and a
test compares it with the models.
"""

from alembic import context

connection = context.config.attributes.get("connection")
if connection is None:
    raise RuntimeError("the migrations are run through annotator.infrastructure.migrate.upgrade(engine)")

context.configure(connection=connection)

with context.begin_transaction():
    context.run_migrations()

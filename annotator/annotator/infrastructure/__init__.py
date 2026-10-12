"""Infrastructure: the code that touches the outside world.

The program is built in layers, and this is the one that knows PostgreSQL exists. The layers
above it (the rules of annotation, and the use cases that apply them) ask for what they need in
their own words, "save this annotation", and never mention a table, a connection or a SQL
statement. This layer answers those requests with real tools: SQLAlchemy and psycopg for the
database, Alembic for building it, and (in later steps) Pillow for pictures, pycocotools for the
export and ``pg_dump`` for backups.

What is here so far::

    database.py    the database address, the engine, and waiting for the server to be ready
    orm.py         the tables, as Python classes (SQLAlchemy)
    migrate.py     builds the tables by running the one Alembic migration
    migrations/    that migration: env.py, the template, and versions/0001_initial.py
    secrets.py     reads the secret that signs the session cookies

Nothing in this layer reads the environment: the settings arrive as arguments (see
``annotator.settings``), so the same code runs against the real database and the test one.
"""

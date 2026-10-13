"""Infrastructure: the code that touches the outside world.

The program is built in layers, and this is the one that knows PostgreSQL exists. The layers
above it (the rules of annotation, and the use cases that apply them) ask for what they need in
their own words, "save this annotation", and never mention a table, a connection or a SQL
statement. This layer answers those requests with real tools: SQLAlchemy and psycopg for the
database, Alembic for building it, Pillow for pictures, pycocotools for the export and ``pg_dump``
and ``pg_restore`` for backups. It implements the ports of ``application/ports.py``: the
application says what it needs, and this layer is one way of providing it.

What is here so far::

    database.py      the database address, the engine, and waiting for the server to be ready
    orm.py           the tables, as Python classes (SQLAlchemy)
    migrate.py       builds the tables by running the one Alembic migration
    migrations/      that migration: env.py, the template, and versions/0001_initial.py
    secrets.py       reads the secret that signs the session cookies
    png_codec.py     masks as PNG pictures: the iPad's uploads, and the 1-bit PNGs that are kept
    display_images.py
                     the pictures the iPad draws on: the X-rays as PNGs, shrunk if need be, kept in a cache
    mappers.py       the translation between rows and domain objects, one kind of row at a time
    repositories.py  the aggregates (projects, label catalogues, image tasks), kept in PostgreSQL
    unit_of_work.py  one transaction per use case, and the lock that makes writes to a project
                     take turns
    queries.py       the read-only lists and counts that the screens show
    data_folder.py   the data root on the disk: lists it, scans the pictures of a folder, reads its JSON
                     files, and keeps every path inside the root (its fence, and its words about a picture
                     that cannot be used, are shared with display_images.py)
    coco.py          the COCO export: reads a project's work in one moment, turns it into the COCO document
                     (the masks as run lengths, with pycocotools), and keeps the files in exports/
    files.py         writing a file so that it appears whole, under a name nobody had: the one way the export
                     and the backups put a file in its folder
    pg_backup.py     the backups' tools: pg_dump and pg_restore, and the advisory lock that tells a restore
                     that a server is running
    clock.py         the real clock, in UTC

Nothing in this layer reads the environment: the settings arrive as arguments (see
``annotator.settings``), so the same code runs against the real database and the test one.
"""

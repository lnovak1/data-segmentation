"""Talking to PostgreSQL: the address, the engine, and waiting for the server to be ready.

Everything the program reads or writes goes through one SQLAlchemy *engine*, made here. The engine
keeps a small pool of open connections and lends one to each piece of work, because opening a
connection to PostgreSQL costs more than most of the queries this program makes.

The address
-----------

``database_url`` builds the address from the settings, piece by piece, with ``URL.create``. It
does not paste a string such as ``postgresql://user:password@host/name`` together, because a
password like ``p@ss/w:rd#`` would break that string: ``@``, ``/``, ``:`` and ``#`` all mean
something inside a URL. ``URL.create`` keeps the pieces apart and escapes them when the URL has
to be written out as text. The driver is psycopg 3, named ``postgresql+psycopg``.

The engine
----------

``make_engine`` turns on ``pool_pre_ping``: before it lends a pooled connection, the pool sends a
tiny query to check that it still works, and replaces it if not. Without that, the first request
after the database container restarts (or after the network drops the connection) would fail on
a dead connection even though the database is back. ``connect_timeout`` makes an attempt that gets
no answer at all, a wrong address or a firewall, give up after a few seconds instead of after the
operating system's default of minutes.

Waiting for the server
----------------------

When the stack starts, the annotator may be ready a few seconds before PostgreSQL accepts
connections. ``wait_for_database`` retries once a second and raises ``DatabaseUnavailable`` when
the time is up, and ``database_answers`` is the quick yes-or-no question that the health check asks.
"""

import time
from collections.abc import Callable

from sqlalchemy import URL, Engine, create_engine, text
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from annotator.settings import Settings

DRIVER = "postgresql+psycopg"      # PostgreSQL, through psycopg 3
CONNECT_TIMEOUT = 5                # seconds an attempt to connect may take
RETRY_EVERY = 1.0                  # seconds between two attempts while waiting for the server


class DatabaseUnavailable(Exception):
    """PostgreSQL did not answer in the time we were willing to wait. The message says where we looked."""


def database_url(settings: Settings) -> URL:
    """The address of the database in ``settings``, with the password safely inside it.

    Careful when writing the URL out: ``str(url)`` hides the password (``***``), which is right
    for logs. To get text that can be used to connect, ask for
    ``url.render_as_string(hide_password=False)``. Passing the ``URL`` itself to ``make_engine``
    needs neither.
    """
    return URL.create(DRIVER, username=settings.db_user, password=settings.db_password,
                      host=settings.db_host, port=settings.db_port, database=settings.db_name)


def make_engine(url: URL | str) -> Engine:
    """The engine for ``url``: a pool of connections that checks each one before lending it."""
    return create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": CONNECT_TIMEOUT})


def _ask(engine: Engine) -> None:
    """Run the smallest possible query. It raises if the server cannot be reached or does not answer."""
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def database_answers(engine: Engine) -> bool:
    """Whether the database answers a query right now (it never raises)."""
    try:
        _ask(engine)
    except SQLAlchemyError:
        return False
    return True


def wait_for_database(engine: Engine, timeout: float = 30.0, sleep: Callable[[float], None] = time.sleep) -> None:
    """Return as soon as the database answers; raise ``DatabaseUnavailable`` once ``timeout`` seconds have passed.

    It tries, sleeps a second, and tries again. ``sleep`` is a parameter so that a test can pass a
    function that only notes the pause down and the test does not really wait.

    The time that has passed is the larger of two measures: the pauses added up, and the clock.
    The pauses alone would let a slow attempt (up to ``CONNECT_TIMEOUT`` seconds each) stretch the
    wait far past ``timeout``; the clock alone would never move when ``sleep`` is a test's stand-in,
    and the loop would not end.
    """
    started = time.monotonic()
    slept = 0.0
    while True:
        try:
            _ask(engine)
            return
        except OperationalError as error:
            if max(slept, time.monotonic() - started) >= timeout:
                raise DatabaseUnavailable(_unavailable_message(engine, timeout, error)) from error
        sleep(RETRY_EVERY)
        slept += RETRY_EVERY


def _unavailable_message(engine: Engine, timeout: float, error: OperationalError) -> str:
    """One line for a person: where we looked, how long, and the first line of what the driver said.

    The URL's password is not in it. (The driver's own message does not carry it either.)
    """
    url = engine.url
    where = f"{url.host}:{url.port}" if url.port else str(url.host)
    reason = (str(error.orig if error.orig is not None else error).strip().splitlines() or ["no details"])[0]
    return f"the database at {where} did not answer within {timeout:g} seconds ({reason})"

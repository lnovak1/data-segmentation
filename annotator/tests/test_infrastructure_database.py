"""Tests for ``annotator.infrastructure.database``: the engine, and waiting for PostgreSQL.

When the stack starts, the annotator may come up a moment before the database accepts
connections, and later the database container may restart while the annotator keeps running.
These tests check how the program copes: it waits for the server at start (``wait_for_database``),
it can ask whether the server answers (``database_answers``, used by the health check), and its
connection pool replaces a connection the server has dropped.

The tests that need no server use a port where nothing listens. Time never really passes in
them: ``wait_for_database`` takes the function that sleeps as an argument, and these tests hand
it one that only writes down how long it was asked to sleep.
"""

import socket

import psycopg
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from annotator.infrastructure.database import DatabaseUnavailable, database_answers, make_engine, wait_for_database


def engine_for_a_port_nobody_listens_on(password: str = "pw"):
    """An engine for a port of this computer that is closed (it was free a moment ago)."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return make_engine(f"postgresql+psycopg://someone:{password}@127.0.0.1:{port}/nowhere"), port


# --------------------------------------------------------------------------- database_answers


def test_database_answers_is_true_when_the_server_answers(engine):
    assert database_answers(engine) is True


def test_database_answers_is_false_when_nobody_listens():
    engine, _ = engine_for_a_port_nobody_listens_on()

    assert database_answers(engine) is False


# --------------------------------------------------------------------------- wait_for_database


def test_wait_for_database_returns_at_once_when_the_server_answers(engine):
    sleeps: list[float] = []

    wait_for_database(engine, sleep=sleeps.append)

    assert sleeps == []


def test_wait_for_database_tries_again_until_the_server_answers(database_url):
    # An engine that is refused twice ("the database system is starting up") and then connects.
    real = make_url(database_url)
    attempts: list[int] = []

    def connect():
        attempts.append(1)
        if len(attempts) <= 2:
            raise psycopg.OperationalError("the database system is starting up")
        return psycopg.connect(host=real.host, port=real.port, dbname=real.database,
                               user=real.username, password=real.password)

    starting = create_engine("postgresql+psycopg://", creator=connect)
    sleeps: list[float] = []

    wait_for_database(starting, sleep=sleeps.append)

    assert len(attempts) == 3
    assert len(sleeps) == 2         # it slept between the attempts, not after the one that worked
    starting.dispose()


def test_wait_for_database_gives_up_once_the_timeout_has_passed():
    engine, port = engine_for_a_port_nobody_listens_on(password="hunter2")
    sleeps: list[float] = []

    with pytest.raises(DatabaseUnavailable) as error:
        wait_for_database(engine, timeout=3, sleep=sleeps.append)

    assert sum(sleeps) >= 3
    assert f"127.0.0.1:{port}" in str(error.value)      # says where it looked
    assert "hunter2" not in str(error.value)            # but never the password
    assert error.value.__cause__ is not None            # and keeps the driver's own error


def test_wait_for_database_with_no_time_to_spare_tries_once():
    engine, _ = engine_for_a_port_nobody_listens_on()
    sleeps: list[float] = []

    with pytest.raises(DatabaseUnavailable):
        wait_for_database(engine, timeout=0, sleep=sleeps.append)

    assert sleeps == []


# --------------------------------------------------------------------------- make_engine


def test_a_connection_the_server_dropped_is_replaced_instead_of_failing_the_next_request(database_url):
    # What happens when the database container restarts under a running annotator: the pooled
    # connections are dead. pool_pre_ping makes the pool test a connection before it hands it out.
    engine = make_engine(database_url)
    with engine.connect() as connection:
        pid = connection.execute(text("SELECT pg_backend_pid()")).scalar_one()    # now idle in the pool

    other = make_engine(database_url)
    with other.connect() as connection:
        connection.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": pid})
    other.dispose()

    with engine.connect() as connection:
        assert connection.execute(text("SELECT 1")).scalar_one() == 1
        assert connection.execute(text("SELECT pg_backend_pid()")).scalar_one() != pid
    engine.dispose()

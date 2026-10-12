"""Tests for annotator.infrastructure.unit_of_work: one transaction per use case, and the project lock.

A unit of work is one transaction: what is done inside its ``with`` block is kept only if
``commit()`` is called, and undone otherwise. The project lock (``lock_project``, a
``SELECT ... FOR UPDATE`` on the project's row) makes two writes to one project run one after the
other, so the second sees what the first did; writes to two projects do not wait for each other.
These tests check both, the lock with real threads, each with its own unit of work and its own
connection, as two requests of the server would have.

v1 got the same guarantee from SQLite's ``BEGIN IMMEDIATE``, and ``test_labels.py`` had the test
that shows why it matters: ``two_requests_cannot_both_create_the_same_label``, here
``test_two_simultaneous_creates_of_the_same_label_give_one_label``.

The timings are generous on purpose: a lock that is held for 0.3 seconds must make the other
request wait at least 0.25 seconds, and one that is not shared must not make it wait at all.
"""

import threading
import time

import pytest
from sqlalchemy import select
from sqlalchemy.exc import InvalidRequestError

from annotator.domain.errors import LabelExists, UnknownProject
from annotator.domain.labels import Label
from annotator.infrastructure.orm import ProjectRow

from domain_support import NOW
from persistence_support import seed_plain, seed_tiny, unit_of_work  # noqa: F401  (a pytest fixture)


def committed_project_names(engine):
    """The names of the projects as another connection sees them: only what is committed."""
    with engine.connect() as connection:
        return connection.execute(select(ProjectRow.name).order_by(ProjectRow.name)).scalars().all()


def run_together(*jobs, timeout=10.0):
    """Run each job in a thread of its own, wait for all of them, and say how each one ended.

    Returns one ``("returned", value)`` or ``("raised", error)`` per job, in the order given. A job
    that has not finished after ``timeout`` seconds fails the test: a lock that is never let go
    would otherwise hang the test run.
    """
    outcomes: list[tuple[str, object] | None] = [None] * len(jobs)

    def run(index, job):
        try:
            outcomes[index] = ("returned", job())
        except Exception as error:              # recorded here, looked at by the test
            outcomes[index] = ("raised", error)

    threads = [threading.Thread(target=run, args=(index, job), daemon=True) for index, job in enumerate(jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout)
    assert not any(thread.is_alive() for thread in threads), "a job is still running: is a lock held for ever?"
    return outcomes


def returned(outcome):
    """What a job returned; if it raised instead, the error is raised again, so that the test shows it."""
    kind, value = outcome
    if kind == "raised":
        raise value
    return value


# --------------------------------------------------------------------------- the transaction


def test_leaving_without_commit_rolls_back(db, unit_of_work):
    with unit_of_work() as uow:
        seed_tiny(uow)
        assert [p.name for p in uow.projects.list(include_archived=True)] == ["tiny"]   # seen inside
    assert committed_project_names(db) == []

    # What is done after a commit, and not committed in turn, is undone as well.
    with unit_of_work() as uow:
        seed_tiny(uow)
        uow.commit()
        seed_plain(uow)
    assert committed_project_names(db) == ["tiny"]


def test_an_exception_rolls_back(db, unit_of_work):
    with pytest.raises(RuntimeError, match="half way"):     # and the error is not swallowed
        with unit_of_work() as uow:
            seed_tiny(uow)
            raise RuntimeError("half way")
    assert committed_project_names(db) == []


def test_commit_makes_changes_visible(db, unit_of_work):
    with unit_of_work() as uow:
        seed_tiny(uow)
        assert committed_project_names(db) == []            # another connection sees nothing yet
        uow.commit()
        assert committed_project_names(db) == ["tiny"]      # at once, before the block ends
    with unit_of_work() as uow:
        assert uow.projects.get("tiny").name == "tiny"


def test_a_unit_of_work_cannot_be_used_once_it_has_ended(unit_of_work):
    # Its repositories would otherwise start a new transaction that nobody commits or ends.
    with unit_of_work() as uow:
        seed_tiny(uow)
        uow.commit()
    with pytest.raises(InvalidRequestError):
        uow.projects.get("tiny")


# --------------------------------------------------------------------------- the project lock


def test_lock_project_returns_the_project_and_knows_no_other(unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        uow.commit()
    with unit_of_work() as uow:
        assert uow.lock_project("tiny") == tiny
        with pytest.raises(UnknownProject):
            uow.lock_project("nope")


def test_the_lock_returns_the_project_as_it_is_now(unit_of_work):
    # A unit of work that looked at the project before taking the lock must not get that old copy
    # back from the lock: the lock is where a write learns what it is about to change.
    with unit_of_work() as uow:
        seed_tiny(uow)
        uow.commit()

    with unit_of_work() as first:
        assert first.projects.get("tiny").archived is False         # read, no lock yet
        with unit_of_work() as second:                              # meanwhile, another request
            project = second.lock_project("tiny")
            project.archive()
            second.projects.save(project)
            second.commit()
        assert first.lock_project("tiny").archived is True


def test_writes_to_one_project_wait_for_each_other(unit_of_work):
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        uow.commit()
    a_has_the_lock = threading.Event()
    moments = {}

    def writer_a():
        with unit_of_work() as uow:
            uow.lock_project("tiny")
            moments["a locked"] = time.monotonic()
            a_has_the_lock.set()
            time.sleep(0.3)
            catalog = uow.labels.get(tiny.project_id)
            catalog.create("Cárie", "pai", NOW)
            uow.labels.save(catalog)
            uow.commit()

    def writer_b():
        assert a_has_the_lock.wait(5)
        with unit_of_work() as uow:
            uow.lock_project("tiny")
            moments["b locked"] = time.monotonic()
            return [label.name for label in uow.labels.get(tiny.project_id).labels]

    outcome_a, outcome_b = run_together(writer_a, writer_b)

    returned(outcome_a)
    assert returned(outcome_b) == ["Cárie"]                   # B ran after A, and saw A's label
    assert moments["b locked"] - moments["a locked"] >= 0.25


def test_writes_to_two_projects_do_not_wait(unit_of_work):
    with unit_of_work() as uow:
        seed_tiny(uow)
        seed_plain(uow)
        uow.commit()
    a_has_the_lock = threading.Event()
    moments = {}

    def writer_a():
        with unit_of_work() as uow:
            uow.lock_project("tiny")
            moments["a locked"] = time.monotonic()
            a_has_the_lock.set()
            time.sleep(0.3)
            moments["a done"] = time.monotonic()
            uow.commit()

    def writer_b():
        assert a_has_the_lock.wait(5)
        with unit_of_work() as uow:
            uow.lock_project("plain")
            moments["b locked"] = time.monotonic()

    for outcome in run_together(writer_a, writer_b):
        returned(outcome)

    assert moments["b locked"] < moments["a done"]            # B had its lock while A held its own
    assert moments["b locked"] - moments["a locked"] < 0.25


def test_two_simultaneous_creates_of_the_same_label_give_one_label(unit_of_work):
    # v1: two_requests_cannot_both_create_the_same_label. Two requests ask for "Cárie" at the same
    # moment. If each looked at the labels before waiting for the other, both would find none, both
    # would create label 1, and the second would fail on the database's unique key, an error the
    # expert cannot make sense of. With the lock the second waits, then sees the label and is told
    # it exists.
    with unit_of_work() as uow:
        tiny = seed_tiny(uow)
        uow.commit()
    start = threading.Barrier(2)

    def create_carie():
        start.wait(5)
        with unit_of_work() as uow:
            uow.lock_project("tiny")
            catalog = uow.labels.get(tiny.project_id)
            label = catalog.create("Cárie", "pai", NOW)
            time.sleep(0.2)                     # hold the lock a moment: the other is surely waiting
            uow.labels.save(catalog)
            uow.commit()
            return label

    outcomes = run_together(create_carie, create_carie)

    created = [value for kind, value in outcomes if kind == "returned"]
    refused = [value for kind, value in outcomes if kind == "raised"]
    assert len(created) == 1 and isinstance(created[0], Label), outcomes
    assert len(refused) == 1 and isinstance(refused[0], LabelExists), outcomes
    assert refused[0].label.name == "Cárie"
    with unit_of_work() as uow:
        assert [label.name for label in uow.labels.get(tiny.project_id).labels] == ["Cárie"]

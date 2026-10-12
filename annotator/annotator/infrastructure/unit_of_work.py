"""The unit of work: one transaction per use case, and the lock that makes writes to a project take turns.

A use case that changes something does it inside one *unit of work*: a ``with`` block in which every
read and every write goes through one connection and one transaction, and which ends in one of two
ways::

    with uow() as work:
        project = work.lock_project("CariesXrays")      # 1. the project's lock, before anything else
        task = work.images.get(project.project_id, "000001", has_boxes=project.has_boxes)
        task.finish("pai", now)                          # 2. the rules, in the domain
        work.images.save(task)                           # 3. the writes
        work.commit()                                    # 4. all of them kept

If the block ends without ``commit()``, because the use case returned early or because an error was
raised in it, everything it wrote is rolled back, and the database is as if it had never run. So a
use case is never half done: saving an annotation writes a mask, the annotation, a history row and
its links, and a crash between two of them leaves none of them.

The transaction boundary
------------------------

The unit of work is where a transaction begins and ends, and the only place: the repositories never
commit. That is what lets one use case save several aggregates and have them kept together, or not
at all.

``commit()`` makes the changes visible to everybody at once, and lets the project's lock go. The
unit of work can still be used after it, but what is done afterwards is undone at the end unless
``commit()`` is called again. Once the ``with`` block has ended, the unit of work is closed for
good: a repository used after that raises, instead of quietly starting a transaction that nobody
would ever end.

The project lock
----------------

Two requests can reach the server at the same moment: two taps on Save, two iPads, a drawing and a
refresh. If both read a project's labels, both find no "Cárie" and both create one, and the second
fails on the database's unique rule with an error that means nothing to the expert. Hence the rule:
**every use case that writes locks its project first**, with ``lock_project(name)``, which reads the
project's row with ``SELECT ... FOR UPDATE``. PostgreSQL lets one transaction at a time hold that
lock on a row. A second transaction that asks for it waits until the first commits or rolls back,
and then reads the row, and everything after it, as the first one left it. So writes to one project
run one after the other, and each one sees the result of the one before.

This is the guarantee that v1 had from SQLite's ``BEGIN IMMEDIATE``, which took the write lock of
the project's database file before a write transaction read anything (v1 kept one SQLite file per
project). Now every project lives in one database, and the lock is one row of ``projects``: writes
to two different projects still do not wait for each other.

The lock must come first. A use case that reads the labels and only then takes the lock has decided
on what it read *before* waiting, and that may have changed while it waited. Reading without the
lock is right for what only shows things (``Queries``); it never waits, since in PostgreSQL a reader
does not wait for a writer.

Nothing unlocks the row by hand. The lock goes when the transaction ends, by ``commit()`` or by the
rollback at the end of the block, so an error cannot leave it held.
"""

from collections.abc import Callable
from functools import partial
from types import TracebackType

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from annotator.domain.projects import Project
from annotator.infrastructure.repositories import (
    SqlImageTaskRepository,
    SqlLabelCatalogRepository,
    SqlProjectRepository,
)


class SqlUnitOfWork:
    """One transaction on PostgreSQL, with the three repositories working in it (port: ``UnitOfWork``).

    Make a new one for each use case (``unit_of_work_factory`` gives a function that does) and use
    it in a ``with`` block; ``projects``, ``labels`` and ``images`` are there inside the block.
    """

    projects: SqlProjectRepository
    labels: SqlLabelCatalogRepository
    images: SqlImageTaskRepository

    def __init__(self, engine: Engine):
        self._engine = engine
        self._session: Session | None = None

    def __enter__(self) -> "SqlUnitOfWork":
        """Open a session: the transaction begins with the first statement, on a pooled connection.

        ``close_resets_only=False`` makes the session refuse any use once it has been closed, so a
        repository kept past the end of the block fails loudly (see the module docstring).
        """
        self._session = Session(self._engine, close_resets_only=False)
        self.projects = SqlProjectRepository(self._session)
        self.labels = SqlLabelCatalogRepository(self._session)
        self.images = SqlImageTaskRepository(self._session)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        """Roll back what was not committed, and give the connection back to the pool.

        An error raised in the block goes on up: this returns ``None``, which does not swallow it.
        """
        session, self._session = self._session, None
        try:
            session.rollback()
        finally:
            session.close()

    def commit(self) -> None:
        """Keep everything done so far and make it visible; the project's lock is let go."""
        self._open_session().commit()

    def lock_project(self, name: str) -> Project:
        """Lock the project's row until the transaction ends, and return the project as it is now.

        This is ``projects.lock(name)``; see "The project lock" above. Raises ``UnknownProject``.
        """
        self._open_session()
        return self.projects.lock(name)

    def _open_session(self) -> Session:
        """The session of the block that is running; a clear error outside a ``with`` block."""
        if self._session is None:
            raise RuntimeError("the unit of work is not open: use it in a 'with' block")
        return self._session


def unit_of_work_factory(engine: Engine) -> Callable[[], SqlUnitOfWork]:
    """A function that makes a new unit of work on ``engine`` each time it is called.

    This is what the use cases are given: each call is one transaction of its own, so a use case
    never shares one with another by mistake.
    """
    return partial(SqlUnitOfWork, engine)

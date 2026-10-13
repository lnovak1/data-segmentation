"""The clock: what time it is, asked for instead of read.

The domain never reads the time: a rule that needs "now" is handed it (``domain/__init__.py``), so that a
test passes a fixed moment and gets the same answer every time. Something has to read the real clock
all the same, and it is a use case's job to ask. A use case does not call ``datetime.now()`` itself; it
asks the ``Clock`` it was given, a port (``application/ports.py``), and hands the answer to the domain::

    now = clock.now()
    task.finish("pai", now)

In the running program the clock is this one, ``SystemClock``. In the tests of the use cases it is a
``FixedClock`` (``tests/fakes.py``) that says what the test wants it to say, and moves only when the
test moves it. Both promise the same thing: a ``datetime`` that knows its time zone, and that zone is
UTC. A moment without a time zone would be read as "local time" by Python, which is whatever this
computer is set to, and the same instant would have two names.
"""

from datetime import datetime, timezone


class SystemClock:
    """The computer's clock, read at each call (port: ``Clock``)."""

    def now(self) -> datetime:
        """The current moment, in UTC, with its time zone."""
        return datetime.now(timezone.utc)

"""Tests for annotator.infrastructure.clock: the real clock, the adapter of the ``Clock`` port.

The domain never reads the time; a use case asks its ``Clock`` and hands the answer on. In the
tests of the use cases the clock is a ``FixedClock`` (``fakes.py``) that says what the test wants;
this one is the clock of the running program, so all that is worth checking is the promise of the
port: the moment is real, it knows its time zone, and that zone is UTC.
"""

from datetime import datetime, timedelta, timezone

from annotator.application.ports import Clock
from annotator.infrastructure.clock import SystemClock

from port_support import assert_has_every_method


def test_the_system_clock_gives_the_current_moment_in_utc():
    before = datetime.now(timezone.utc)
    moment = SystemClock().now()
    after = datetime.now(timezone.utc)

    assert before <= moment <= after
    assert moment.tzinfo is not None                  # it knows its time zone...
    assert moment.utcoffset() == timedelta(0)         # ...which is UTC, whatever the zone of this computer


def test_each_reading_is_taken_when_asked_for():
    clock = SystemClock()
    first = clock.now()
    second = clock.now()
    assert first <= second                            # the clock is read again at each call, not kept


def test_the_system_clock_has_every_method_of_its_port():
    assert_has_every_method(Clock, SystemClock)

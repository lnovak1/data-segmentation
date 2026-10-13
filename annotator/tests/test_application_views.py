"""Tests for annotator.application.views: the plain dictionaries the use cases hand to the screens.

A view is made of values that JSON can carry (text, numbers, lists, dictionaries, ``None``): no
``datetime``, no domain object. The interface layer sends it as it is, so the shape of each view is
part of the API, and these tests spell the shapes out. The first one is the time format, which
every screen shares: ``2026-10-11T14:03:22.123+00:00``, UTC, with milliseconds.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from annotator.application.views import format_time, refresh_view, report_view


def test_times_are_utc_with_milliseconds():
    moment = datetime(2026, 10, 11, 14, 3, 22, 123000, tzinfo=timezone.utc)
    assert format_time(moment) == "2026-10-11T14:03:22.123+00:00"


def test_milliseconds_are_always_there_and_never_rounded_up():
    assert format_time(datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)) == "2026-10-11T09:00:00.000+00:00"
    # A moment is cut to the millisecond, not rounded: 22.123999 s is 22.123 s, not 22.124.
    assert format_time(datetime(2026, 10, 11, 14, 3, 22, 123999, tzinfo=timezone.utc)) == (
        "2026-10-11T14:03:22.123+00:00")


def test_a_time_in_another_zone_is_written_in_utc():
    # 11:03 in Sao Paulo (UTC-3) is 14:03 in UTC: the same moment, written the way the API always does.
    sao_paulo = timezone(timedelta(hours=-3))
    assert format_time(datetime(2026, 10, 11, 11, 3, 22, tzinfo=sao_paulo)) == "2026-10-11T14:03:22.000+00:00"


def test_no_time_stays_none():
    assert format_time(None) is None


def test_the_report_view_has_the_keys_of_the_check_report_in_order():
    report = report_view(
        name="tiny", images=3, boxes=3, groups=[{"name": "test", "images": 1}], queue_order=["test"],
        problems=["a problem"], warnings=["a warning"])
    assert list(report) == ["name", "images", "boxes", "groups", "queue_order", "problems", "warnings"]
    assert report == {"name": "tiny", "images": 3, "boxes": 3, "groups": [{"name": "test", "images": 1}],
                      "queue_order": ["test"], "problems": ["a problem"], "warnings": ["a warning"]}
    json.dumps(report)                                  # a view is made of what JSON can carry


def test_the_refresh_view_always_has_the_three_counts_and_the_problems():
    # The shape is stable (ruling R11): "problems" is there even when no file was skipped, as an empty list.
    clean = refresh_view(added=2, missing=1, requeued=5, problems=[])
    assert list(clean) == ["added", "missing", "requeued", "problems"]
    assert clean == {"added": 2, "missing": 1, "requeued": 5, "problems": []}
    assert refresh_view(added=0, missing=0, requeued=0, problems=["x.png: not a picture"]) == {
        "added": 0, "missing": 0, "requeued": 0, "problems": ["x.png: not a picture"]}


@pytest.mark.parametrize("view", [
    report_view(name="n", images=0, boxes=0, groups=[], queue_order=[], problems=[], warnings=[]),
    refresh_view(added=1, missing=0, requeued=0, problems=["p"]),
    refresh_view(added=1, missing=0, requeued=0, problems=[]),
])
def test_every_view_is_json(view):
    assert json.loads(json.dumps(view)) == view

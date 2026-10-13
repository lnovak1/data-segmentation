"""Views: the plain dictionaries the use cases hand to the screens.

A use case works with domain objects, a ``Project``, an ``ImageTask``, a ``datetime``. A screen cannot
use those: what it receives is JSON. So a use case ends by turning what it found into a *view*, a
dictionary (or a list of them) made only of what JSON can carry: text, numbers, ``True`` and ``False``,
``None``, lists and dictionaries. No ``datetime`` and no domain object is ever inside one. The layer
above, the web interface, sends the view as it is, and that is the reason the shapes are written down
here, in one place: **the shape of a view is part of the API**, and a change to it is a change the
screens have to know about.

The views of project set-up are here: the report of ``ProjectSetup.check`` and the answer of
``refresh``. (The summary of a project, ``{"name", "archived", "created_at", ...}``, is made by
``Queries.project_summaries``, because the database counts the images and boxes better than a use case
could.) The views of the expert's work arrive with the use cases that need them.

Times
-----

Every time in a view is text in one format, ``2026-10-11T14:03:22.123+00:00``: UTC, with milliseconds.
``format_time`` writes it. Times are kept as ``datetime`` everywhere else, and are turned into text at
this last step, never earlier, so that nobody compares or adds up pieces of text.
"""

from datetime import datetime, timezone


def format_time(moment: datetime | None) -> str | None:
    """A time as the JSON answers write it: UTC, with milliseconds. ``None`` stays ``None``.

    ``datetime(2026, 10, 11, 11, 3, 22, 123999, tzinfo=<UTC-3>)`` becomes
    ``"2026-10-11T14:03:22.123+00:00"``: the same moment in UTC, cut to the millisecond (not rounded,
    so a time never moves forward). The milliseconds are always written, even when they are zero, so
    that every time has the same length. ``moment`` must know its time zone.
    """
    return None if moment is None else moment.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def report_view(*, name: str, images: int, boxes: int, groups: list[dict], queue_order: list[str],
                problems: list[str], warnings: list[str]) -> dict:
    """The report of a check, which is what the new-project form shows::

        {"name": "tiny", "images": 3, "boxes": 3,
         "groups": [{"name": "test_expert_priority", "images": 1}, ...],
         "queue_order": ["test_expert_priority", "test", "val", "train"],
         "problems": ["..."], "warnings": ["..."]}

    ``images`` and ``boxes`` are how many the project would have. ``groups`` has one entry for each
    name of the queue order, in that order, with how many images the queue would put in it. The
    ``problems`` block the creation of the project and the ``warnings`` do not; each is a sentence for
    a person.
    """
    return {"name": name, "images": images, "boxes": boxes, "groups": groups, "queue_order": queue_order,
            "problems": problems, "warnings": warnings}


def refresh_view(*, added: int, missing: int, requeued: int, problems: list[str]) -> dict:
    """The answer of a refresh::

        {"added": 2, "missing": 0, "requeued": 5, "problems": []}

    ``added`` is how many new images were registered, ``missing`` how many registered images have no
    file in the folder now, and ``requeued`` how many registered images got another place in the
    queue. ``problems`` has a line for each file that was skipped because it could not be used, and
    is an empty list when none was. The key is **always there**, so that a screen never has to ask
    whether it exists: the shape of the answer does not depend on how the refresh went.
    """
    return {"added": added, "missing": missing, "requeued": requeued, "problems": problems}

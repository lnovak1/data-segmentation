"""The queue: where each image stands in the order of work, and which image comes next.

The expert does not pick images from a folder listing. The app hands them out one after the other,
in an order the project decides: the images the study cares about most first, then the rest. Two
rules make that order, and both are here, as functions that take plain values and give plain values
back, with no database in sight.

**1. Where an image stands: ``assign_positions``.** Every image gets a *queue group* and a *rank*.
They come from the project's queue file, a set of named lists of image keys (for CariesXrays,
``splits.json``), and from its ``queue_order``, which names the groups that count and puts the one
to work on first at the front (see ``projects.py``). The rules:

* an image's group is the first group in ``queue_order`` whose list contains it, and ``"unqueued"``
  if there is none (always, when the project has no queue file);
* an image's rank is its place in the lists joined in the order of ``queue_order``, with every key
  that appeared before dropped. The images in no list come after that, sorted by key as text (so
  ``img_10`` comes before ``img_2``);
* a key that is in the queue file and has no image still takes its place, so the ranks of the
  queued images can have gaps. In return, the rank of a queued image depends on the queue file
  alone, not on which images exist;
* a group named in ``queue_order`` that the file lacks simply has no images, and a group of the
  file that ``queue_order`` leaves out is ignored.

An example, the tiny project's, with the queue order ``test_expert_priority, test, val, train``::

    queue file  {"test_expert_priority": ["img_c"], "test": ["img_c", "img_a"], "train": ["img_b"]}
    joined      img_c   (img_c again, in "test": already placed)   img_a   img_b
    positions   img_c  ("test_expert_priority", 0)   img_a  ("test", 1)   img_b  ("train", 2)

The positions are worked out again from the current queue file and order every time the project is
refreshed, so the queue follows the file if it is regenerated; the work already done on the images
is not touched, because a position is not part of it.

**2. What comes next: ``work_queue``.** How far an image has got is its status::

    todo         nobody has opened it yet
    in_progress  opened, work under way
    skipped      put aside; it comes back after the others    skipped_at: every time
    done         the expert confirmed the whole image

``work_queue`` lists the images still to do, in the order to do them: first the ``todo`` and
``in_progress`` ones by rank, then the ``skipped`` ones, the one skipped longest ago first, so
that skipping an image sends it behind everything else, the skipped images included. ``done``
images are not in the queue (the review list shows them). An image that was skipped and is then
opened again is ``in_progress`` and is back in its place by rank: what counts is the status, not
the time of an old skip that is still on record.

Ties are settled by the image key, so the answer never depends on the order the entries come in.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

# The group of an image that none of the lists of the queue file contains.
UNQUEUED = "unqueued"

# The two statuses that decide where an image goes. Any other (todo, in_progress) is simply "to do".
_DONE = "done"
_SKIPPED = "skipped"


@dataclass(frozen=True)
class QueuePosition:
    """Where an image stands in the queue: the ``group`` it was found in and its ``rank``."""

    group: str
    rank: int


@dataclass(frozen=True)
class QueueEntry:
    """What the work queue needs of an image: its ``key``, ``status``, ``rank`` and ``skipped_at``.

    ``skipped_at`` is when the image was last skipped (a ``datetime`` in UTC), or ``None`` if it
    never was. It only matters while the status is ``"skipped"``.
    """

    key: str
    status: str
    rank: int
    skipped_at: datetime | None


def assign_positions(image_keys: Iterable[str], queue_groups: Mapping[str, Sequence[str]],
                     queue_order: Sequence[str]) -> dict[str, QueuePosition]:
    """Where each of the ``image_keys`` goes in the queue, as ``{key: QueuePosition(group, rank)}``.

    ``queue_groups`` is the queue file as ``{group: [image keys]}`` and ``queue_order`` says which
    of its groups count, first to be worked on first. The keys may come in any order, and a key
    given twice is placed once. The ones that are in no group come last, sorted by key. The answer
    lists the images in the order of the queue.

    Pass every image of the project, the registered ones as well as any new ones: the ranks are
    worked out over all of them together, so that no two images share a rank.
    """
    keys = set(image_keys)

    # Every key of the queue file, with the group that claims it first and its position in the
    # joined list. setdefault keeps the first claim; len(placed) is the number of keys placed so
    # far, which is the position of the next one.
    placed: dict[str, QueuePosition] = {}
    for group in queue_order:
        for key in queue_groups.get(group, ()):
            placed.setdefault(key, QueuePosition(group, len(placed)))

    positions = {key: placed[key] for key in keys if key in placed}
    unqueued = sorted(key for key in keys if key not in placed)
    for rank, key in enumerate(unqueued, start=len(placed)):
        positions[key] = QueuePosition(UNQUEUED, rank)
    return dict(sorted(positions.items(), key=lambda item: item[1].rank))


def work_queue(entries: Iterable[QueueEntry]) -> list[str]:
    """The keys of the images still to be worked on, in the order to work on them.

    First the ``todo`` and ``in_progress`` entries by ``(rank, key)``, then the ``skipped`` ones by
    ``(skipped_at, rank, key)``, where an entry with no ``skipped_at`` comes before any that has
    one. ``done`` entries are left out. The entries are not changed.
    """
    to_do: list[QueueEntry] = []
    skipped: list[QueueEntry] = []
    for entry in entries:
        if entry.status == _DONE:
            continue
        (skipped if entry.status == _SKIPPED else to_do).append(entry)

    to_do.sort(key=lambda entry: (entry.rank, entry.key))
    skipped.sort(key=_skip_order)
    return [entry.key for entry in to_do + skipped]


def _skip_order(entry: QueueEntry) -> tuple:
    """The sort key of a skipped entry: oldest skip first, an entry with no time before all of them.

    The first item is False for an entry with no time and True for one that has one, and False
    sorts first. Two entries with no time are equal in the first two items, and Python then goes on
    to compare the rest, so the times themselves (one of which may be ``None``) are never compared.
    """
    return (entry.skipped_at is not None, entry.skipped_at, entry.rank, entry.key)

"""Tests for annotator.domain.queue: where each image stands in the queue, and what to work on next.

Two rules, both v1's, both moved here from ``test_images.py`` and rewritten for plain objects:

* ``assign_positions`` (v1's ``_queue_plan``) gives every image its group and rank from the
  queue file's lists and the project's queue order;
* ``work_queue`` (v1's ``queue``) lists the images still to do, in the order to do them.

v1 tested them through the database: register the images with ``sync_images``, change a status
with ``set_status``, read the rows back with ``queue``. Here the lists, the statuses and the
times are handed to the functions, and the answer is read from what they return. What those
tests also guaranteed about SQLite (that a refresh leaves the work done as it was, that a bad
queue file is refused, that the rows are written in one transaction) moves to the tests of the
repository and of the use cases.

The data is the same as in v1: the tiny project's three images, ``img_a``, ``img_b`` and ``img_c``,
and its queue file, which puts ``img_c`` first, then ``img_a``, then ``img_b``. Its queue order
names a ``val`` group that the file does not have, on purpose.
"""

from datetime import datetime, timedelta, timezone

import pytest

from annotator.domain.queue import UNQUEUED, QueueEntry, QueuePosition, assign_positions, work_queue

# The tiny project's queue file (``splits.json`` as ``annotator.devdata`` writes it) and order.
SPLITS = {
    "test_expert_priority": ["img_c"],
    "test": ["img_c", "img_a"],
    "train": ["img_b"],
}
ORDER = ["test_expert_priority", "test", "val", "train"]
IMAGES = ["img_a", "img_b", "img_c"]

START = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)


def at(seconds):
    """A moment ``seconds`` after 09:00:00 UTC; a later skip is a later time."""
    return START + timedelta(seconds=seconds)


def position(group, rank):
    """Short for ``QueuePosition(group, rank)``."""
    return QueuePosition(group, rank)


def entries(positions, statuses=None, skipped_at=None):
    """The queue entries of images that have these ``positions`` ({key: QueuePosition}).

    ``statuses`` is ``{key: status}`` (an image that is not in it is ``todo``) and ``skipped_at``
    is ``{key: time}`` (an image that is not in it was never skipped), like the rows of the
    ``images`` table that the real queue is made from.
    """
    statuses, skipped_at = statuses or {}, skipped_at or {}
    return [QueueEntry(key, statuses.get(key, "todo"), where.rank, skipped_at.get(key))
            for key, where in positions.items()]


def order_of(positions):
    """The images in the order the positions put them: the queue of images nobody has touched."""
    return work_queue(entries(positions))


# --------------------------------------------------------------------------- positions


def test_queue_group_and_rank_come_from_the_queue_file():
    # img_c is listed in test_expert_priority and again in test: the first group wins.
    assert assign_positions(IMAGES, SPLITS, ORDER) == {
        "img_c": position("test_expert_priority", 0),
        "img_a": position("test", 1),
        "img_b": position("train", 2),
    }


def test_the_order_is_the_groups_joined_without_repeats():
    groups = {
        "first": ["gone", "img_b"],      # "gone" has no file, but still takes the position 0
        "second": ["img_b", "img_a"],    # img_b is listed again: the first group keeps it
        "ignored": ["img_c"],            # a group missing from queue_order does not count
    }
    positions = assign_positions(IMAGES, groups, ["first", "second"])
    assert positions == {"img_b": position("first", 1), "img_a": position("second", 2),
                         "img_c": position(UNQUEUED, 3)}
    assert order_of(positions) == ["img_b", "img_a", "img_c"]


def test_images_missing_from_the_queue_file_come_last_sorted_by_id():
    # neither img_z nor img_0 is in splits.json; img_0 sorts before img_a, but still comes last
    positions = assign_positions(IMAGES + ["img_z", "img_0"], SPLITS, ORDER)
    assert order_of(positions) == ["img_c", "img_a", "img_b", "img_0", "img_z"]
    assert positions["img_0"] == position("unqueued", 3)
    assert positions["img_z"] == position("unqueued", 4)


def test_ids_in_no_group_are_sorted_whatever_order_they_come_in():
    # The images of a project come out of a set, in no particular order. Here they come backwards.
    plan = assign_positions(["z", "y", "m", "b", "a"], {"first": ["b"]}, ["first"])
    assert plan == {"b": position("first", 0), "a": position("unqueued", 1),
                    "m": position("unqueued", 2), "y": position("unqueued", 3),
                    "z": position("unqueued", 4)}


def test_a_changed_queue_order_re_orders_the_registered_images():
    assert order_of(assign_positions(IMAGES, SPLITS, ORDER)) == ["img_c", "img_a", "img_b"]
    # The queue order was edited: the train group is to be worked on first now.
    edited = ["train", "test", "test_expert_priority"]
    positions = assign_positions(IMAGES, SPLITS, edited)
    assert positions == {"img_b": position("train", 0), "img_c": position("test", 1),
                         "img_a": position("test", 2)}
    assert order_of(positions) == ["img_b", "img_c", "img_a"]


def test_a_queue_file_edited_later_re_orders_the_registered_images():
    statuses = {"img_a": "in_progress", "img_c": "done"}   # some work has been done already
    before = assign_positions(IMAGES, SPLITS, ORDER)
    assert work_queue(entries(before, statuses)) == ["img_a", "img_b"]

    # The priority list is made again: img_b first, then img_a, and img_c is not in it any more.
    regenerated = {"test_expert_priority": ["img_b", "img_a"]}
    after = assign_positions(IMAGES, regenerated, ORDER)
    assert after == {"img_b": position("test_expert_priority", 0),
                     "img_a": position("test_expert_priority", 1),
                     "img_c": position("unqueued", 2)}
    # The queue follows the new file. The statuses are not the positions' business: the same
    # statuses with the new positions are the queue that the expert sees after a refresh.
    assert work_queue(entries(after, statuses)) == ["img_b", "img_a"]


def test_registered_images_whose_file_has_gone_keep_their_place_in_the_order():
    # The images that are handed over are the registered ones and the files of the folder
    # together: img_b has no file any more but is still registered, and img_0 is new.
    registered_and_files = ["img_a", "img_b", "img_c", "img_0"]
    queue_file = {"test": ["img_a"]}
    positions = assign_positions(registered_and_files, queue_file, ORDER)
    # img_b and img_c are not queued any more, and they share the end of the order with the
    # new image, sorted by id. No two images have the same rank.
    assert positions == {"img_a": position("test", 0), "img_0": position("unqueued", 1),
                         "img_b": position("unqueued", 2), "img_c": position("unqueued", 3)}
    assert order_of(positions) == ["img_a", "img_0", "img_b", "img_c"]


def test_the_ranks_of_queued_images_do_not_depend_on_which_images_exist():
    # v1: "the rank of a queued image depends on the queue file alone". An id that is in the
    # file and has no image still takes its position, so the ranks can have gaps.
    groups = {"first": ["gone", "img_b", "img_a"]}
    with_everything = assign_positions(["img_a", "img_b"], groups, ["first"])
    without_img_b = assign_positions(["img_a"], groups, ["first"])
    assert with_everything["img_a"] == without_img_b["img_a"] == position("first", 2)


def test_a_group_in_the_order_but_not_in_the_file_has_no_images():
    positions = assign_positions(IMAGES, {"train": ["img_b"]}, ["val", "train"])
    assert positions == {"img_b": position("train", 0), "img_a": position("unqueued", 1),
                         "img_c": position("unqueued", 2)}


def test_a_project_without_a_queue_file_queues_by_id():
    # Both "no groups" and "no order" give the same answer: every image is unqueued, by id.
    expected = {"img_a": position("unqueued", 0), "img_b": position("unqueued", 1),
                "img_c": position("unqueued", 2)}
    assert assign_positions(["img_c", "img_a", "img_b"], {}, []) == expected
    assert assign_positions(IMAGES, SPLITS, []) == expected
    assert assign_positions([], SPLITS, ORDER) == {}


def test_assign_positions_accepts_any_iterable_of_keys_and_any_sequence_for_the_rest():
    positions = assign_positions((key for key in IMAGES), {"test": ("img_a", "img_b")}, ("test",))
    assert positions == {"img_a": position("test", 0), "img_b": position("test", 1),
                         "img_c": position("unqueued", 2)}
    assert assign_positions(set(IMAGES), SPLITS, ORDER) == assign_positions(IMAGES, SPLITS, ORDER)


def test_a_key_that_is_handed_over_twice_is_placed_once():
    positions = assign_positions(["b", "a", "b", "a"], {}, [])
    assert positions == {"a": position("unqueued", 0), "b": position("unqueued", 1)}


def test_positions_are_values():
    assert position("test", 1) == QueuePosition(group="test", rank=1)
    assert position("test", 1) != position("test", 2)
    assert (position("test", 1).group, position("test", 1).rank) == ("test", 1)
    with pytest.raises(AttributeError):
        position("test", 1).rank = 2


# --------------------------------------------------------------------------- the queue


def test_queue_follows_project_order():
    assert order_of(assign_positions(IMAGES, SPLITS, ORDER)) == ["img_c", "img_a", "img_b"]


def test_unqueued_images_sorted_last():
    # A folder lists its files in whatever order the disk likes. They are handed over backwards
    # here, to show that the queue is sorted by id and does not depend on that order.
    positions = assign_positions(["img_c", "img_b", "img_a"], {}, [])
    assert order_of(positions) == ["img_a", "img_b", "img_c"]
    assert positions == {"img_a": position("unqueued", 0), "img_b": position("unqueued", 1),
                         "img_c": position("unqueued", 2)}


def test_skip_moves_to_end_and_done_is_excluded():
    positions = assign_positions(IMAGES, SPLITS, ORDER)
    skipped = entries(positions, {"img_c": "skipped"}, {"img_c": at(0)})
    assert work_queue(skipped) == ["img_a", "img_b", "img_c"]       # the first one went to the end
    finished = entries(positions, {"img_c": "skipped", "img_a": "done"}, {"img_c": at(0)})
    assert work_queue(finished) == ["img_b", "img_c"]               # a done image leaves the queue


def test_skipped_images_come_back_in_the_order_they_were_skipped():
    positions = assign_positions(IMAGES, SPLITS, ORDER)
    statuses = {"img_a": "skipped", "img_c": "skipped"}
    # img_c is ahead of img_a in the queue, but img_a was skipped first, so it comes first.
    skips = {"img_a": at(0), "img_c": at(1)}
    assert work_queue(entries(positions, statuses, skips)) == ["img_b", "img_a", "img_c"]
    skips["img_a"] = at(2)                                          # skipped again: last again
    assert work_queue(entries(positions, statuses, skips)) == ["img_b", "img_c", "img_a"]


def test_a_skipped_image_without_a_time_still_goes_to_the_end():
    # The status puts an image behind the others, not its time. A row changed by hand might have
    # none. It is the first of the skipped ones, as an empty time sorts before any other.
    positions = assign_positions(IMAGES, SPLITS, ORDER)
    assert work_queue(entries(positions, {"img_c": "skipped"})) == ["img_a", "img_b", "img_c"]
    both = entries(positions, {"img_a": "skipped", "img_c": "skipped"}, {"img_c": at(5)})
    assert work_queue(both) == ["img_b", "img_a", "img_c"]          # img_a has no time: first


def test_an_image_in_progress_keeps_its_place_and_a_reopened_one_returns_to_it():
    positions = assign_positions(IMAGES, SPLITS, ORDER)
    assert work_queue(entries(positions, {"img_a": "in_progress"})) == ["img_c", "img_a", "img_b"]
    skipped = {"img_a": "in_progress", "img_c": "skipped"}
    assert work_queue(entries(positions, skipped, {"img_c": at(0)})) == ["img_a", "img_b", "img_c"]
    # img_c is opened again: no longer skipped. The time of the skip stays on the row (a time is
    # only ever stamped, never cleared), and must not matter once the status is not "skipped".
    reopened = {"img_a": "in_progress", "img_c": "in_progress"}
    assert work_queue(entries(positions, reopened, {"img_c": at(0)})) == ["img_c", "img_a", "img_b"]


def test_ties_in_rank_are_broken_by_key():
    # The database never gives two images one rank, but the rule has an answer if it happens.
    tied = [QueueEntry("b", "todo", 0, None), QueueEntry("a", "todo", 0, None),
            QueueEntry("d", "skipped", 1, at(0)), QueueEntry("c", "skipped", 1, at(0))]
    assert work_queue(tied) == ["a", "b", "c", "d"]


def test_work_queue_of_nothing_is_nothing():
    assert work_queue([]) == []
    assert work_queue([QueueEntry("a", "done", 0, None)]) == []


def test_work_queue_takes_any_iterable_and_does_not_change_it():
    wanted = [QueueEntry("b", "todo", 1, None), QueueEntry("a", "todo", 0, None)]
    assert work_queue(iter(wanted)) == ["a", "b"]
    assert [entry.key for entry in wanted] == ["b", "a"]            # the caller's list is as it was


def test_queue_entries_are_values():
    entry = QueueEntry(key="img_a", status="skipped", rank=1, skipped_at=at(0))
    assert entry == QueueEntry("img_a", "skipped", 1, at(0))
    assert (entry.key, entry.status, entry.rank, entry.skipped_at) == ("img_a", "skipped", 1, at(0))
    with pytest.raises(AttributeError):
        entry.status = "done"

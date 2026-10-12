"""Tests for annotator.domain.projects: the rules for a project's name, paths and queue order.

``check_project_name`` is v1's name rule (its tests, ``bad_name_rejected`` and
``valid_names_accepted``, come from ``test_project.py``). Everything else is new, because the
project is not a folder with a ``project.yaml`` any more: it is a ``Project`` object, and the
domain checks the paths it holds as plain text, without looking at the disk (looking is the
data folder adapter's job, in infrastructure).

A ``Project`` is made in memory with ``Project.new`` and changed through its methods; the
tests never need a database. The time is an argument (``NOW``): the domain does not read the clock.
"""

from datetime import datetime, timezone

import pytest

from annotator.domain.errors import InvalidPath, InvalidProjectName, InvalidQueueOrder
from annotator.domain.projects import Project, check_data_path, check_project_name

NOW = datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)

GROUPS = {"test_expert_priority": ["img_c"], "test": ["img_c", "img_a"], "train": ["img_b"]}
ORDER = ["test_expert_priority", "test", "val", "train"]


def new_project(**changes):
    """A project made with ``Project.new``: the CariesXrays-like arguments, with some changed."""
    arguments = dict(name="CariesXrays", images_dir="cariesxrays/images",
                     boxes_file="cariesxrays/boxes.json", queue_file="cariesxrays/splits.json",
                     queue_order=ORDER, queue_groups=GROUPS, now=NOW)
    arguments.update(changes)
    return Project.new(**arguments)


# --------------------------------------------------------------------------- names


@pytest.mark.parametrize("bad", ["bad name!", "../x", "", "x" * 65, "Cárie", "ok\n", ".."])
def test_bad_name_rejected(bad):
    with pytest.raises(InvalidProjectName, match="project name"):
        check_project_name(bad)
    with pytest.raises(InvalidProjectName, match="project name"):
        new_project(name=bad)          # and no project is made from it


# "null", "yes" and "123" are valid names: a name is text, whatever else it looks like.
@pytest.mark.parametrize("good", ["x", "x" * 64, "Caries_Xrays-2", "123", "null", "yes"])
def test_valid_names_accepted(good):
    assert check_project_name(good) == good
    assert new_project(name=good).name == good


def test_a_name_that_is_not_text_is_not_a_name():
    for bad in (None, 7, b"abc"):
        with pytest.raises(InvalidProjectName):
            check_project_name(bad)


def test_name_key_is_the_lower_case_name():
    # Names are unique ignoring case, so the database keeps this form of the name in a column of
    # its own and puts the uniqueness rule on it (plan decision 2).
    assert new_project(name="CariesXrays").name_key == "cariesxrays"
    assert new_project(name="Caries_Xrays-2").name_key == "caries_xrays-2"
    assert new_project(name="CARIESXRAYS").name_key == new_project(name="cariesxrays").name_key


# --------------------------------------------------------------------------- data paths


@pytest.mark.parametrize("bad", ["../x", "/abs", "a\\b", ".hidden/x", ""])
def test_data_paths_stay_inside_the_data_root(bad):
    with pytest.raises(InvalidPath):
        check_data_path(bad)
    # The same rule guards every path a project holds.
    for field in ("images_dir", "boxes_file", "queue_file"):
        with pytest.raises(InvalidPath):
            new_project(**{field: bad})
    assert check_data_path("./a/b") == "a/b"       # a leading ./ is only a way of writing it


@pytest.mark.parametrize("bad", [
    "a/../../x",              # going up in the middle of a path is going up all the same
    "a/..",                   # and at the end
    "..",
    "a/.hidden",              # a hidden file or folder anywhere in the path
    "a/./b",                  # "." starts with a dot too: write a/b
    "./.hidden",              # the leading ./ goes, and what is left is hidden
    ".",                      # the data folder itself is not a place inside it
    "./",
    "a//b",                   # an empty part: two slashes in a row ...
    "a/b/",                   # ... or one at the end
    "C:\\data\\images",       # Windows separators are not POSIX
])
def test_other_paths_that_leave_or_hide_are_refused(bad):
    with pytest.raises(InvalidPath):
        check_data_path(bad)


@pytest.mark.parametrize("good", ["images", "a/b", "cariesxrays/images", "Radiografia 01/img.json",
                                  "dev-plain/images", "data_2/x.y/z"])
def test_ordinary_relative_paths_are_accepted_as_they_are(good):
    assert check_data_path(good) == good


def test_a_path_that_is_not_text_is_not_a_path():
    with pytest.raises(InvalidPath):
        check_data_path(None)


def test_the_message_says_which_path_and_what_is_wrong():
    with pytest.raises(InvalidPath, match=r"'\.\./x'.*\.\.") as error:
        check_data_path("../x")
    assert "data folder" in str(error.value)
    with pytest.raises(InvalidPath, match="absolute"):
        check_data_path("/abs")
    with pytest.raises(InvalidPath, match="backslash"):
        check_data_path("a\\b")
    with pytest.raises(InvalidPath, match="dot"):
        check_data_path(".hidden/x")
    with pytest.raises(InvalidPath, match="it is empty"):
        check_data_path("")
    with pytest.raises(InvalidPath, match="it is empty"):
        check_data_path("./")                # the leading ./ goes, and nothing is left
    with pytest.raises(InvalidPath, match="empty part"):
        check_data_path("a//b")


# --------------------------------------------------------------------------- a new project


def test_a_new_project_has_what_it_was_given_and_nothing_else():
    project = new_project()
    assert project == Project(
        project_id=None, name="CariesXrays", images_dir="cariesxrays/images",
        boxes_file="cariesxrays/boxes.json", queue_file="cariesxrays/splits.json",
        queue_order=("test_expert_priority", "test", "val", "train"),
        queue_groups=GROUPS, archived=False, created_at=NOW)
    assert project.project_id is None        # the database numbers it when it is saved
    assert project.created_at.utcoffset().total_seconds() == 0


def test_a_project_may_have_no_boxes_and_no_queue_file():
    plain = new_project(boxes_file=None, queue_file=None, queue_order=[], queue_groups={})
    assert (plain.boxes_file, plain.queue_file, plain.queue_order, plain.queue_groups) == (
        None, None, (), {})
    assert plain.has_boxes is False
    assert new_project().has_boxes is True


def test_new_checks_every_field():
    with pytest.raises(InvalidProjectName):
        new_project(name="no good")
    with pytest.raises(InvalidPath):
        new_project(images_dir="../outside")
    with pytest.raises(InvalidPath):
        new_project(boxes_file="/etc/passwd")
    with pytest.raises(InvalidPath):
        new_project(queue_file=".secret/splits.json")
    with pytest.raises(InvalidQueueOrder):
        new_project(queue_order=["test", "test"])
    with pytest.raises(ValueError, match="queue_groups"):
        new_project(queue_groups={"test": "img_a"})


def test_new_cleans_the_paths():
    project = new_project(images_dir="./cariesxrays/images", boxes_file="./boxes.json",
                          queue_file="./splits.json")
    assert (project.images_dir, project.boxes_file, project.queue_file) == (
        "cariesxrays/images", "boxes.json", "splits.json")


def test_the_project_keeps_its_own_copy_of_what_it_was_given():
    # The queue file's lists are read once and kept; changing the caller's dictionary or order
    # afterwards must not change the project behind its back.
    groups = {"test": ["img_a"]}
    order = ["test"]
    project = new_project(queue_order=order, queue_groups=groups)
    groups["test"].append("img_b")
    groups["train"] = ["img_c"]
    order.append("train")
    assert project.queue_groups == {"test": ["img_a"]}
    assert project.queue_order == ("test",)


# --------------------------------------------------------------------------- the queue order


@pytest.mark.parametrize("order", [
    ["test", "test"],                     # repeated
    ["test", "train", "test"],
    ["test", ""],                         # blank
    ["", "test"],
    ["test", "   "],
    ["test", "\t"],
    "train",                              # a single name is not a list of names (the letters of
                                          # "train" are all different: only that rule refuses it)
    ["test", 3],                          # nor are numbers
])
def test_a_queue_order_has_no_repeats_or_blanks(order):
    project = new_project(queue_order=["train", "test"])
    with pytest.raises(InvalidQueueOrder):
        project.change_queue_order(order)
    assert project.queue_order == ("train", "test")      # a refused change leaves the order
    with pytest.raises(InvalidQueueOrder):
        new_project(queue_order=order)


def test_changing_the_queue_order_replaces_it():
    project = new_project(queue_order=["train", "test"])
    project.change_queue_order(["test", "val", "train"])
    assert project.queue_order == ("test", "val", "train")
    project.change_queue_order(("train",))                # any sequence will do
    assert project.queue_order == ("train",)
    project.change_queue_order([])                        # no order at all is a fine order
    assert project.queue_order == ()


def test_a_queue_order_may_name_groups_the_file_does_not_have():
    # As in v1: a name that the queue file lacks simply has no images, so "val" is fine here.
    project = new_project(queue_order=ORDER)
    assert "val" not in project.queue_groups and "val" in project.queue_order


def test_the_queue_order_is_kept_exactly_as_typed():
    # Group names are keys of the queue file, so "Test" and "test" are two groups.
    project = new_project(queue_order=["Test", "test"])
    assert project.queue_order == ("Test", "test")


def test_replacing_the_queue_groups():
    project = new_project()
    new_groups = {"test": ["img_b", "img_a"], "val": []}
    project.replace_queue_groups(new_groups)
    assert project.queue_groups == new_groups
    new_groups["test"].append("img_c")                    # the project has its own copy
    assert project.queue_groups["test"] == ["img_b", "img_a"]
    assert project.queue_order == tuple(ORDER)            # the order is not touched


@pytest.mark.parametrize("groups", [
    ["img_a", "img_b"],                   # not a dictionary
    {"test": "img_a"},                    # a group must be a list of ids
    {"test": ["img_a", 7]},               # and the ids must be text
    {3: ["img_a"]},                       # and so must the names of the groups
])
def test_the_queue_groups_must_be_lists_of_image_keys_by_group(groups):
    project = new_project()
    with pytest.raises(ValueError, match="queue_groups"):
        project.replace_queue_groups(groups)
    assert project.queue_groups == GROUPS                  # nothing was replaced


# --------------------------------------------------------------------------- archiving


def test_archive_and_unarchive():
    project = new_project()
    assert project.archived is False
    project.archive()
    assert project.archived is True
    project.unarchive()
    assert project.archived is False


def test_archiving_twice_is_the_same_as_archiving_once():
    project = new_project()
    project.archive()
    project.archive()
    assert project.archived is True
    project.unarchive()
    project.unarchive()
    assert project.archived is False


def test_archiving_changes_nothing_else():
    project = new_project()
    before = new_project()
    project.archive()
    project.unarchive()
    assert project == before

"""Tests for annotator.application.projects: creating, checking, changing, refreshing and deleting projects.

``ProjectSetup`` is the first set of use cases, and it is tested the way the rest of the application
will be: against the fakes of ``fakes.py``, with no database and no disk. The data folder holds the tiny
dataset of ``annotator.devdata`` as the fake ``tiny_data_folder`` writes it:

    tiny/images       img_a.png, img_b.png, img_c.jpg (300 x 200 each)
    tiny/boxes.json   three boxes: two on img_a, none on img_b, one on img_c
    tiny/splits.json  img_c first, then img_a, then img_b (no "val" group, on purpose)
    plain/images      the same three pictures, with no boxes file and no queue file

The tests are grouped by use case: checking (and what blocks a project, and what only warns), creating,
updating, refreshing, deleting and listing. Three things are checked all along, because they are the
promises of the layer: a use case that fails leaves nothing saved, every write takes the project's lock
first (the fake unit of work fails a write to a project that was not locked), and the disk is read
while no unit of work is open (a database transaction must not wait for a slow disk).

New in v2: a project is a row of the database and not a folder with a ``project.yaml``, so everything v1
checked in ``create_project`` and ``sync_images`` is checked here, and reported as a list instead of
raised at the first mistake.
"""

from dataclasses import replace
from datetime import timedelta

import pytest

from annotator.application.errors import ProjectProblems
from annotator.application.ports import ImageFile
from annotator.application.projects import ProjectRequest, ProjectSetup
from annotator.domain.errors import InvalidPath, InvalidQueueOrder, ProjectHasWork, UnknownProject
from annotator.domain.geometry import BBox
from annotator.domain.projects import Project

from domain_support import NOW, at, draw
from fakes import (  # noqa: F401  (clock, data and store are pytest fixtures)
    FakeDataFolder,
    FakeImageTaskRepository,
    FakeQueries,
    FakeUnitOfWork,
    clock,
    data,
    store,
)
from persistence_support import SPLITS, TINY_QUEUE_ORDER

TINY = ProjectRequest("tiny", "tiny/images", "tiny/boxes.json", "tiny/splits.json", TINY_QUEUE_ORDER)
PLAIN = ProjectRequest("plain", "plain/images")

VAL_IS_MISSING = "the queue order names the group 'val', which the queue file does not have"


@pytest.fixture
def setup(store, data, clock):
    """The use cases, over the fake store, the fake data folder and the fixed clock."""
    return ProjectSetup(lambda: FakeUnitOfWork(store), FakeQueries(store), data, clock)


def do_some_work(store, kind):
    """Work on the project ``tiny``, committed: an annotation, a deleted one, or a verdict on a box."""
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        task = work.images.get(project.project_id, "img_a", has_boxes=True)
        if kind == "a verdict on a box":
            task.decide_box("img_a_b00", "wrong_box", None, "pai", at(1))
        else:
            annotation = draw(task, 50, 50, 100, 100)
            if kind == "a deleted annotation":
                work.images.save(task)
                task.delete_annotation(annotation.annotation_id, annotation.version, "pai", at(2))
        work.images.save(task)
        work.commit()


class WatchedUnits:
    """Makes units of work, and counts how many are open at the moment, to see what happens outside them.

    ``watch(data)`` wraps the reading methods of the data folder so that each call notes how many units
    were open when it was made. A use case that reads the disk inside a unit of work holds a database
    transaction open while it waits for the disk.
    """

    def __init__(self, store):
        self._store = store
        self.open_now = 0
        self.open_during_reads = []

    def __call__(self):
        outer = self

        class Counted(FakeUnitOfWork):
            def __enter__(self):
                outer.open_now += 1
                return super().__enter__()

            def __exit__(self, *error):
                outer.open_now -= 1
                return super().__exit__(*error)

        return Counted(self._store)

    def watch(self, data):
        for name in ("scan_images", "read_json"):
            real = getattr(data, name)

            def watched(*arguments, _real=real):
                self.open_during_reads.append(self.open_now)
                return _real(*arguments)

            setattr(data, name, watched)


# --------------------------------------------------------------------------- the request


def test_a_request_is_a_plain_value_with_no_boxes_and_no_queue_by_default():
    request = ProjectRequest("plain", "plain/images")
    assert (request.boxes_file, request.queue_file, request.queue_order) == (None, None, None)
    with pytest.raises(AttributeError):
        request.name = "other"
    assert replace(request, name="other") == ProjectRequest("other", "plain/images")


# --------------------------------------------------------------------------- the data folder


def test_data_sources_lists_what_the_data_folder_offers(setup, data):
    assert setup.data_sources() == data.listing() == {
        "folders": [{"path": "plain/images", "images": 3}, {"path": "tiny/images", "images": 3}],
        "json_files": ["tiny/boxes.json", "tiny/splits.json"]}


# --------------------------------------------------------------------------- checking


def test_check_reports_and_writes_nothing(setup, store):
    before = store.copy()
    report = setup.check(TINY)
    assert report == {
        "name": "tiny", "images": 3, "boxes": 3,
        # How many images the queue puts in each group of the order: img_c is listed in two groups and
        # belongs to the first one, so "test" has img_a alone, and "val" (no such group in the file) has none.
        "groups": [{"name": "test_expert_priority", "images": 1}, {"name": "test", "images": 1},
                   {"name": "val", "images": 0}, {"name": "train", "images": 1}],
        "queue_order": ["test_expert_priority", "test", "val", "train"],
        "problems": [],
        "warnings": [VAL_IS_MISSING],
    }
    assert store.same_as(before)
    assert setup.check(PLAIN) == {"name": "plain", "images": 3, "boxes": 0, "groups": [], "queue_order": [],
                                  "problems": [], "warnings": []}


# --- the problems: each one blocks creation


def set_json(path, content):
    """A change to the fake data folder: the JSON file at ``path`` has this content."""
    return lambda data: data.json_files.__setitem__(path, content)


def set_images(folder, files):
    """A change to the fake data folder: this folder holds these pictures."""
    return lambda data: data.images.__setitem__(folder, files)


def scan_problems(*lines):
    """A change to the fake data folder: the scan of ``tiny/images`` complains with these lines."""
    return lambda data: data.scan_problems.__setitem__("tiny/images", list(lines))


def cannot_be_read(path, why):
    """A change to the fake data folder: the file cannot be read, and the system says why."""
    return lambda data: data.problems.__setitem__(path, f"{path} cannot be read: {why}")


def with_boxes(*boxes):
    """A change to the fake data folder: a boxes file in which img_a has these boxes and the others none."""
    return set_json("tiny/boxes.json", {"img_a": list(boxes), "img_b": [], "img_c": []})


def a_box(**changes):
    """The first box of img_a as the boxes file writes it, with some fields changed."""
    return {"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100, **changes}


NOT_INSIDE = "is not a path inside the data folder"

PROBLEMS = [
    # --- the name
    pytest.param({"name": "bad name!"}, None, "invalid project name 'bad name!'", id="an invalid name"),
    pytest.param({"name": "x" * 65}, None, "invalid project name", id="a name that is too long"),
    # --- the three paths, as text (the domain's rule), each one named
    pytest.param({"images_dir": "../tiny/images"}, None, f"images folder: '../tiny/images' {NOT_INSIDE}",
                 id="an images folder that goes up"),
    pytest.param({"boxes_file": "/etc/passwd"}, None, f"boxes file: '/etc/passwd' {NOT_INSIDE}",
                 id="an absolute boxes file"),
    pytest.param({"queue_file": ".hidden/splits.json"}, None, f"queue file: '.hidden/splits.json' {NOT_INSIDE}",
                 id="a hidden queue file"),
    # --- the images folder, on the disk
    pytest.param({"images_dir": "tiny/nowhere"}, None, "images folder: 'tiny/nowhere' is not a folder",
                 id="an images folder that is not there"),
    pytest.param({"images_dir": "tiny/empty"}, set_images("tiny/empty", []),
                 "images folder: 'tiny/empty' has no images (.png, .jpg or .jpeg)",
                 id="an images folder with no images"),
    pytest.param({}, cannot_be_read("tiny/images", "Permission denied"),
                 "images folder: tiny/images cannot be read: Permission denied",
                 id="an images folder that cannot be read"),
    pytest.param({}, scan_problems("tiny/images/x.png: is not a picture that can be read"),
                 "tiny/images/x.png: is not a picture that can be read", id="a file that is not a picture"),
    pytest.param({}, scan_problems("tiny/images: img_a.jpg and img_a.png would be the same image"),
                 "img_a.jpg and img_a.png would be the same image", id="two files with the same key"),
    pytest.param({}, scan_problems("tiny/images/deep.png: is a I;16 picture, with 16 bits per pixel"),
                 "with 16 bits per pixel", id="a picture with more than 8 bits"),
    # --- the boxes file: read, shape, and what is in it
    pytest.param({}, cannot_be_read("tiny/boxes.json", "Expecting value: line 1 column 2 (char 1)"),
                 "boxes file: tiny/boxes.json cannot be read", id="a boxes file that cannot be read"),
    pytest.param({"boxes_file": "tiny/nowhere.json"}, None, "boxes file: 'tiny/nowhere.json' is not a file",
                 id="a boxes file that is not there"),
    pytest.param({}, set_json("tiny/boxes.json", ["img_a"]), "tiny/boxes.json must be a JSON object",
                 id="a boxes file that is a list"),
    pytest.param({}, set_json("tiny/boxes.json", {"img_a": "none"}),
                 "tiny/boxes.json: the boxes of 'img_a' must be a list", id="the boxes of an image, not a list"),
    pytest.param({}, with_boxes("a box"), "tiny/boxes.json: a box of 'img_a' must be an object, not 'a box'",
                 id="a box that is not an object"),
    pytest.param({}, with_boxes({"xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100}),
                 "tiny/boxes.json: a box of 'img_a' needs a box_id, written as text", id="a box with no id"),
    pytest.param({}, with_boxes(a_box(box_id=7)), "needs a box_id, written as text",
                 id="a box id that is a number"),
    pytest.param({}, with_boxes(a_box(xmax="100")),
                 "tiny/boxes.json: xmax of the box 'img_a_b00' must be a whole number, not '100'",
                 id="a coordinate that is text"),
    pytest.param({}, with_boxes(a_box(ymin=50.5)),
                 "ymin of the box 'img_a_b00' must be a whole number, not 50.5",
                 id="a coordinate that is a fraction"),
    pytest.param({}, with_boxes(a_box(xmin=True)),
                 "xmin of the box 'img_a_b00' must be a whole number, not True", id="a coordinate that is true"),
    pytest.param({}, with_boxes(a_box(ymax=None)),
                 "ymax of the box 'img_a_b00' must be a whole number, not None", id="a coordinate that is missing"),
    pytest.param({}, with_boxes(a_box(), a_box(xmin=1, xmax=9)),
                 "tiny/boxes.json: the box id 'img_a_b00' is used twice, and box ids must be unique",
                 id="a box id used twice"),
    pytest.param({}, set_json("tiny/boxes.json", {"img_a": [a_box()], "img_b": [], "img_c": [a_box(xmin=1, xmax=9)]}),
                 "the box id 'img_a_b00' is used twice", id="a box id used on two images"),
    pytest.param({}, with_boxes(a_box(xmax=50)), "tiny/boxes.json: the box 'img_a_b00' is empty",
                 id="a box with no width"),
    pytest.param({}, with_boxes(a_box(ymax=40)), "the box 'img_a_b00' is empty", id="a box that is upside down"),
    pytest.param({}, with_boxes(a_box(xmax=301)),
                 "tiny/boxes.json: the box 'img_a_b00' is outside the image 'img_a', which is 300 x 200 pixels",
                 id="a box past the right edge"),
    pytest.param({}, with_boxes(a_box(ymax=201)), "outside the image 'img_a'", id="a box past the bottom edge"),
    pytest.param({}, with_boxes(a_box(xmin=-1)), "outside the image 'img_a'", id="a box past the left edge"),
    pytest.param({}, with_boxes(a_box(ymin=-5, ymax=20)), "outside the image 'img_a'", id="a box past the top edge"),
    pytest.param({}, set_json("tiny/boxes.json", {"img_a": [], "img_z": [a_box(box_id="img_z_b00"),
                                                                         a_box(box_id="img_z_b01")]}),
                 "tiny/boxes.json: 2 box(es) for the image 'img_z', which is not in the images folder",
                 id="boxes of an image that is not in the folder"),
    # --- the queue file: read, shape
    pytest.param({}, cannot_be_read("tiny/splits.json", "Expecting value"),
                 "queue file: tiny/splits.json cannot be read", id="a queue file that cannot be read"),
    pytest.param({"queue_file": "tiny/nowhere.json"}, None, "queue file: 'tiny/nowhere.json' is not a file",
                 id="a queue file that is not there"),
    pytest.param({}, set_json("tiny/splits.json", ["img_a"]), "tiny/splits.json must be a JSON object",
                 id="a queue file that is a list"),
    pytest.param({}, set_json("tiny/splits.json", {"test": "img_a"}),
                 "tiny/splits.json: the group 'test' must be a list of image ids", id="a group that is not a list"),
    pytest.param({}, set_json("tiny/splits.json", {"test": ["img_a", 7]}),
                 "the group 'test' must be a list of image ids", id="an id that is not text"),
    # an extra group the order leaves out is checked too: the project keeps the whole file
    pytest.param({"queue_order": ["test"]}, set_json("tiny/splits.json", {"test": ["img_a"], "notes": 7}),
                 "the group 'notes' must be a list of image ids", id="a group that the order does not use"),
    # --- the queue order (the domain's rule, applied to the project that would be made)
    pytest.param({"queue_order": ["test", "train", "test"]}, None,
                 "the queue order names a group more than once: 'test'", id="a queue order that repeats a group"),
    pytest.param({"queue_order": ["test", "  "]}, None, "blank group name", id="a queue order with a blank name"),
    pytest.param({"queue_order": [7]}, None, "list of group names", id="a queue order that is not text"),
    pytest.param({"queue_order": [["test"]]}, None, "list of group names", id="a queue order with a list in it"),
]


@pytest.mark.parametrize("changes, edit, expected", PROBLEMS)
def test_each_problem_blocks_creation(setup, store, data, changes, edit, expected):
    if edit is not None:
        edit(data)
    request = replace(TINY, **changes)
    before = store.copy()

    with pytest.raises(ProjectProblems) as raised:
        setup.create(request)

    problems = raised.value.report["problems"]
    assert any(expected in line for line in problems), problems
    assert store.same_as(before)                                          # not a project, not an image
    # check says the same: the report that create carries is the report of check.
    assert setup.check(request) == raised.value.report


def test_every_problem_is_listed_not_only_the_first(setup, data):
    data.scan_problems["tiny/images"] = ["tiny/images/x.png: is not a picture that can be read"]
    data.json_files["tiny/boxes.json"] = {"img_a": [a_box(xmax=301)], "img_z": [a_box(box_id="img_z_b00")]}
    data.json_files["tiny/splits.json"] = ["img_a"]

    problems = setup.check(replace(TINY, name="bad name!"))["problems"]

    # All of them, in the order of the form: the name, the images folder, the boxes file, the queue file.
    assert len(problems) == 5
    assert problems[0].startswith("invalid project name 'bad name!'")
    assert problems[1] == "tiny/images/x.png: is not a picture that can be read"
    assert problems[2] == "tiny/boxes.json: 1 box(es) for the image 'img_z', which is not in the images folder"
    assert problems[3].startswith("tiny/boxes.json: the box 'img_a_b00' is outside the image 'img_a'")
    assert problems[4].startswith("tiny/splits.json must be a JSON object")


def test_a_bad_path_does_not_hide_the_problems_of_the_other_paths(setup):
    report = setup.check(replace(TINY, images_dir="../x", boxes_file="/etc/passwd", queue_file="a//b"))
    assert [line.split(":")[0] for line in report["problems"]] == ["images folder", "boxes file", "queue file"]
    assert report["images"] == 0 and report["boxes"] == 0


def test_at_most_twenty_scan_problems_are_listed_and_then_how_many_more(setup, data):
    lines = [f"tiny/images/bad_{n:02d}.png: is not a picture that can be read" for n in range(25)]
    data.scan_problems["tiny/images"] = lines
    assert setup.check(TINY)["problems"] == lines[:20] + ["… and 5 more"]

    data.scan_problems["tiny/images"] = lines[:20]                         # exactly twenty: all of them
    assert setup.check(TINY)["problems"] == lines[:20]
    data.scan_problems["tiny/images"] = lines[:21]                         # one over: twenty, and the count
    assert setup.check(TINY)["problems"] == lines[:20] + ["… and 1 more"]


def test_the_other_lists_of_problems_are_cut_the_same_way(setup, data):
    # A boxes file made for the whole dataset, used for a folder that holds a few of its pictures.
    data.json_files["tiny/boxes.json"] = {
        "img_a": [a_box(box_id=f"img_a_b{n:02d}", xmax=301) for n in range(23)], "img_b": [], "img_c": []}
    problems = setup.check(TINY)["problems"]
    assert len(problems) == 21 and problems[-1] == "… and 3 more"
    assert all("outside the image 'img_a'" in line for line in problems[:20])


def test_a_name_taken_in_another_case_is_a_problem(setup, store):
    setup.create(TINY)
    for name in ("tiny", "TINY", "Tiny"):
        request = replace(PLAIN, name=name)
        assert setup.check(request)["problems"] == [
            f"a project named {name!r} already exists (project names are compared ignoring case)"]
        with pytest.raises(ProjectProblems):
            setup.create(request)
    assert [p.name for p in store.projects.values()] == ["tiny"]
    assert setup.check(replace(PLAIN, name="tiny2"))["problems"] == []

    # An archived project keeps its name.
    setup.update("tiny", archived=True)
    assert "already exists" in setup.check(replace(PLAIN, name="TINY"))["problems"][0]


# --- the warnings: they do not block creation


def test_warnings_do_not_block_creation(setup, store, data):
    data.json_files["tiny/splits.json"] = {
        "test_expert_priority": ["img_c"], "test": ["img_c", "img_a"] + [f"gone_{n}" for n in range(1, 8)],
        "train": ["img_b"]}
    report = setup.check(TINY)
    assert report["problems"] == []
    assert report["warnings"] == [
        VAL_IS_MISSING,
        "7 id(s) in the queue file have no image in the folder (the first 5: gone_1, gone_2, gone_3, gone_4, gone_5)"]

    # Ids without a picture take no place in the counts of the groups.
    assert [group["images"] for group in report["groups"]] == [1, 1, 0, 1]

    summary = setup.create(TINY)                                           # created all the same
    assert summary["images_total"] == 3
    assert store.project("tiny").queue_groups["test"][-1] == "gone_7"      # the file is kept as it was read

    data.json_files["tiny/splits.json"]["test"] = ["img_c", "img_a", "gone_1", "gone_2"]
    assert setup.check(replace(TINY, name="again"))["warnings"][1:] == [
        "2 id(s) in the queue file have no image in the folder (gone_1, gone_2)"]


def test_only_the_groups_of_the_queue_order_are_looked_at_for_ids_without_an_image(setup, data):
    data.json_files["tiny/splits.json"] = {"test": ["img_a"], "val": ["gone_1"], "train": ["img_b", "img_c"]}
    assert setup.check(replace(TINY, queue_order=["test", "train"]))["warnings"] == []
    assert setup.check(replace(TINY, queue_order=["test", "val", "train"]))["warnings"] == [
        "1 id(s) in the queue file have no image in the folder (gone_1)"]


def test_a_queue_order_without_a_queue_file_is_a_warning(setup):
    report = setup.check(replace(PLAIN, queue_order=["train", "test"]))
    assert report["problems"] == []
    assert report["warnings"] == ["the queue order is not used: the project has no queue file"]
    assert report["queue_order"] == ["train", "test"]
    assert report["groups"] == [{"name": "train", "images": 0}, {"name": "test", "images": 0}]


def test_images_in_no_group_are_not_a_warning(setup):
    # They are simply queued last, sorted by key; the groups of the report add up to the queued ones.
    assert setup.check(PLAIN)["warnings"] == []


# --- the queue order


def test_the_queue_order_defaults_to_the_files_group_order(setup, store, data):
    request = replace(TINY, queue_order=None)
    report = setup.check(request)
    # The order of the file, which is not the alphabetical one, nor the one PostgreSQL would give back.
    assert report["queue_order"] == ["test_expert_priority", "test", "train"]
    assert report["warnings"] == []
    assert [g["name"] for g in report["groups"]] == ["test_expert_priority", "test", "train"]

    summary = setup.create(request)
    assert summary["queue_order"] == ["test_expert_priority", "test", "train"]
    assert store.project("tiny").queue_order == ("test_expert_priority", "test", "train")
    assert summary["groups"] == ["test", "test_expert_priority", "train"]     # the groups are listed by name

    data.json_files["tiny/splits.json"] = {"zeta": ["img_a"], "alpha": ["img_b"], "mid": ["img_c"]}
    assert setup.check(replace(TINY, name="other", queue_order=None))["queue_order"] == ["zeta", "alpha", "mid"]


def test_a_queue_order_that_is_given_is_kept_even_when_it_is_empty(setup, store):
    assert setup.check(replace(TINY, queue_order=[]))["queue_order"] == []
    summary = setup.create(replace(TINY, queue_order=["train"]))
    assert summary["queue_order"] == ["train"]
    # Only "train" counts; the other groups of the file are ignored, and their images are queued last.
    assert [(t.key, t.queue_group) for t in store.queue_of("tiny")] == [
        ("img_b", "train"), ("img_a", "unqueued"), ("img_c", "unqueued")]


def test_without_a_queue_file_the_default_order_is_empty(setup):
    assert setup.check(PLAIN)["queue_order"] == []


# --------------------------------------------------------------------------- creating


def test_create_imports_images_boxes_and_the_queue(setup, store):
    summary = setup.create(ProjectRequest("tiny", "tiny/images", "tiny/boxes.json",
                                          "tiny/splits.json", TINY_QUEUE_ORDER))
    assert summary["images_total"] == 3 and summary["boxes_total"] == 3
    assert [i.key for i in store.queue_of("tiny")] == ["img_c", "img_a", "img_b"]


def test_create_returns_the_summary_of_the_new_project_and_stores_it_as_requested(setup, store, clock):
    clock.advance(90)
    summary = setup.create(TINY)

    assert summary == {
        "name": "tiny", "archived": False, "created_at": "2026-10-11T09:01:30.000+00:00",
        "images_dir": "tiny/images", "boxes_file": "tiny/boxes.json", "queue_file": "tiny/splits.json",
        "queue_order": list(TINY_QUEUE_ORDER), "groups": ["test", "test_expert_priority", "train"],
        "images_total": 3, "images_done": 0, "images_missing": 0, "boxes_total": 3, "boxes_resolved": 0,
        "annotations": 0, "last_activity": None, "can_delete": True}
    assert summary == setup.summaries()[0]

    project = store.project("tiny")
    assert (project.images_dir, project.boxes_file, project.queue_file) == (
        "tiny/images", "tiny/boxes.json", "tiny/splits.json")
    assert project.queue_order == tuple(TINY_QUEUE_ORDER) and project.queue_groups == SPLITS
    assert project.created_at == NOW + timedelta(seconds=90) and not project.archived
    assert store.catalogs[project.project_id].labels == []          # the project starts with an empty catalogue


def test_create_registers_the_images_with_their_sizes_and_places_and_the_boxes_in_file_order(setup, store):
    setup.create(TINY)
    assert [(t.key, t.file_name, t.width, t.height, t.queue_group, t.queue_rank, t.status)
            for t in store.queue_of("tiny")] == [
        ("img_c", "img_c.jpg", 300, 200, "test_expert_priority", 0, "todo"),
        ("img_a", "img_a.png", 300, 200, "test", 1, "todo"),
        ("img_b", "img_b.png", 300, 200, "train", 2, "todo")]
    assert [(b.box_id, b.bbox) for b in store.task("tiny", "img_a").boxes] == [
        ("img_a_b00", BBox(50, 50, 100, 100)), ("img_a_b01", BBox(150, 50, 200, 100))]
    assert store.task("tiny", "img_b").boxes == ()
    assert [(b.box_id, b.bbox) for b in store.task("tiny", "img_c").boxes] == [("img_c_b00", BBox(10, 10, 40, 40))]


def test_boxes_get_their_place_in_the_boxes_file_counted_over_the_whole_file(setup, data, monkeypatch):
    # The file lists img_c first: its box is the file's first, and img_a's two boxes are its second and third.
    data.json_files["tiny/boxes.json"] = {
        "img_c": [a_box(box_id="img_c_b00", xmin=10, ymin=10, xmax=40, ymax=40)],
        "img_a": [a_box(), a_box(box_id="img_a_b01", xmin=150, xmax=200)],
        "img_b": []}
    given = []
    real = FakeImageTaskRepository.add_boxes

    def spy(self, project_id, boxes):
        given.append(list(boxes))
        return real(self, project_id, boxes)

    monkeypatch.setattr(FakeImageTaskRepository, "add_boxes", spy)
    setup.create(TINY)
    assert [(b.box_id, b.image_key, b.position) for b in given[0]] == [
        ("img_c_b00", "img_c", 0), ("img_a_b00", "img_a", 1), ("img_a_b01", "img_a", 2)]


def test_create_without_boxes_or_queue_file(setup, store):
    summary = setup.create(PLAIN)
    assert (summary["boxes_file"], summary["queue_file"], summary["queue_order"], summary["groups"]) == (
        None, None, [], [])
    assert summary["images_total"] == 3 and summary["boxes_total"] == 0
    # No queue: the images come in the order of their keys, all unqueued.
    assert [(t.key, t.queue_group, t.queue_rank) for t in store.queue_of("plain")] == [
        ("img_a", "unqueued", 0), ("img_b", "unqueued", 1), ("img_c", "unqueued", 2)]
    assert not store.project("plain").has_boxes


def test_a_boxes_file_with_no_box_is_still_a_project_with_boxes(setup, store, data):
    data.json_files["tiny/boxes.json"] = {}
    setup.create(TINY)
    assert store.project("tiny").has_boxes and setup.summaries()[0]["boxes_total"] == 0


def test_two_projects_can_share_a_folder(setup, store):
    setup.create(TINY)
    setup.create(replace(PLAIN, name="again", images_dir="tiny/images"))
    assert [p.name for p in store.projects.values()] == ["tiny", "again"]


def test_create_leaves_nothing_when_it_fails_half_way(setup, store, monkeypatch):
    before = store.copy()

    def database_goes_away(self, project_id, boxes):
        raise RuntimeError("the database went away")

    monkeypatch.setattr(FakeImageTaskRepository, "add_boxes", database_goes_away)
    with pytest.raises(RuntimeError, match="went away"):
        setup.create(TINY)
    assert store.same_as(before)                  # the project and its images were added first: all undone


def test_create_examines_the_request_again_instead_of_trusting_an_earlier_check(setup, store, data):
    assert setup.check(TINY)["problems"] == []
    del data.images["tiny/images"]                # the folder goes between the check and the create
    with pytest.raises(ProjectProblems) as raised:
        setup.create(TINY)
    assert "tiny/images" in raised.value.report["problems"][0]
    assert store.projects == {}


def test_a_project_created_by_someone_else_in_the_meantime_is_a_problem_and_not_a_crash(store, data, clock):
    class RacedForTheName(FakeDataFolder):
        """While this request reads the disk, another request creates a project with the same name."""

        def scan_images(self, images_dir):
            scan = super().scan_images(images_dir)
            with FakeUnitOfWork(store) as work:
                work.projects.add(Project.new("TINY", "other/images", None, None, (), {}, NOW))
                work.commit()
            return scan

    raced = RacedForTheName(data.images, data.json_files, data.problems)
    setup = ProjectSetup(lambda: FakeUnitOfWork(store), FakeQueries(store), raced, clock)

    with pytest.raises(ProjectProblems) as raised:
        setup.create(TINY)

    assert raised.value.report["problems"] == [
        "a project named 'tiny' already exists (project names are compared ignoring case)"]
    assert raised.value.report["images"] == 3                         # the rest of the report is as check made it
    assert [p.name for p in store.projects.values()] == ["TINY"]      # the rival's, and nothing of this request
    assert store.queue_of("TINY") == []


def test_the_disk_is_read_while_no_unit_of_work_is_open(store, data, clock):
    units = WatchedUnits(store)
    units.watch(data)
    setup = ProjectSetup(units, FakeQueries(store), data, clock)

    setup.check(TINY)
    setup.create(TINY)
    assert units.open_during_reads and set(units.open_during_reads) == {0}


# --------------------------------------------------------------------------- updating


def test_update_queue_order_requeues_every_image(setup, store, data):
    setup.create(TINY)
    del data.json_files["tiny/splits.json"]            # the file is not needed: the groups were kept

    summary = setup.update("tiny", queue_order=["train", "test", "test_expert_priority"])

    assert summary["queue_order"] == ["train", "test", "test_expert_priority"]
    assert store.project("tiny").queue_order == ("train", "test", "test_expert_priority")
    assert store.project("tiny").queue_groups == SPLITS                    # as read, not touched
    assert [(t.key, t.queue_group, t.queue_rank) for t in store.queue_of("tiny")] == [
        ("img_b", "train", 0), ("img_c", "test", 1), ("img_a", "test", 2)]


def test_update_queue_order_does_not_touch_the_work_done(setup, store):
    setup.create(TINY)
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        task = work.images.get(project.project_id, "img_a", has_boxes=True)
        task.open("pai", at(1))
        draw(task, 50, 50, 100, 100)
        work.images.save(task)
        work.commit()
    before = store.task("tiny", "img_a")

    setup.update("tiny", queue_order=["train"])

    after = store.task("tiny", "img_a")
    assert (after.queue_group, after.queue_rank) == ("unqueued", 1)
    assert (after.status, after.annotator, after.opened_at, after.annotations) == (
        before.status, before.annotator, before.opened_at, before.annotations)


def test_update_refuses_a_queue_order_that_names_a_group_twice_and_changes_nothing(setup, store):
    setup.create(TINY)
    before = store.copy()
    for order in (["test", "test"], ["test", " "], "test"):
        with pytest.raises(InvalidQueueOrder):
            setup.update("tiny", queue_order=order, archived=True)
    assert store.same_as(before)                     # not even the archiving that came with it


def test_archive_and_unarchive(setup, store):
    setup.create(TINY)
    assert setup.update("tiny", archived=True)["archived"] is True
    assert store.project("tiny").archived
    assert setup.update("tiny", archived=True)["archived"] is True          # twice is once
    assert setup.update("tiny", archived=False)["archived"] is False
    assert not store.project("tiny").archived
    # Archiving changes nothing but the flag: the queue order and the places are as they were.
    assert store.project("tiny").queue_order == tuple(TINY_QUEUE_ORDER)
    assert [t.key for t in store.queue_of("tiny")] == ["img_c", "img_a", "img_b"]


def test_archived_projects_are_still_listed_for_the_admin(setup):
    setup.create(TINY)
    setup.create(PLAIN)
    setup.update("plain", archived=True)
    assert [(s["name"], s["archived"]) for s in setup.summaries()] == [("plain", True), ("tiny", False)]


def test_an_update_that_asks_for_nothing_changes_nothing(setup, store):
    created = setup.create(TINY)
    before = store.copy()
    assert setup.update("tiny") == created
    assert store.same_as(before)


def test_update_and_the_other_writes_to_a_project_that_is_not_there(setup):
    for call in (lambda: setup.update("nothing", archived=True), lambda: setup.refresh("nothing"),
                 lambda: setup.delete("nothing")):
        with pytest.raises(UnknownProject):
            call()


def test_a_project_is_found_by_its_exact_name(setup):
    setup.create(TINY)
    with pytest.raises(UnknownProject):
        setup.update("TINY", archived=True)


# --------------------------------------------------------------------------- refreshing


def test_refresh_adds_new_images_flags_missing_ones_and_requeues(setup, store, data):
    setup.create(PLAIN)                                  # img_a, img_b, img_c: ranks 0, 1, 2 (no queue file)
    with FakeUnitOfWork(store) as work:                  # work in progress that a refresh must leave alone
        project = work.lock_project("plain")
        task = work.images.get(project.project_id, "img_a", has_boxes=False)
        task.open("pai", at(1))
        work.images.save(task)
        work.commit()

    # The folder changes: img_b's file has gone, and a new picture, img_0, has arrived.
    data.images["plain/images"] = [ImageFile("img_0", "img_0.png", 40, 30), ImageFile("img_a", "img_a.png", 300, 200),
                                   ImageFile("img_c", "img_c.jpg", 300, 200)]

    result = setup.refresh("plain")

    # img_0 is one new image; img_b is the one missing; img_0 sorts before the others, so all three that
    # were registered move up one place in the queue.
    assert result == {"added": 1, "missing": 1, "requeued": 3, "problems": []}
    assert [(t.key, t.queue_rank, t.file_missing) for t in store.queue_of("plain")] == [
        ("img_0", 0, False), ("img_a", 1, False), ("img_b", 2, True), ("img_c", 3, False)]
    new = store.task("plain", "img_0")
    assert (new.file_name, new.width, new.height, new.status, new.queue_group) == (
        "img_0.png", 40, 30, "todo", "unqueued")
    kept = store.task("plain", "img_a")
    assert (kept.status, kept.annotator, kept.opened_at) == ("in_progress", "pai", at(1))    # the work is untouched
    assert setup.summaries()[0]["images_missing"] == 1 and setup.summaries()[0]["images_total"] == 4

    # The file of img_b comes back: the flag goes, and nothing else changes.
    data.images["plain/images"].append(ImageFile("img_b", "img_b.png", 300, 200))
    assert setup.refresh("plain") == {"added": 0, "missing": 0, "requeued": 0, "problems": []}
    assert not store.task("plain", "img_b").file_missing


def test_a_second_refresh_with_nothing_new_changes_nothing(setup, store):
    setup.create(TINY)
    before = store.copy()
    # The answer always has its four keys: "problems" is an empty list when no file was skipped (ruling R11).
    assert setup.refresh("tiny") == {"added": 0, "missing": 0, "requeued": 0, "problems": []}
    assert store.same_as(before)


def test_refresh_skips_a_file_that_cannot_be_read_and_reports_it(setup, store, data):
    setup.create(PLAIN)
    # broken.png is in the folder, but the scan could not read it: it is reported, and is not an image.
    data.scan_problems["plain/images"] = ["plain/images/broken.png: is not a picture that can be read"]

    result = setup.refresh("plain")

    assert result == {"added": 0, "missing": 0, "requeued": 0,
                      "problems": ["plain/images/broken.png: is not a picture that can be read"]}
    assert [t.key for t in store.queue_of("plain")] == ["img_a", "img_b", "img_c"]

    # Once the file is mended, the next refresh adds it.
    data.scan_problems.clear()
    data.images["plain/images"].append(ImageFile("broken", "broken.png", 10, 10))
    assert setup.refresh("plain") == {"added": 1, "missing": 0, "requeued": 3, "problems": []}
    assert store.task("plain", "broken").width == 10


def test_refresh_lists_at_most_twenty_problems(setup, data):
    setup.create(PLAIN)
    lines = [f"plain/images/bad_{n:02d}.png: is not a picture that can be read" for n in range(30)]
    data.scan_problems["plain/images"] = lines
    assert setup.refresh("plain")["problems"] == lines[:20] + ["… and 10 more"]


def test_refresh_does_not_let_a_new_file_take_the_place_of_a_registered_one_and_says_so(setup, store, data):
    setup.create(PLAIN)
    # img_a.png was replaced by img_a.jpg: the same key, another file.
    data.images["plain/images"][0] = ImageFile("img_a", "img_a.jpg", 300, 200)

    result = setup.refresh("plain")

    assert result == {"added": 0, "missing": 1, "requeued": 0, "problems": [
        "plain/images/img_a.jpg: its id 'img_a' belongs to the registered file img_a.png, so it is not added"]}
    assert store.task("plain", "img_a").file_name == "img_a.png" and store.task("plain", "img_a").file_missing


def test_refresh_follows_a_rewritten_queue_file(setup, store, data):
    # v1's ruling R10: the queue follows the queue file if it is regenerated, and the work is not touched.
    setup.create(TINY)
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        task = work.images.get(project.project_id, "img_c", has_boxes=True)
        task.open("pai", at(1))
        task.decide_box("img_c_b00", "wrong_box", None, "pai", at(2))
        task.finish("pai", at(3))
        work.images.save(task)
        work.commit()
    done = store.task("tiny", "img_c")

    # The file is made again: img_b first, then img_a, and img_c is not in the priority list any more.
    data.json_files["tiny/splits.json"] = {"test_expert_priority": ["img_b", "img_a"], "train": ["img_c"]}
    result = setup.refresh("tiny")

    assert result == {"added": 0, "missing": 0, "requeued": 3, "problems": []}     # every image changed group or rank
    assert [(t.key, t.queue_group, t.queue_rank) for t in store.queue_of("tiny")] == [
        ("img_b", "test_expert_priority", 0), ("img_a", "test_expert_priority", 1), ("img_c", "train", 2)]
    project = store.project("tiny")
    assert project.queue_groups == {"test_expert_priority": ["img_b", "img_a"], "train": ["img_c"]}
    assert project.queue_order == tuple(TINY_QUEUE_ORDER)                      # the order is the project's own
    assert setup.summaries()[0]["groups"] == ["test_expert_priority", "train"]
    after = store.task("tiny", "img_c")
    assert (after.status, after.annotator, after.opened_at, after.done_at, after.latest_decisions) == (
        done.status, done.annotator, done.opened_at, done.done_at, done.latest_decisions)
    assert after.status == "done"


def test_refresh_counts_an_image_as_requeued_when_only_its_group_changes(setup, store, data):
    setup.create(TINY)
    # img_a keeps its rank (1) but moves from "test" to "train"; img_b and img_c stay exactly where they were.
    data.json_files["tiny/splits.json"] = {"test_expert_priority": ["img_c"], "train": ["img_a", "img_b"]}
    assert setup.refresh("tiny")["requeued"] == 1
    assert [(t.key, t.queue_group, t.queue_rank) for t in store.queue_of("tiny")] == [
        ("img_c", "test_expert_priority", 0), ("img_a", "train", 1), ("img_b", "train", 2)]


def test_refresh_of_a_project_without_a_queue_file_keeps_its_groups_empty(setup, store):
    setup.create(PLAIN)
    setup.refresh("plain")
    assert store.project("plain").queue_groups == {} and store.project("plain").queue_file is None


def test_refresh_with_a_queue_file_that_cannot_be_used_changes_nothing(setup, store, data):
    setup.create(TINY)
    data.images["tiny/images"].append(ImageFile("img_d", "img_d.png", 30, 20))      # a refresh would add this
    before = store.copy()
    for spoil in (lambda: data.json_files.__setitem__("tiny/splits.json", ["img_a"]),
                  lambda: data.json_files.__setitem__("tiny/splits.json", {"test": "img_a"}),
                  lambda: data.problems.__setitem__("tiny/splits.json", "tiny/splits.json cannot be read: boom"),
                  lambda: (data.problems.clear(), data.json_files.pop("tiny/splits.json"))):
        spoil()
        with pytest.raises(ProjectProblems) as raised:
            setup.refresh("tiny")
        assert raised.value.report["name"] == "tiny"
        assert "tiny/splits.json" in raised.value.report["problems"][0]
        assert store.same_as(before)                                         # not even the new image


def test_refresh_of_a_folder_that_cannot_be_read_changes_nothing(setup, store, data):
    setup.create(TINY)
    before = store.copy()
    del data.images["tiny/images"]
    with pytest.raises(InvalidPath, match="tiny/images"):
        setup.refresh("tiny")
    assert store.same_as(before)                 # the project is not told that every file has gone


def test_refresh_looks_at_the_disk_before_it_takes_the_lock(store, data, clock):
    units = WatchedUnits(store)
    setup = ProjectSetup(units, FakeQueries(store), data, clock)
    setup.create(TINY)
    units.watch(data)

    setup.refresh("tiny")

    # The scan and the queue file were both read, and no unit of work (no transaction, no lock) was open.
    assert units.open_during_reads == [0, 0]


def test_a_refresh_that_fails_half_way_changes_nothing(setup, store, data, monkeypatch):
    setup.create(PLAIN)
    data.images["plain/images"].append(ImageFile("img_d", "img_d.png", 30, 20))
    before = store.copy()

    def fail(self, project_id, missing):
        raise RuntimeError("the database went away")

    monkeypatch.setattr(FakeImageTaskRepository, "set_file_missing", fail)
    with pytest.raises(RuntimeError, match="went away"):
        setup.refresh("plain")
    assert store.same_as(before)                 # the new image was added before the failure: undone with it


def test_refresh_works_on_an_archived_project(setup, store, data):
    setup.create(PLAIN)
    setup.update("plain", archived=True)
    data.images["plain/images"].append(ImageFile("img_d", "img_d.png", 30, 20))
    assert setup.refresh("plain")["added"] == 1 and store.project("plain").archived


# --------------------------------------------------------------------------- deleting


@pytest.mark.parametrize("work", ["an annotation", "a deleted annotation", "a verdict on a box"])
def test_delete_is_refused_while_the_project_has_work(setup, store, work):
    setup.create(TINY)
    do_some_work(store, work)
    before = store.copy()

    with pytest.raises(ProjectHasWork):
        setup.delete("tiny")

    assert store.same_as(before)
    assert [s["can_delete"] for s in setup.summaries()] == [False]      # the screen did not offer Delete either


def test_delete_of_an_empty_project(setup, store):
    created = setup.create(TINY)
    setup.create(PLAIN)

    deleted = setup.delete("tiny")

    assert deleted == created                                # the summary, as the screen last showed it
    assert [s["name"] for s in setup.summaries()] == ["plain"]
    assert store.queue_of("plain") != [] and [p.name for p in store.projects.values()] == ["plain"]
    assert len(store.catalogs) == 1 and set(store.images) == set(store.projects)       # nothing of tiny is left
    setup.create(TINY)                                       # and its name is free again


# --------------------------------------------------------------------------- listing


def test_summaries_are_sorted_by_name(setup):
    for name in ("tiny", "plain", "Zeta", "alpha"):
        setup.create(replace(PLAIN, name=name))
    # By the codes of the characters, as v1 and the database sort: the capital letter first.
    assert [s["name"] for s in setup.summaries()] == ["Zeta", "alpha", "plain", "tiny"]


def test_there_are_no_summaries_before_there_are_projects(setup):
    assert setup.summaries() == []

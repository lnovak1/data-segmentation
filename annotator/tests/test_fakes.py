"""Tests for tests/fakes.py: the in-memory fakes of the application's ports.

The use cases are tested against these fakes, and not against PostgreSQL (``test_application_*.py``),
so a fake is worth having only if it behaves like the real thing wherever a use case could tell the
difference. These tests pin that down, in eight groups:

* **The ports.** Each fake has every method of its port, with the same parameters: nothing checks a
  Protocol while the program runs, and a fake that drifted would make the use cases pass their tests
  and fail in production. (The SQL classes have the same check in ``test_infrastructure_repositories.py``.)
* **The unit of work.** It works on a copy of the store taken when it begins; ``commit`` makes the copy
  the store's, and leaving without a commit, or by an error, drops it. The numbers of projects and images
  are never given twice, even after a rollback (they come from sequences, which are not rolled back).
  Once the ``with`` block has ended, the unit of work and its repositories cannot be used.
* **Copies.** A repository hands out copies and keeps copies, as a database does, so a use case that
  changes a project and forgets to save it does not pass its test by luck.
* **The save contract.** Saving a task numbers its annotations, gives each drawing a mask number and
  clears its notes. That rule is written once, in ``domain_support.FakeRepository``, and the fake
  delegates to it.
* **The lock rule.** Every use case that writes locks its project first (spec 4.6). The real unit of work
  cannot enforce it, but the fake can: a write to a project that was not locked fails the test. A commit
  ends the lock, as it ends the real transaction, so a write after a commit must lock again.
* **The queries and the data folder.** ``FakeQueries`` is computed with the domain's own rules; one
  test runs the same day's work through the fakes and through PostgreSQL and compares every answer.
* **The export.** ``FakeExportReader`` answers with the snapshot it was given, and ``FakeExportStore`` names the
  files as the real store does (``-2``, ``-3``... for a name that is taken) and never overwrites.
* **The backups.** ``FakeBackupRunner`` writes its dump where it is told and, like the real runner, never overwrites
  a file; it notes everything it is asked, in order, and can be told that a server holds the lock or that it fails.

What the fakes cannot show: they give each unit of work a snapshot, and two units open together do not
wait for each other. Waiting for the lock, and the isolation of PostgreSQL, are tested with the real
unit of work (``test_infrastructure_unit_of_work.py``).
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from annotator.application.errors import ImageFileMissing, UnknownExport, UnreadableImage, UnsupportedImage
from annotator.application.errors import BackupFailed
from annotator.application.ports import (
    BackupRunner,
    Clock,
    DataFolder,
    DisplayImages,
    ExportReader,
    ExportSnapshot,
    ExportStore,
    FolderScan,
    ImageFile,
    ImageTaskRepository,
    LabelCatalogRepository,
    NewBox,
    NewImage,
    ProjectRepository,
    Queries,
    RegisteredImage,
    UnitOfWork,
)
from annotator.domain.errors import (
    InvalidPath,
    ProjectExists,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownProject,
)
from annotator.domain.geometry import BBox
from annotator.domain.projects import Project
from annotator.domain.queue import QueuePosition
from annotator.infrastructure.png_codec import decode_mask_png

from domain_support import NOW, at, draw, rectangle
from fakes import (  # noqa: F401  (clock, data and store are pytest fixtures)
    FakeBackupRunner,
    FakeDataFolder,
    FakeDisplayImages,
    FakeExportReader,
    FakeExportStore,
    FakeImageTaskRepository,
    FakeLabelCatalogRepository,
    FakeProjectRepository,
    FakeQueries,
    FakeUnitOfWork,
    FixedClock,
    clock,
    data,
    seeded,
    store,
    tiny_data_folder,
)
from persistence_support import (  # noqa: F401  (queries and unit_of_work are pytest fixtures)
    TINY_QUEUE_ORDER,
    add_labels,
    queries,
    seed_plain,
    seed_tiny,
    unit_of_work,
)
from port_support import assert_has_every_method


def json_time(seconds):
    """The moment ``seconds`` after 09:00:00 UTC, as the JSON answers write it."""
    return f"2026-10-11T09:00:{seconds:02d}.000+00:00"


# --------------------------------------------------------------------------- the ports


@pytest.mark.parametrize("port, fake", [
    (ProjectRepository, FakeProjectRepository),
    (LabelCatalogRepository, FakeLabelCatalogRepository),
    (ImageTaskRepository, FakeImageTaskRepository),
    (UnitOfWork, FakeUnitOfWork),
    (Queries, FakeQueries),
    (DataFolder, FakeDataFolder),
    (DisplayImages, FakeDisplayImages),
    (ExportReader, FakeExportReader),
    (ExportStore, FakeExportStore),
    (BackupRunner, FakeBackupRunner),
    (Clock, FixedClock),
], ids=lambda kind: kind.__name__)
def test_each_fake_has_every_method_of_its_port(port, fake):
    assert_has_every_method(port, fake)


# --------------------------------------------------------------------------- the unit of work


def test_a_unit_of_work_that_is_not_committed_leaves_the_store_as_it_was(store):
    with FakeUnitOfWork(store) as work:
        seed_tiny(work)
        assert [p.name for p in work.projects.list(include_archived=True)] == ["tiny"]     # it sees its own work
    assert store.projects == {} and store.catalogs == {} and store.images == {}


def test_an_error_in_the_block_discards_what_was_not_committed_and_is_not_swallowed(store):
    with pytest.raises(RuntimeError, match="boom"):
        with FakeUnitOfWork(store) as work:
            seed_tiny(work)
            work.commit()                       # committed...
            work.projects.add(Project.new("plain", "plain/images", None, None, (), {}, NOW))
            raise RuntimeError("boom")          # ...and then an error: only what came after the commit is lost
    assert [p.name for p in store.projects.values()] == ["tiny"]


def test_commit_keeps_the_changes_and_what_comes_after_it_needs_another_commit(store):
    seeded(store)
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        project.archive()
        work.projects.save(project)
        work.commit()
        assert store.project("tiny").archived                         # kept
        work.lock_project("tiny")                                      # the commit ended the lock: lock again
        project.unarchive()
        work.projects.save(project)                                    # after the commit, and not committed
    assert store.project("tiny").archived

    with FakeUnitOfWork(store) as work:                                # a unit of work can be used after a commit
        project = work.lock_project("tiny")
        project.unarchive()
        work.projects.save(project)
        work.commit()
        work.lock_project("tiny")
        work.projects.save(project)
        work.commit()
    assert not store.project("tiny").archived


def test_a_unit_of_work_does_not_see_changes_made_to_the_store_after_it_began(store):
    # Each unit of work works on a snapshot. (PostgreSQL's READ COMMITTED would show the later change;
    # the use cases never rely on it, because every writer to a project takes its lock first.)
    seeded(store)
    with FakeUnitOfWork(store) as work:
        with FakeUnitOfWork(store) as other:
            project = other.lock_project("plain")
            project.archive()
            other.projects.save(project)
            other.commit()
        assert not work.projects.get("plain").archived
    assert store.project("plain").archived


def test_the_store_can_say_whether_it_changed(store):
    seeded(store)
    before = store.copy()
    assert store.same_as(before)
    with FakeUnitOfWork(store) as work:                                # a unit of work that commits nothing
        work.projects.add(Project.new("later", "later/images", None, None, (), {}, NOW))
    assert store.same_as(before)
    with FakeUnitOfWork(store) as work:
        work.projects.add(Project.new("later", "later/images", None, None, (), {}, NOW))
        work.commit()
    assert not store.same_as(before)


# --------------------------------------------------------------------------- copies


def test_what_a_repository_hands_out_is_a_copy_so_a_change_that_is_not_saved_is_not_kept(store):
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        project.archive()                                              # no projects.save
        task = work.images.get(tiny_id, "img_a", has_boxes=True)
        task.open("pai", at(1))                                        # no images.save
        catalog = work.labels.get(tiny_id)
        catalog.create("Cárie", "pai", NOW)                            # no labels.save
        work.commit()
    assert not store.project("tiny").archived
    assert store.task("tiny", "img_a").status == "todo"
    assert store.catalogs[tiny_id].labels == []


def test_what_a_repository_is_given_is_kept_as_a_copy(store):
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        task = work.images.get(tiny_id, "img_a", has_boxes=True)
        task.open("pai", at(1))
        work.images.save(task)
        project.archive()
        work.projects.save(project)
        task.skip("pai", at(2))                                        # changed again after the save
        project.unarchive()
        work.commit()
    assert store.task("tiny", "img_a").status == "in_progress"         # as saved, not as it is now
    assert store.project("tiny").archived


def test_a_task_comes_back_with_the_boxes_flag_of_its_project_and_its_boxes_in_file_order(store):
    tiny_id, plain_id = seeded(store)
    with FakeUnitOfWork(store) as work:
        tiny = work.images.get(tiny_id, "img_a", has_boxes=True)
        assert tiny.has_boxes and [box.box_id for box in tiny.boxes] == ["img_a_b00", "img_a_b01"]
        plain = work.images.get(plain_id, "img_a", has_boxes=False)
        assert not plain.has_boxes and plain.boxes == ()
        with pytest.raises(UnknownImage):
            work.images.get(tiny_id, "img_z", has_boxes=True)
        with pytest.raises(UnknownImage):
            work.images.get(plain_id + 100, "img_a", has_boxes=True)         # a project that does not exist


# --------------------------------------------------------------------------- the repositories


def test_a_project_name_is_unique_ignoring_case_and_the_unit_of_work_goes_on(store):
    seeded(store)
    with FakeUnitOfWork(store) as work:
        with pytest.raises(ProjectExists):
            work.projects.add(Project.new("TINY", "other/images", None, None, (), {}, NOW))
        work.projects.add(Project.new("other", "other/images", None, None, (), {}, NOW))     # still usable
        work.commit()
    assert [p.name for p in store.projects.values()] == ["tiny", "plain", "other"]


def test_adding_a_project_numbers_it_makes_its_label_catalogue_and_returns_it(store):
    with FakeUnitOfWork(store) as work:
        project = Project.new("tiny", "tiny/images", None, None, (), {}, NOW)
        returned = work.projects.add(project)
        assert returned is project and project.project_id == 1
        assert work.labels.get(1).labels == [] and work.labels.get(1).labels_created == 0
        assert work.images.registered(1) == {}
        with pytest.raises(LookupError):
            work.labels.get(2)
        assert work.projects.add(Project.new("other", "o/images", None, None, (), {}, NOW)).project_id == 2


def test_projects_are_found_by_their_exact_name_and_listed_by_name(store):
    with FakeUnitOfWork(store) as work:
        for name in ("tiny", "Zeta", "alpha"):
            work.projects.add(Project.new(name, f"{name}/images", None, None, (), {}, NOW))
        assert work.projects.get("tiny").name == "tiny"
        with pytest.raises(UnknownProject):
            work.projects.get("TINY")                                  # exact: case counts
        with pytest.raises(UnknownProject):
            work.projects.lock("nothing")
        # By the codes of the characters, as Python's sorted and PostgreSQL's COLLATE "C" do: capitals first.
        assert [p.name for p in work.projects.list(include_archived=False)] == ["Zeta", "alpha", "tiny"]


def test_archived_projects_are_listed_only_when_asked(store):
    seeded(store)
    with FakeUnitOfWork(store) as work:
        plain = work.lock_project("plain")
        plain.archive()
        work.projects.save(plain)
        assert [p.name for p in work.projects.list(include_archived=False)] == ["tiny"]
        assert [p.name for p in work.projects.list(include_archived=True)] == ["plain", "tiny"]


def test_deleting_a_project_takes_what_it_owns_with_it(store):
    tiny_id, plain_id = seeded(store)
    with FakeUnitOfWork(store) as work:
        work.projects.delete(work.lock_project("tiny"))
        work.commit()
    assert list(store.projects) == [plain_id]
    with FakeUnitOfWork(store) as work:
        assert work.images.registered(tiny_id) == {}
        with pytest.raises(LookupError):
            work.labels.get(tiny_id)
        assert len(work.images.registered(plain_id)) == 3


def test_registered_images_are_listed_in_the_order_of_the_queue_with_their_places(store):
    tiny_id, plain_id = seeded(store)
    with FakeUnitOfWork(store) as work:
        registered = work.images.registered(tiny_id)
        assert list(registered) == ["img_c", "img_a", "img_b"]
        assert registered["img_c"] == RegisteredImage(
            "img_c", "img_c.jpg", QueuePosition("test_expert_priority", 0), False)
        assert list(work.images.registered(plain_id)) == ["img_a", "img_b", "img_c"]    # unqueued: by key


def test_saving_queue_positions_moves_the_named_images_and_only_them(store):
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        work.projects.save_queue_positions(tiny_id, {"img_b": QueuePosition("test_expert_priority", 0),
                                                     "no_such_image": QueuePosition("x", 9)})   # nothing to move
        registered = work.images.registered(tiny_id)
        assert {key: image.position for key, image in registered.items()} == {
            "img_b": QueuePosition("test_expert_priority", 0),          # moved
            "img_c": QueuePosition("test_expert_priority", 0),          # as it was
            "img_a": QueuePosition("test", 1)}
        assert list(registered) == ["img_b", "img_c", "img_a"]          # by rank, and by key when ranks are equal


def test_set_file_missing_takes_the_whole_set_as_the_answer(store):
    tiny_id, _ = seeded(store)

    def missing(work):
        return [key for key, image in work.images.registered(tiny_id).items() if image.file_missing]

    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        work.images.set_file_missing(tiny_id, ["img_a", "img_b"])
        assert sorted(missing(work)) == ["img_a", "img_b"]
        work.images.set_file_missing(tiny_id, {"img_c"})               # the flags of the others are cleared
        assert missing(work) == ["img_c"]
        work.images.set_file_missing(tiny_id, [])
        assert missing(work) == []


def test_boxes_are_added_in_the_order_of_the_file_and_none_if_one_is_wrong(store):
    with FakeUnitOfWork(store) as work:
        project = work.projects.add(Project.new("tiny", "tiny/images", "tiny/boxes.json", None, (), {}, NOW))
        pid = project.project_id
        work.images.add_images(pid, [NewImage("a", "a.png", 100, 80, QueuePosition("unqueued", 0))])
        with pytest.raises(UnknownImage):
            work.images.add_boxes(pid, [NewBox("a_b0", "a", BBox(0, 0, 10, 10), 0),
                                        NewBox("z_b0", "z", BBox(0, 0, 10, 10), 1)])
        assert work.images.get(pid, "a", has_boxes=True).boxes == ()                  # not even the good one
        work.images.add_boxes(pid, [NewBox("a_b1", "a", BBox(20, 20, 30, 30), 5),
                                    NewBox("a_b0", "a", BBox(0, 0, 10, 10), 2)])
        assert [b.box_id for b in work.images.get(pid, "a", has_boxes=True).boxes] == ["a_b0", "a_b1"]
        with pytest.raises(ValueError, match="already has an image 'a'"):
            work.images.add_images(pid, [NewImage("a", "a.png", 100, 80, QueuePosition("unqueued", 0))])


def test_a_new_image_starts_with_no_work(store):
    seeded(store)
    task = store.task("tiny", "img_b")
    assert (task.status, task.annotator, task.opened_at, task.done_at, task.skipped_at,
            task.active_seconds, task.file_missing) == ("todo", None, None, None, None, 0.0, False)
    assert (task.key, task.file_name, task.width, task.height) == ("img_b", "img_b.png", 300, 200)
    assert (task.queue_group, task.queue_rank) == ("train", 2) and task.annotations == []


# --------------------------------------------------------------------------- saving a task


def test_saving_a_task_numbers_its_annotations_and_gives_each_drawing_a_mask_and_clears_the_notes(store):
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        task = work.images.get(tiny_id, "img_a", has_boxes=True)
        first = draw(task, 50, 50, 100, 100, label_id=1)
        second = draw(task, 150, 50, 200, 100, label_id=2)
        work.images.save(task)

        assert (first.annotation_id, second.annotation_id) == (1, 2)
        assert first.mask_id is not None and second.mask_id is not None and first.mask_id != second.mask_id
        assert first.pending_versions == [] and second.pending_versions == []

        # A new version that only changes the label keeps the drawing's mask; one that draws again has its own.
        drawn = first.mask_id
        task.update_annotation(1, 1, "pai", at(2), label_id=2)
        work.images.save(task)
        assert first.mask_id == drawn and first.version == 2
        task.update_annotation(1, 2, "pai", at(3), mask=rectangle(60, 60, 90, 90))
        work.images.save(task)
        assert first.mask_id not in (drawn, second.mask_id) and first.version == 3
        work.commit()
    assert [a.annotation_id for a in store.task("tiny", "img_a").annotations] == [1, 2]


def test_numbers_are_not_given_again_after_a_unit_of_work_is_rolled_back(store):
    # Like a database sequence: a number taken in a transaction that is rolled back is gone for good.
    # (The numbers cannot be copied with the store, so they are not rolled back with it.)
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as work:                                   # rolled back
        work.lock_project("tiny")
        task = work.images.get(tiny_id, "img_a", has_boxes=True)
        annotation = draw(task, 50, 50, 100, 100)
        assert annotation.annotation_id is None                           # not numbered until it is saved
        work.images.save(task)
        assert annotation.annotation_id == 1
    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        task = work.images.get(tiny_id, "img_a", has_boxes=True)
        assert task.annotations == []                                     # the first one was rolled back
        annotation = draw(task, 50, 50, 100, 100)
        work.images.save(task)
        assert annotation.annotation_id == 2
        work.commit()


def image_numbers(work, project_id):
    """The numbers of the three images of the tiny dataset in a project, as ``seed_tiny`` registered them."""
    return [work.images.get(project_id, key, has_boxes=True).image_id for key in ("img_a", "img_b", "img_c")]


def test_project_and_image_numbers_are_not_given_again_after_a_rollback(store):
    # The same rule for the other numbers a database gives (identity columns): a number taken in a
    # transaction that is rolled back is gone for good. The counters live outside the copy that a unit
    # of work throws away, or a project made after a rollback would be "project 1" twice.
    with FakeUnitOfWork(store) as work:                                   # rolled back
        first = seed_tiny(work)
        first_images = image_numbers(work, first.project_id)
    with FakeUnitOfWork(store) as work:
        second = seed_tiny(work)
        second_images = image_numbers(work, second.project_id)
        work.commit()
    assert (first.project_id, second.project_id) == (1, 2)
    assert (first_images, second_images) == ([1, 2, 3], [4, 5, 6])
    assert store.project("tiny").project_id == 2


def test_a_refused_project_uses_up_its_number_as_a_refused_insert_does(store):
    # PostgreSQL takes the number before it looks at the unique rule, and a refused INSERT does not give it back.
    seeded(store)                                                          # tiny is 1, plain is 2
    with FakeUnitOfWork(store) as work:
        with pytest.raises(ProjectExists):
            work.projects.add(Project.new("TINY", "other/images", None, None, (), {}, NOW))     # would be 3
        assert work.projects.add(Project.new("other", "other/images", None, None, (), {}, NOW)).project_id == 4


def test_saving_an_image_that_is_not_there_is_refused(store):
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        task = work.images.get(tiny_id, "img_a", has_boxes=True)
        task.image_id = 999
        with pytest.raises(UnknownImage):
            work.images.save(task)


def test_lookups_are_scoped_to_their_project(store):
    tiny_id, plain_id = seeded(store)
    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        task = work.images.get(tiny_id, "img_a", has_boxes=True)
        draw(task, 50, 50, 100, 100, client_uuid="u1")
        work.images.save(task)
        task.delete_annotation(1, 1, "pai", at(1))
        work.images.save(task)

        assert work.images.find_by_client_uuid(tiny_id, "u1") == ("img_a", 1)
        assert work.images.find_by_client_uuid(tiny_id, "other") is None
        assert work.images.find_by_client_uuid(plain_id, "u1") is None
        assert work.images.image_of_annotation(tiny_id, 1) == "img_a"
        with pytest.raises(UnknownAnnotation):
            work.images.image_of_annotation(plain_id, 1)
        assert work.images.image_of_box(tiny_id, "img_c_b00") == "img_c"
        with pytest.raises(UnknownBox):
            work.images.image_of_box(plain_id, "img_c_b00")
        assert work.images.count_label_uses(tiny_id, 1) == 1         # the deleted annotation still counts
        assert work.images.count_label_uses(tiny_id, 2) == 0
        assert work.images.count_label_uses(plain_id, 1) == 0
        assert work.images.project_has_work(tiny_id) and not work.images.project_has_work(plain_id)


def test_a_verdict_on_a_box_is_work(store):
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        assert not work.images.project_has_work(tiny_id)
        task = work.images.get(tiny_id, "img_c", has_boxes=True)
        task.decide_box("img_c_b00", "wrong_box", "artefact", "pai", at(1))
        work.images.save(task)
        assert work.images.project_has_work(tiny_id)


# --------------------------------------------------------------------------- the lock rule

WRITES = ["projects.save", "projects.delete", "projects.save_queue_positions", "labels.save",
          "images.add_images", "images.add_boxes", "images.set_file_missing", "images.save"]


def writes(work, project):
    """Every method that writes, as ``{name: a call of it}``, for the project (a copy the unit of work gave)."""
    pid = project.project_id
    task = work.images.get(pid, "img_a", has_boxes=True)
    return {
        "projects.save": lambda: work.projects.save(project),
        "projects.delete": lambda: work.projects.delete(project),
        "projects.save_queue_positions": lambda: work.projects.save_queue_positions(pid, {}),
        "labels.save": lambda: work.labels.save(work.labels.get(pid)),
        "images.add_images": lambda: work.images.add_images(pid, []),
        "images.add_boxes": lambda: work.images.add_boxes(pid, []),
        "images.set_file_missing": lambda: work.images.set_file_missing(pid, []),
        "images.save": lambda: work.images.save(task),
    }


@pytest.mark.parametrize("method", WRITES)
def test_a_write_to_a_project_that_is_not_locked_fails_the_test(store, method):
    seeded(store)
    with FakeUnitOfWork(store) as work:
        project = work.projects.get("tiny")              # reading needs no lock...
        call = writes(work, project)[method]
        with pytest.raises(AssertionError, match=r"lock_project"):      # ...writing does
            call()
        work.lock_project("tiny")
        call()                                           # and with the lock it goes through


def test_the_lock_is_the_lock_of_one_project_only(store):
    seeded(store)
    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        plain = work.projects.get("plain")
        with pytest.raises(AssertionError, match="lock_project"):
            work.projects.save(plain)


def test_a_project_that_is_added_is_locked_by_being_added(store):
    # Nobody else can see the new row until the commit, so there is nobody to wait for.
    with FakeUnitOfWork(store) as work:
        project = work.projects.add(Project.new("tiny", "tiny/images", None, None, (), {}, NOW))
        work.images.add_images(project.project_id, [NewImage("a", "a.png", 10, 10, QueuePosition("unqueued", 0))])
        work.images.set_file_missing(project.project_id, ["a"])


def test_the_lock_does_not_outlive_the_unit_of_work(store):
    seeded(store)
    with FakeUnitOfWork(store) as work:
        work.lock_project("tiny")
        work.commit()
    with FakeUnitOfWork(store) as work:
        with pytest.raises(AssertionError, match="lock_project"):
            work.projects.save(work.projects.get("tiny"))


def test_lock_project_is_unknown_for_a_name_that_is_not_there(store):
    with FakeUnitOfWork(store) as work:
        with pytest.raises(UnknownProject):
            work.lock_project("tiny")


@pytest.mark.parametrize("method", WRITES)
def test_a_commit_lets_the_lock_go_so_the_next_write_must_lock_again(store, method):
    # In PostgreSQL the lock of a row lasts as long as the transaction, and commit() ends it. The next
    # statement starts a new transaction, which holds no lock until it asks for one.
    seeded(store)
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        call = writes(work, project)[method]
        work.commit()
        with pytest.raises(AssertionError, match="lock_project"):        # the lock went with the transaction...
            call()
        work.lock_project("tiny")                                       # ...so a write after a commit locks again
        call()


def test_a_project_added_in_a_unit_of_work_is_not_locked_once_that_is_committed(store):
    with FakeUnitOfWork(store) as work:
        project = work.projects.add(Project.new("tiny", "tiny/images", None, None, (), {}, NOW))
        work.commit()
        with pytest.raises(AssertionError, match="lock_project"):
            work.images.add_images(project.project_id, [NewImage("a", "a.png", 10, 10, QueuePosition("unqueued", 0))])


# --------------------------------------------------------------------------- after the with block


def after_the_block(store):
    """A unit of work that has ended, with what it gave out: ``(work, project, task)``, all of them used inside."""
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        task = work.images.get(tiny_id, "img_a", has_boxes=True)
    return work, project, task


USES_AFTER_THE_BLOCK = {
    "projects.get": lambda work, project, task: work.projects.get("tiny"),
    "projects.list": lambda work, project, task: work.projects.list(include_archived=True),
    "projects.lock": lambda work, project, task: work.projects.lock("tiny"),
    "projects.save": lambda work, project, task: work.projects.save(project),
    "labels.get": lambda work, project, task: work.labels.get(project.project_id),
    "labels.save": lambda work, project, task: work.labels.save(work.labels.get(project.project_id)),
    "images.registered": lambda work, project, task: work.images.registered(project.project_id),
    "images.get": lambda work, project, task: work.images.get(project.project_id, "img_a", has_boxes=True),
    "images.save": lambda work, project, task: work.images.save(task),
    "images.count_label_uses": lambda work, project, task: work.images.count_label_uses(project.project_id, 1),
    "lock_project": lambda work, project, task: work.lock_project("tiny"),
    "commit": lambda work, project, task: work.commit(),
}


@pytest.mark.parametrize("use", USES_AFTER_THE_BLOCK)
def test_nothing_can_be_done_with_a_unit_of_work_once_its_with_block_has_ended(store, use):
    # The real one is closed for good (its repositories would start a transaction that nobody ends): a use
    # case that keeps a repository past the block, or commits after it, must fail its test and not pass by luck.
    work, project, task = after_the_block(store)
    with pytest.raises(RuntimeError, match="not open"):
        USES_AFTER_THE_BLOCK[use](work, project, task)


def test_a_write_to_a_unit_of_work_that_has_ended_says_it_is_closed_and_not_that_it_is_unlocked(store):
    seeded(store)
    with FakeUnitOfWork(store) as work:
        pass                                                              # it never locked anything
    with pytest.raises(RuntimeError, match="not open"):
        work.images.set_file_missing(1, [])


def test_a_repository_of_an_earlier_unit_of_work_is_not_usable_in_a_later_one(store):
    tiny_id, _ = seeded(store)
    with FakeUnitOfWork(store) as earlier:
        kept = earlier.images
    with FakeUnitOfWork(store) as later:
        assert later.images.registered(tiny_id)                           # its own repository works...
        with pytest.raises(RuntimeError, match="not open"):
            kept.registered(tiny_id)                                      # ...the one it kept does not


def test_the_changes_of_a_unit_of_work_that_has_ended_cannot_be_committed_late(store):
    seeded(store)
    with FakeUnitOfWork(store) as work:
        project = work.lock_project("tiny")
        project.archive()
        work.projects.save(project)
    with pytest.raises(RuntimeError, match="not open"):
        work.commit()
    assert not store.project("tiny").archived


# --------------------------------------------------------------------------- the queries

# The day's work that both kinds of unit of work are put through. Only the methods of the ports are
# used, so the same function runs on the fakes and on PostgreSQL. Times are seconds after 09:00:00.
#
#   tiny: Cárie, Restauração and Outro are created. img_a is opened at 1 s, drawn on in both its boxes
#         (label 1 at 2 s, label 2 at 3 s) and finished at 4 s. img_c is opened at 5 s, its box is flagged
#         wrong at 6 s, and it is finished at 7 s. img_b is skipped at 8 s.
#   plain: img_b is opened at 9 s, and the file of img_c has gone.


def a_busy_day(work):
    tiny, plain = seed_tiny(work), seed_plain(work)
    add_labels(work, tiny, "Cárie", "Restauração", "Outro")

    task = work.images.get(tiny.project_id, "img_a", has_boxes=True)
    task.open("pai", at(1))
    draw(task, 50, 50, 100, 100, label_id=1, now=at(2))
    draw(task, 150, 50, 200, 100, label_id=2, now=at(3))
    task.finish("pai", at(4))
    work.images.save(task)

    task = work.images.get(tiny.project_id, "img_c", has_boxes=True)
    task.open("pai", at(5))
    task.decide_box("img_c_b00", "wrong_box", "artefact", "pai", at(6))
    task.finish("pai", at(7))
    work.images.save(task)

    task = work.images.get(tiny.project_id, "img_b", has_boxes=True)
    task.skip("pai", at(8))
    work.images.save(task)

    task = work.images.get(plain.project_id, "img_b", has_boxes=False)
    task.open("pai", at(9))
    work.images.save(task)
    work.images.set_file_missing(plain.project_id, ["img_c"])


def answers(queries):
    """Every answer of the queries about that day, for both projects, in one dictionary."""
    return {
        "progress": [queries.progress(1), queries.progress(2)],
        "work_queue": [queries.work_queue(1), queries.work_queue(2)],
        "review_list": [queries.review_list(1), queries.review_list(2)],
        "label_listing": [queries.label_listing(1), queries.label_listing(2)],
        "mask_png": queries.mask_png(1, 1),
        "project_summaries": queries.project_summaries(),
    }


def test_the_fake_queries_answer_by_the_rules_of_the_domain(store):
    with FakeUnitOfWork(store) as work:
        a_busy_day(work)
        work.commit()
    found = answers(FakeQueries(store))

    assert found["progress"] == [
        {"images_total": 3, "images_done": 2, "boxes_total": 3, "boxes_resolved": 3},
        {"images_total": 3, "images_done": 0, "boxes_total": 0, "boxes_resolved": 0}]
    # Only img_b is left in tiny (skipped). In plain, img_b is open and keeps its place by rank.
    assert found["work_queue"] == [["img_b"], ["img_a", "img_b", "img_c"]]
    # The one finished last first.
    assert found["review_list"] == [[{"image_id": "img_c", "done_at": json_time(7)},
                                     {"image_id": "img_a", "done_at": json_time(4)}], []]
    # The label used last first, then the older one, and the unused one at the end.
    assert found["label_listing"][0] == [
        {"label_id": 2, "name": "Restauração", "color": "#3cb44b", "n_uses": 1},
        {"label_id": 1, "name": "Cárie", "color": "#e6194b", "n_uses": 1},
        {"label_id": 3, "name": "Outro", "color": "#ffe119", "n_uses": 0}]
    assert found["label_listing"][1] == []

    png, box = found["mask_png"]
    assert box == BBox(50, 50, 100, 100)
    assert decode_mask_png(png).shape == (50, 50) and decode_mask_png(png).all()

    plain, tiny = found["project_summaries"]                  # "plain" sorts before "tiny"
    assert tiny == {
        "name": "tiny", "archived": False, "created_at": json_time(0),
        "images_dir": "tiny/images", "boxes_file": "tiny/boxes.json", "queue_file": "tiny/splits.json",
        "queue_order": list(TINY_QUEUE_ORDER),
        # The names of the queue file's groups sorted, although the file lists them in another order.
        "groups": ["test", "test_expert_priority", "train"],
        "images_total": 3, "images_done": 2, "images_missing": 0, "boxes_total": 3, "boxes_resolved": 3,
        "annotations": 2, "last_activity": json_time(8), "can_delete": False}
    assert plain == {
        "name": "plain", "archived": False, "created_at": json_time(0),
        "images_dir": "plain/images", "boxes_file": None, "queue_file": None, "queue_order": [], "groups": [],
        "images_total": 3, "images_done": 0, "images_missing": 1, "boxes_total": 0, "boxes_resolved": 0,
        "annotations": 0, "last_activity": json_time(9), "can_delete": True}


def test_the_fake_queries_see_only_what_is_committed(store):
    seeded(store)
    queries = FakeQueries(store)
    with FakeUnitOfWork(store) as work:
        work.projects.add(Project.new("later", "later/images", None, None, (), {}, NOW))
        # Another connection would not see the new project yet either.
        assert [s["name"] for s in queries.project_summaries()] == ["plain", "tiny"]
        work.commit()
    assert [s["name"] for s in queries.project_summaries()] == ["later", "plain", "tiny"]


def test_the_fake_queries_know_nothing_of_a_project_that_is_not_there(store):
    queries = FakeQueries(store)
    assert queries.progress(9) == {"images_total": 0, "images_done": 0, "boxes_total": 0, "boxes_resolved": 0}
    assert queries.work_queue(9) == [] and queries.review_list(9) == [] and queries.label_listing(9) == []
    with pytest.raises(UnknownAnnotation):
        queries.mask_png(9, 1)
    assert queries.project_summaries() == []


def test_the_fake_queries_answer_like_the_sql_queries(store, unit_of_work, queries):
    # The same day's work, put through the fakes and through PostgreSQL, must be answered the same way.
    # This is what keeps the fake queries from drifting away from the real ones.
    with FakeUnitOfWork(store) as work:
        a_busy_day(work)
        work.commit()
    with unit_of_work() as work:
        a_busy_day(work)
        work.commit()
    assert answers(FakeQueries(store)) == answers(queries)


# --------------------------------------------------------------------------- the data folder


def test_the_fake_folder_lists_scans_reads_and_reports(data):
    assert data.listing() == {
        "folders": [{"path": "plain/images", "images": 3}, {"path": "tiny/images", "images": 3}],
        "json_files": ["tiny/boxes.json", "tiny/splits.json"]}
    assert data.scan_images("tiny/images") == FolderScan(
        images=[ImageFile("img_a", "img_a.png", 300, 200), ImageFile("img_b", "img_b.png", 300, 200),
                ImageFile("img_c", "img_c.jpg", 300, 200)], problems=[])
    assert data.read_json("tiny/splits.json") == {
        "test_expert_priority": ["img_c"], "test": ["img_c", "img_a"], "train": ["img_b"]}
    assert data.folder_problem("tiny/images") is None


def test_the_fake_folder_refuses_what_is_not_there_as_the_real_one_does(data):
    with pytest.raises(InvalidPath, match="tiny/nowhere"):
        data.scan_images("tiny/nowhere")
    with pytest.raises(InvalidPath, match="tiny/nowhere.json"):
        data.read_json("tiny/nowhere.json")
    assert "tiny/nowhere" in data.folder_problem("tiny/nowhere")


def test_a_test_can_break_the_fake_folder_in_each_of_the_ways_the_real_one_breaks(data):
    data.problems["tiny/images"] = "'tiny/images' cannot be read: Permission denied"
    assert data.folder_problem("tiny/images") == "'tiny/images' cannot be read: Permission denied"
    with pytest.raises(InvalidPath, match="Permission denied"):
        data.scan_images("tiny/images")

    data.problems["tiny/boxes.json"] = "tiny/boxes.json cannot be read: Expecting value"
    with pytest.raises(ValueError, match="Expecting value"):
        data.read_json("tiny/boxes.json")

    data.scan_problems["plain/images"] = ["plain/images/x.png: is not a picture that can be read"]
    assert data.scan_images("plain/images").problems == ["plain/images/x.png: is not a picture that can be read"]


def test_the_fake_folder_hands_out_copies_and_a_test_can_change_its_disk(data):
    data.read_json("tiny/splits.json")["train"].append("img_z")
    assert data.read_json("tiny/splits.json")["train"] == ["img_b"]
    data.scan_images("tiny/images").images.pop()
    assert len(data.scan_images("tiny/images").images) == 3
    data.images["plain/images"].append(ImageFile("img_d", "img_d.png", 300, 200))      # the test changes the "disk"
    assert len(data.scan_images("plain/images").images) == 4


def test_a_folder_without_images_is_not_listed(data):
    data.images["empty"] = []
    assert [folder["path"] for folder in data.listing()["folders"]] == ["plain/images", "tiny/images"]


def test_the_tiny_folder_is_the_dataset_of_devdata():
    boxes = tiny_data_folder().read_json("tiny/boxes.json")
    assert list(boxes) == ["img_a", "img_b", "img_c"]
    assert boxes["img_a"] == [{"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100},
                              {"box_id": "img_a_b01", "xmin": 150, "ymin": 50, "xmax": 200, "ymax": 100}]
    assert boxes["img_b"] == []


# --------------------------------------------------------------------------- the display images


def test_the_fake_display_images_answer_with_the_path_of_the_cache_layout_and_note_the_call(store):
    # No picture is made. The path has the real adapter's layout, <cache>/<project_id>/<image_id>-<fingerprint>.png,
    # with a fixed stand-in for the fingerprint of the original, which the fake has no file to take from.
    tiny_id, _ = seeded(store)
    display = FakeDisplayImages(Path("/cache"))
    task = store.task("tiny", "img_b")
    assert display.display_png(store.project("tiny"), task) == Path(
        f"/cache/{tiny_id}/{task.image_id}-{FakeDisplayImages.FINGERPRINT}.png")
    assert display.calls == [("tiny", "img_b")]
    display.display_png(store.project("tiny"), store.task("tiny", "img_a"))
    assert display.calls == [("tiny", "img_b"), ("tiny", "img_a")]


@pytest.mark.parametrize("error", [ImageFileMissing("tiny/images/img_a.png"), UnreadableImage(), UnsupportedImage()],
                         ids=lambda error: type(error).__name__)
def test_a_test_can_make_the_fake_display_images_fail_for_one_image(store, error):
    seeded(store)
    display = FakeDisplayImages()
    display.problems[("tiny", "img_a")] = error
    with pytest.raises(type(error)):
        display.display_png(store.project("tiny"), store.task("tiny", "img_a"))
    assert display.display_png(store.project("tiny"), store.task("tiny", "img_b"))        # the others go on
    assert display.calls == [("tiny", "img_a"), ("tiny", "img_b")]                    # the failed call is noted too


# --------------------------------------------------------------------------- the export


def empty_snapshot(name):
    project = Project.new(name, f"{name}/images", None, None, (), {}, NOW)
    return ExportSnapshot(project=project, include_unfinished=False, labels=(), images=(), annotations=())


def test_the_fake_export_reader_answers_with_its_snapshot_and_knows_only_its_projects():
    snapshot = empty_snapshot("tiny")
    reader = FakeExportReader({"tiny": snapshot})

    assert reader.read("tiny", include_unfinished=True) is snapshot
    assert (reader.exists("tiny"), reader.exists("TINY"), reader.exists("plain")) == (True, False, False)
    with pytest.raises(UnknownProject):
        reader.read("plain", include_unfinished=False)
    assert reader.calls == [("tiny", True), ("plain", False)]                  # the failed call is noted too


def test_the_fake_export_store_names_files_as_the_real_one_and_never_overwrites():
    store = FakeExportStore()

    first = store.write("tiny", {"n": 1}, NOW)
    second = store.write("tiny", {"n": 2}, NOW)
    other = store.write("plain", {"n": 3}, NOW)

    assert (first["file"], second["file"], other["file"]) == (
        "tiny-coco-20261011-090000Z.json", "tiny-coco-20261011-090000Z-2.json", "plain-coco-20261011-090000Z.json")
    assert first["created_at"] == "2026-10-11T09:00:00.000+00:00"
    assert store.files["tiny"][first["file"]][0] == {"n": 1}                  # the first is as it was
    assert [item["file"] for item in store.list("tiny")] == [second["file"], first["file"]]     # newest first
    assert store.list("nothing") == []
    assert store.path("tiny", second["file"]).name == second["file"]
    with pytest.raises(UnknownExport):
        store.path("plain", second["file"])                                   # another project's file


def test_the_fake_export_store_can_be_told_to_fail():
    store = FakeExportStore()
    store.failure = OSError("disk")

    with pytest.raises(OSError, match="disk"):
        store.write("tiny", {}, NOW)

    assert store.written == [] and store.files == {}


# --------------------------------------------------------------------------- the backups


def test_the_fake_backup_runner_writes_its_dump_where_it_is_told_and_never_overwrites(tmp_path):
    runner = FakeBackupRunner()
    target = tmp_path / "backups" / "manual-20261012-181500Z.dump"                    # the folder is not there yet

    runner.dump(target)

    assert target.read_bytes() == runner.content and runner.dumped == [target]
    with pytest.raises(FileExistsError):                                           # as the real runner does
        runner.dump(target)
    assert target.read_bytes() == runner.content and runner.dumped == [target]        # as it was; the failed call is not a dump


def test_the_fake_backup_runner_notes_what_it_is_asked_in_order(tmp_path):
    runner = FakeBackupRunner()
    runner.dump(tmp_path / "a.dump")
    with runner.hold_server_lock() as free:
        runner.restore(tmp_path / "a.dump")

    assert free is True and runner.restored == [tmp_path / "a.dump"]
    assert runner.events == ["dump a.dump", "lock", "restore a.dump", "unlock"]


def test_the_fake_server_lock_is_free_unless_a_test_says_that_a_server_runs():
    runner = FakeBackupRunner()
    assert runner.server_running() is False
    with runner.hold_server_lock() as free:
        assert free is True

    runner.running = True

    assert runner.server_running() is True
    with runner.hold_server_lock() as free:
        assert free is False
    assert runner.events == ["lock", "unlock", "lock refused"]                  # nothing to let go of when it was refused


def test_the_fake_server_lock_is_let_go_when_the_block_fails():
    runner = FakeBackupRunner()

    with pytest.raises(RuntimeError):
        with runner.hold_server_lock():
            raise RuntimeError("the server stopped")

    assert runner.events == ["lock", "unlock"]


def test_the_fake_backup_runner_holds_a_project_unless_a_test_says_the_database_is_empty():
    runner = FakeBackupRunner()
    assert runner.holds_a_project() is True                                      # most tests are about a database with work

    runner.has_project = False

    assert runner.holds_a_project() is False
    assert runner.events == []                                                   # a question is not an event


def test_the_fake_backup_runner_can_be_told_that_the_question_fails():
    runner = FakeBackupRunner()
    runner.project_check_failure = OSError("the database does not answer")

    with pytest.raises(OSError, match="does not answer"):
        runner.holds_a_project()


def test_the_fake_backup_runner_can_be_told_to_fail_in_a_dump_or_in_a_restore(tmp_path):
    runner = FakeBackupRunner()
    runner.dump_failure = BackupFailed("the backup could not be made: pg_dump is not installed")

    with pytest.raises(BackupFailed, match="not installed"):
        runner.dump(tmp_path / "a.dump")
    runner.restore(tmp_path / "a.dump")                                         # a restore is another failure to tell

    runner.dump_failure, runner.restore_failure = None, BackupFailed("the backup could not be put back: no")
    runner.dump(tmp_path / "b.dump")
    with pytest.raises(BackupFailed, match="put back"):
        runner.restore(tmp_path / "b.dump")

    assert runner.dumped == [tmp_path / "b.dump"] and runner.restored == [tmp_path / "a.dump"]
    assert [path.name for path in tmp_path.iterdir()] == ["b.dump"]               # a failed dump writes nothing


def test_something_can_happen_in_the_fake_runner_just_before_a_dump(tmp_path):
    # How a test makes another writer take the name between the look and the write.
    runner = FakeBackupRunner()
    runner.before_dump = lambda target: target.write_bytes(b"somebody else")

    with pytest.raises(FileExistsError):
        runner.dump(tmp_path / "a.dump")

    assert (tmp_path / "a.dump").read_bytes() == b"somebody else" and runner.dumped == []


# --------------------------------------------------------------------------- the clock


def test_the_fixed_clock_says_the_same_moment_until_it_is_advanced(clock):
    assert clock.now() == NOW and clock.now() == NOW
    clock.advance(90)
    assert clock.now() == NOW + timedelta(seconds=90)
    clock.advance(0.5)
    assert clock.now() == NOW + timedelta(seconds=90.5)


def test_the_fixed_clock_refuses_a_moment_without_a_time_zone():
    with pytest.raises(ValueError, match="time zone"):
        FixedClock(datetime(2026, 10, 11, 9, 0, 0))
    assert FixedClock(datetime(2026, 10, 11, 9, 0, 0, tzinfo=timezone.utc)).now().utcoffset() == timedelta(0)

"""Tests for annotator.application.expert: the rules that every use case of the expert's work follows.

The expert's work is done by three services: ``LabelService`` (the labels), ``ImageWork`` (the images and their
status) and ``Annotating`` (the drawings, and the verdicts on boxes). Each has tests of its own
(``test_application_labels.py``, ``test_application_work.py`` and ``test_application_annotating.py``). What they
share is tested here, once, over *every* use case in two tables, ``READS`` and ``WRITES``, so that a use case
that forgets a rule cannot pass for lack of a test of its own:

* **The project.** A use case starts by finding the project it is asked about. One that does not exist, or that
  is archived, is ``UnknownProject`` (v1's 404 ``unknown_project``; an archived project is hidden from the expert,
  plan decision 5); one whose images folder cannot be read is ``ProjectBroken`` (404 ``project_broken``). The
  other projects are not affected.
* **The lock.** A use case that writes takes its project's lock before it reads anything (spec 4.6), and one
  that only reads takes no lock and writes nothing.
* **Committing.** A change that is carried out is kept; one that is refused leaves nothing behind. The errors of
  the domain and of the application reach the caller as they were raised.
* **Projects apart.** The numbers and ids of one project mean nothing in another.
* **Real requests at the same moment.** Two tests send two requests together over PostgreSQL: two creates of
  the same label, and the same drawing sent twice. They are why the lock comes first.
* **The real adapters.** The last test puts the same day's work through the use cases over the fakes and over
  PostgreSQL, a real data folder and real display pictures, and compares every answer: the fakes are the
  contract the other tests rely on, and this is what keeps them from drifting away from the real thing.

Every call of the tables is a good call on the tiny project once ``world`` has been made (two labels, and a drawing
of the first), so a test that expects a call to fail knows that it fails for the reason it names.
"""

import time
from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from threading import Barrier

import pytest
from PIL import Image

from annotator.application.errors import CropTooLarge, LabelTaken, LabelTooSimilar, ProjectBroken
from annotator.application.projects import ProjectRequest
from annotator.devdata import make_dev_files
from annotator.domain.errors import (
    EmptyMask,
    InvalidLabelName,
    InvalidMask,
    LabelInUse,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownLabel,
    UnknownProject,
    UnresolvedBoxes,
    VersionConflict,
)
from annotator.infrastructure.data_folder import LocalDataFolder
from annotator.infrastructure.display_images import CachedDisplayImages
from annotator.infrastructure.unit_of_work import SqlUnitOfWork

from application_support import (  # noqa: F401  (projects and use_cases are pytest fixtures)
    RecordedUnits,
    UseCases,
    blank_png,
    draw,
    png_of,
    projects,
    use_cases,
)
from domain_support import NOW
from fakes import FakeDisplayImages, FakeStore, FixedClock, clock, data, display, store  # noqa: F401  (fixtures)
from persistence_support import TINY_QUEUE_ORDER, queries, seed_tiny, unit_of_work  # noqa: F401  (pytest fixtures)


@pytest.fixture
def world(use_cases, projects):
    """The tiny project at work: two labels, and a drawing of the first on img_a (annotation 1, in img_a_b00)."""
    use_cases.labels.create("tiny", "Cárie", "pai")                       # label 1
    use_cases.labels.create("tiny", "Restauração", "pai")                 # label 2: nothing uses it
    draw(use_cases.annotating, 1, 50, 50, 100, 100)                       # annotation 1


# Every use case that only reads, as a function of the use cases (UseCases) and of the name of the project.
READS = {
    "labels.list": lambda s, p: s.labels.list(p),
    "work.queue": lambda s, p: s.work.queue(p),
    "work.review": lambda s, p: s.work.review(p),
    "work.image": lambda s, p: s.work.image(p, "img_a"),
    "work.original_size": lambda s, p: s.work.original_size(p, "img_a"),
    "work.display_png": lambda s, p: s.work.display_png(p, "img_a"),
    "annotating.mask_png": lambda s, p: s.annotating.mask_png(p, 1),
}

# Every use case that writes. Each one changes something that is kept.
WRITES = {
    "labels.create": lambda s, p: s.labels.create(p, "Outro", "pai"),
    "labels.rename": lambda s, p: s.labels.rename(p, 2, "Restauração dentária"),
    "labels.delete": lambda s, p: s.labels.delete(p, 2),
    "work.open": lambda s, p: s.work.open(p, "img_b", "pai"),
    "work.skip": lambda s, p: s.work.skip(p, "img_b", "pai"),
    "work.finish": lambda s, p: s.work.finish(p, "img_b", "pai"),
    "work.heartbeat": lambda s, p: s.work.heartbeat(p, "img_b", 5.0),
    "annotating.create": lambda s, p: draw(s.annotating, 1, 60, 60, 80, 80, project=p, image="img_b"),
    "annotating.update": lambda s, p: s.annotating.update(p, 1, "pai", base_version=1, unsure=True),
    "annotating.delete": lambda s, p: s.annotating.delete(p, 1, 1, "pai"),
    "annotating.set_links": lambda s, p: s.annotating.set_links(p, 1, 1, [], "pai"),
    "annotating.decide_box": lambda s, p: s.annotating.decide_box(p, "img_c_b00", "wrong_box", None, "pai"),
}

USES = {**READS, **WRITES}

# Requests that the use case refuses, and the error it refuses them with. Nothing may be saved.
REFUSED = {
    "a stale version on update": (lambda s: s.annotating.update("tiny", 1, "pai", base_version=9, unsure=True),
                                  VersionConflict),
    "a stale version on delete": (lambda s: s.annotating.delete("tiny", 1, 9, "pai"), VersionConflict),
    "a stale version on set_links": (lambda s: s.annotating.set_links("tiny", 1, 9, [], "pai"), VersionConflict),
    "a box of another image in set_links": (lambda s: s.annotating.set_links("tiny", 1, 1, ["img_c_b00"], "pai"),
                                            UnknownBox),
    "a label that does not exist on create": (lambda s: draw(s.annotating, 99, 60, 60, 80, 80), UnknownLabel),
    "a label that does not exist on update": (
        lambda s: s.annotating.update("tiny", 1, "pai", base_version=1, label_id=99), UnknownLabel),
    "a stale version together with a label that does not exist": (
        lambda s: s.annotating.update("tiny", 1, "pai", base_version=9, label_id=99), VersionConflict),
    "a drawing with nothing inside the image": (lambda s: draw(s.annotating, 1, 1000, 1000, 1020, 1020), EmptyMask),
    "a mask that is not a png": (lambda s: s.annotating.create(
        "tiny", "img_a", "pai", client_uuid="x", mask_png=b"nope", offset_xy=(0, 0), label_id=1), InvalidMask),
    "a drawing larger than the display image": (lambda s: s.annotating.create(
        "tiny", "img_a", "pai", client_uuid="x", mask_png=blank_png(301, 10), offset_xy=(0, 0), label_id=1),
                                                CropTooLarge),
    "an annotation that does not exist": (
        lambda s: s.annotating.update("tiny", 99, "pai", base_version=1, unsure=True), UnknownAnnotation),
    "a box that does not exist": (lambda s: s.annotating.decide_box("tiny", "nope", "wrong_box", None, "pai"),
                                  UnknownBox),
    "an image with a box that is not settled": (lambda s: s.work.finish("tiny", "img_a", "pai"), UnresolvedBoxes),
    "an image that does not exist": (lambda s: s.work.open("tiny", "img_zz", "pai"), UnknownImage),
    "a label name that is taken": (lambda s: s.labels.create("tiny", "cárie", "pai"), LabelTaken),
    "a label name that is too close": (lambda s: s.labels.create("tiny", "Caries", "pai"), LabelTooSimilar),
    "a label name that is empty": (lambda s: s.labels.create("tiny", "  ", "pai"), InvalidLabelName),
    "a rename to a name that is taken": (lambda s: s.labels.rename("tiny", 2, "Cárie"), LabelTaken),
    "a label that is in use": (lambda s: s.labels.delete("tiny", 1), LabelInUse),
}


# --------------------------------------------------------------------------- the calls themselves


@pytest.mark.parametrize("use", USES)
def test_every_call_of_the_tables_is_a_good_call_on_a_healthy_project(world, use_cases, use):
    # So that the tests below fail for the reason they name and not because a call was wrong.
    assert USES[use](use_cases, "tiny") is not None


# --------------------------------------------------------------------------- finding the project


@pytest.mark.parametrize("use", USES)
def test_a_project_that_does_not_exist_is_unknown(world, use_cases, store, use):
    before = store.copy()
    with pytest.raises(UnknownProject) as error:
        USES[use](use_cases, "nowhere")
    assert error.value.name == "nowhere" and store.same_as(before)


@pytest.mark.parametrize("use", USES)
def test_an_archived_project_is_unknown(world, use_cases, store, use):
    use_cases.setup.update("tiny", archived=True)                         # hidden from the expert, not deleted
    before = store.copy()

    with pytest.raises(UnknownProject) as error:
        USES[use](use_cases, "tiny")

    assert error.value.name == "tiny" and store.same_as(before)
    use_cases.setup.update("tiny", archived=False)                        # and it is back as it was
    assert USES[use](use_cases, "tiny") is not None


@pytest.mark.parametrize("use", USES)
def test_a_project_whose_folder_cannot_be_read_is_broken(world, use_cases, store, data, use):
    reason = "'tiny/images' cannot be read: Permission denied"
    data.problems["tiny/images"] = reason
    before = store.copy()

    with pytest.raises(ProjectBroken) as error:
        USES[use](use_cases, "tiny")

    assert (error.value.name, error.value.reason) == ("tiny", reason)
    assert str(error.value) == f"the project 'tiny' cannot be used: {reason}"
    assert store.same_as(before)
    del data.problems["tiny/images"]                                     # the folder is back: so is the project
    assert USES[use](use_cases, "tiny") is not None


def test_a_broken_project_does_not_stop_the_others(world, use_cases, data):
    data.problems["tiny/images"] = "'tiny/images' is not a folder in the data folder"
    assert use_cases.labels.list("plain") == []
    assert use_cases.work.queue("plain")["next"] == ["img_a", "img_b", "img_c"]
    with pytest.raises(ProjectBroken):
        use_cases.labels.list("tiny")


def test_the_name_of_a_project_is_looked_up_as_it_is_written(world, use_cases):
    for name in ("TINY", "Tiny", " tiny", "tiny/", "../tiny", ""):
        with pytest.raises(UnknownProject):
            use_cases.labels.list(name)


# --------------------------------------------------------------------------- the lock


@pytest.mark.parametrize("use", WRITES)
def test_every_write_takes_the_project_lock_before_anything_else(world, store, data, clock, display, use):
    recorded = RecordedUnits(store)

    WRITES[use](UseCases(store, data, clock, display, units=recorded), "tiny")

    assert recorded.writing, "the use case wrote nothing"
    for calls in recorded.writing:                          # a drawing reads in one unit and writes in another
        assert calls[0] == "projects.lock", calls


@pytest.mark.parametrize("use", READS)
def test_a_read_takes_no_lock_and_writes_nothing(world, store, data, clock, display, use):
    recorded = RecordedUnits(store)
    before = store.copy()

    READS[use](UseCases(store, data, clock, display, units=recorded), "tiny")

    assert recorded.writing == []
    assert all("projects.lock" not in calls for calls in recorded.units)
    assert store.same_as(before)


def test_listing_the_projects_takes_no_lock_and_writes_nothing(world, store, data, clock, display):
    recorded = RecordedUnits(store)
    before = store.copy()

    UseCases(store, data, clock, display, units=recorded).work.projects()

    assert recorded.writing == [] and store.same_as(before)
    assert all("projects.lock" not in calls for calls in recorded.units)


# --------------------------------------------------------------------------- committing


@pytest.mark.parametrize("use", WRITES)
def test_a_successful_change_is_committed(world, use_cases, store, use):
    before = store.copy()
    WRITES[use](use_cases, "tiny")
    assert not store.same_as(before)


@pytest.mark.parametrize("case", REFUSED)
def test_a_refused_change_saves_nothing(world, use_cases, store, case):
    call, error = REFUSED[case]
    before = store.copy()

    with pytest.raises(error):                                           # the error reaches the caller as it was raised
        call(use_cases)

    assert store.same_as(before)


# --------------------------------------------------------------------------- projects apart


def test_the_numbers_and_ids_of_one_project_mean_nothing_in_another(world, use_cases):
    # tiny has the labels 1 and 2, the annotation 1 and the box img_a_b00. plain has none of them.
    with pytest.raises(UnknownAnnotation):
        use_cases.annotating.update("plain", 1, "pai", base_version=1, unsure=True)
    with pytest.raises(UnknownAnnotation):
        use_cases.annotating.mask_png("plain", 1)
    with pytest.raises(UnknownAnnotation):
        use_cases.annotating.delete("plain", 1, 1, "pai")
    with pytest.raises(UnknownLabel):
        use_cases.labels.rename("plain", 1, "outro")
    with pytest.raises(UnknownLabel):
        use_cases.labels.delete("plain", 1)
    with pytest.raises(UnknownLabel):
        draw(use_cases.annotating, 1, 60, 60, 80, 80, project="plain")
    with pytest.raises(UnknownBox):
        use_cases.annotating.decide_box("plain", "img_a_b00", "wrong_box", None, "pai")

    assert use_cases.labels.list("plain") == []
    assert use_cases.work.image("plain", "img_a")["annotations"] == []
    assert len(use_cases.labels.list("tiny")) == 2                         # and tiny kept its own


# --------------------------------------------------------------------------- real requests at the same moment


class SlowToCommit(SqlUnitOfWork):
    """A unit of work that dawdles before it commits, holding the project's lock meanwhile.

    So a second request is sure to arrive while the first still has the lock: if the second does not wait for it,
    it reads what the first has not yet committed, and the test sees the mistake.
    """

    def commit(self):
        time.sleep(0.2)
        super().commit()


def at_the_same_moment(*jobs):
    """Run each job in a thread of its own, all starting together; return what each gave, or the error it raised."""
    start = Barrier(len(jobs))

    def run(job):
        start.wait(5)
        return job()

    pool = ThreadPoolExecutor(len(jobs))
    futures = [pool.submit(run, job) for job in jobs]
    done, not_done = wait(futures, timeout=20)
    pool.shutdown(wait=False)
    assert not not_done, "a request is still waiting: is a lock held for ever?"
    return [future.exception() or future.result() for future in futures]


@pytest.fixture
def real_use_cases(db, unit_of_work, queries, data, clock, display):
    """The use cases over PostgreSQL, with units of work that are slow to commit, and the project ``tiny`` there."""
    with unit_of_work() as uow:
        seed_tiny(uow)
        uow.commit()
    return UseCases(None, data, clock, display, units=partial(SlowToCommit, db), queries=queries)


def test_two_requests_to_create_the_same_label_at_the_same_moment_give_one_label_and_one_refusal(real_use_cases):
    # v1: two_requests_cannot_both_create_the_same_label. If each request looked at the labels before waiting for the
    # other, both would find none and both would make label 1, and the second would fail on the database's unique
    # rule with an error that means nothing to the expert. With the lock first, the second waits, then sees the
    # label and is told that the name is taken.
    labels = real_use_cases.labels

    outcomes = at_the_same_moment(lambda: labels.create("tiny", "Cárie", "pai"),
                                  lambda: labels.create("tiny", "Cárie", "pai"))

    created = [outcome for outcome in outcomes if isinstance(outcome, dict)]
    refused = [outcome for outcome in outcomes if isinstance(outcome, LabelTaken)]
    assert len(created) == 1 and len(refused) == 1, outcomes
    assert refused[0].label == created[0]
    assert labels.list("tiny") == created


def test_the_same_drawing_sent_twice_at_the_same_moment_is_one_annotation(real_use_cases):
    # The reason client_uuid is looked up under the lock: a Save that is tapped twice sends two requests together.
    label = real_use_cases.labels.create("tiny", "Cárie", "pai")
    annotating = real_use_cases.annotating

    outcomes = at_the_same_moment(
        lambda: draw(annotating, label["label_id"], 50, 50, 100, 100, client_uuid="the-same"),
        lambda: draw(annotating, label["label_id"], 50, 50, 100, 100, client_uuid="the-same"))

    assert all(isinstance(outcome, dict) for outcome in outcomes), outcomes     # neither was refused
    assert outcomes[0] == outcomes[1] and outcomes[0]["annotation_id"] == 1     # both got the one annotation
    assert [a["annotation_id"] for a in real_use_cases.work.image("tiny", "img_a")["annotations"]] == [1]


# --------------------------------------------------------------------------- the real adapters


def a_days_work(use_cases, clock):
    """A day of the expert's work on ``tiny``, as the answers its use cases gave (and the errors they raised).

    Only calls of the use cases are made, so the same function runs over the fakes and over PostgreSQL. The clock
    is moved at the same places on both sides, so that the times agree.
    """
    s, answers = use_cases, {}

    def attempt(name, call):
        try:
            answers[name] = call()
        except Exception as error:                         # what the web layer would see: the class and what it carries
            answers[name] = (type(error).__name__, str(error), {k: v for k, v in vars(error).items()})

    s.setup.create(ProjectRequest("tiny", "tiny/images", "tiny/boxes.json", "tiny/splits.json", TINY_QUEUE_ORDER))
    attempt("create Cárie", lambda: s.labels.create("tiny", "Cárie", "pai"))
    attempt("create Restauração", lambda: s.labels.create("tiny", "Restauração", "pai"))
    attempt("a taken name", lambda: s.labels.create("tiny", "cárie", "pai"))
    attempt("a close name", lambda: s.labels.create("tiny", "Caries", "pai"))
    attempt("open img_a", lambda: s.work.open("tiny", "img_a", "pai"))
    clock.advance(5)
    attempt("draw", lambda: draw(s.annotating, 1, 50, 50, 100, 100, client_uuid="u1"))
    attempt("draw again", lambda: draw(s.annotating, 2, 150, 150, 170, 170, image="img_c", client_uuid="u1"))
    attempt("draw elsewhere", lambda: draw(s.annotating, 1, 200, 150, 220, 170, client_uuid="u2", unsure=True))
    attempt("a drawing too large", lambda: s.annotating.create(
        "tiny", "img_a", "pai", client_uuid="u3", mask_png=blank_png(301, 10), offset_xy=(0, 0), label_id=1))
    clock.advance(5)
    attempt("update", lambda: s.annotating.update("tiny", 1, "filho", base_version=1, label_id=2, unsure=True,
                                                  active_seconds=3.5, stroke_count=2))
    attempt("a stale update", lambda: s.annotating.update("tiny", 1, "pai", base_version=1, unsure=False))
    attempt("an update with an unknown label",
            lambda: s.annotating.update("tiny", 1, "pai", base_version=2, label_id=99))
    attempt("a stale update with an unknown label",
            lambda: s.annotating.update("tiny", 1, "pai", base_version=1, label_id=99))
    attempt("redraw", lambda: s.annotating.update("tiny", 2, "pai", base_version=1, mask_png=png_of([[True] * 30] * 10),
                                                  offset_xy=(150, 55)))
    attempt("set_links", lambda: s.annotating.set_links("tiny", 1, 2, ["img_a_b00", "img_a_b01"], "pai"))
    attempt("a box of another image", lambda: s.annotating.set_links("tiny", 1, 3, ["img_c_b00"], "pai"))
    attempt("finish too early", lambda: s.work.finish("tiny", "img_a", "pai"))
    attempt("verdict", lambda: s.annotating.decide_box("tiny", "img_c_b00", "wrong_box", "artefact", "pai"))
    clock.advance(5)
    attempt("finish img_a", lambda: s.work.finish("tiny", "img_a", "pai"))
    clock.advance(1)
    attempt("finish img_c", lambda: s.work.finish("tiny", "img_c", "pai"))
    attempt("delete the second drawing", lambda: s.annotating.delete("tiny", 2, 2, "pai"))   # its box stays settled
    attempt("queue with two images done", lambda: s.work.queue("tiny"))
    attempt("review with two images done", lambda: s.work.review("tiny"))
    clock.advance(1)
    attempt("skip img_b", lambda: s.work.skip("tiny", "img_b", "pai"))
    attempt("heartbeat", lambda: s.work.heartbeat("tiny", "img_b", 200))
    attempt("delete the first drawing", lambda: s.annotating.delete("tiny", 1, 3, "pai"))    # img_a is open again
    attempt("img_a after that", lambda: s.work.image("tiny", "img_a"))
    clock.advance(1)
    attempt("skip img_a", lambda: s.work.skip("tiny", "img_a", "pai"))                     # skipped after img_b
    attempt("rename", lambda: s.labels.rename("tiny", 2, "Restauração dentária"))
    attempt("delete a label in use", lambda: s.labels.delete("tiny", 2))
    # Three labels made at the same moment and used by nobody: the picker puts the newest first.
    for name in ("Raiz", "Lesão", "Fratura"):
        attempt(f"create {name}", lambda name=name: s.labels.create("tiny", name, "pai"))
    attempt("delete a label that is free", lambda: s.labels.delete("tiny", 4))
    for image in ("img_a", "img_b", "img_c"):
        attempt(f"image {image}", lambda image=image: s.work.image("tiny", image))
        attempt(f"size {image}", lambda image=image: s.work.original_size("tiny", image))
    attempt("queue", lambda: s.work.queue("tiny"))
    attempt("review", lambda: s.work.review("tiny"))
    attempt("labels", lambda: s.labels.list("tiny"))
    attempt("mask 1", lambda: s.annotating.mask_png("tiny", 1))
    attempt("mask 2", lambda: s.annotating.mask_png("tiny", 2))
    attempt("mask 9", lambda: s.annotating.mask_png("tiny", 9))
    attempt("projects", lambda: s.work.projects())
    return answers


def test_a_days_work_gives_the_same_answers_over_the_fakes_and_over_postgresql(
        tmp_path, db, unit_of_work, queries, data):
    # The real side: PostgreSQL, a data folder on the disk, and display pictures written to a cache folder.
    data_root = tmp_path / "data"
    make_dev_files(data_root / "tiny")
    cache = tmp_path / "cache"
    real_clock, fake_clock = FixedClock(NOW), FixedClock(NOW)
    real = UseCases(None, LocalDataFolder(data_root), real_clock, CachedDisplayImages(data_root, cache),
                    units=unit_of_work, queries=queries)
    fakes = UseCases(FakeStore(), data, fake_clock, FakeDisplayImages())

    over_postgres = a_days_work(real, real_clock)
    over_the_fakes = a_days_work(fakes, fake_clock)

    assert over_postgres == over_the_fakes
    # The days were not trivial: things were refused, and things were done.
    assert over_the_fakes["a stale update"][0] == "VersionConflict"
    assert over_the_fakes["a stale update with an unknown label"][0] == "VersionConflict"   # the version comes first
    assert over_the_fakes["an update with an unknown label"][0] == "UnknownLabel"
    assert over_the_fakes["delete the first drawing"]["deleted"] is True
    assert over_the_fakes["img_a after that"]["status"] == "in_progress"      # deleting the drawing re-opened the image
    assert [entry["image_id"] for entry in over_the_fakes["review with two images done"]] == ["img_c", "img_a"]
    assert over_the_fakes["queue"]["next"] == ["img_b", "img_a"]            # both skipped, the older skip first
    # And the picture the iPad draws on is made for real, where the plan says (decision 8).
    path = real.work.display_png("tiny", "img_a")
    assert path.parent == cache / "1" and path.suffix == ".png"
    with Image.open(path) as picture:
        assert (picture.mode, picture.size) == ("L", (300, 200))

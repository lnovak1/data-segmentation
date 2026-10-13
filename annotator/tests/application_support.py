"""Shared scaffolding of the use-case tests: the use cases over the fakes, and the pictures they are handed.

``test_application_labels.py``, ``test_application_work.py``, ``test_application_annotating.py`` and
``test_application_expert.py`` test the three services of the expert's work (``LabelService``, ``ImageWork``
and ``Annotating``) as ``test_application_projects.py`` tests ``ProjectSetup``: over the fakes of
``fakes.py``, with no database and no disk. They need the same set-up, so it is written here once, and not
copied into four files where the copies could drift apart.

What is here::

    UseCases(store, data, clock, display, units=None, codec=None, queries=None)
                                   the use cases built over the fakes: .setup (the admin's), .labels, .work,
                                   .annotating. ``units``, ``codec`` and ``queries`` replace the fake unit of
                                   work, the real mask codec and the fake queries, for the tests that watch
                                   them or that put the real adapters in
    use_cases, setup, labels,       pytest fixtures: the same, one by one (they need the fixtures store, data,
    work, annotating               clock and display of ``fakes.py`` in the module that uses them)
    projects                       a pytest fixture: the projects ``tiny`` and ``plain`` in the store, committed
    carie                          a pytest fixture: the label "Cárie" (number 1) made in ``tiny``, as its view
    add_picture_project(use_cases, data, name, width, height)
                                   a project with one picture (image ``pic``) of that size, made through
                                   ``ProjectSetup``: for the tests of big pictures
    png_of(mask, size=None)        the PNG the iPad uploads for a drawing (RGBA: opaque where drawn)
    blank_png(width, height)       the PNG of a picture with nothing drawn on it (1 bit a pixel: it is small)
    draw(annotating, label_id, x0, y0, x1, y1, ...)
                                   save a rectangle as a drawing, the way the iPad does (v1's ``draw`` fixture)
    WatchedUnits                   units of work that count how many are open when a watched call is made
    RecordedUnits                  units of work that note every call made to their repositories, in order

A test module imports the fixtures it uses, and the ones those need in turn, because pytest looks a fixture
up by its name in the module of the test::

    from application_support import annotating, labels, projects, use_cases, work  # noqa: F401  (fixtures)
    from fakes import clock, data, display, store  # noqa: F401  (pytest fixtures)
"""

import io
import itertools

import numpy as np
import pytest
from PIL import Image

from annotator.application.annotating import Annotating
from annotator.application.labels import LabelService
from annotator.application.ports import ImageFile
from annotator.application.projects import ProjectRequest, ProjectSetup
from annotator.application.work import ImageWork
from annotator.infrastructure.png_codec import PngMaskCodec

from fakes import FakeQueries, FakeUnitOfWork, seeded

# --------------------------------------------------------------------------- the use cases


class UseCases:
    """The use cases, built over the fakes of ``fakes.py``.

    ``units`` makes the units of work (by default fake ones over ``store``), ``queries`` answers the screens'
    questions (by default ``FakeQueries`` over ``store``) and ``codec`` reads the masks (by default the real
    ``PngMaskCodec``: it needs no disk). Everything the use cases keep is in ``store``, so two ``UseCases``
    over one store see each other's work. A test that puts PostgreSQL in passes its own ``units`` and
    ``queries``, and then ``store`` is not used (``None``).
    """

    def __init__(self, store, data, clock, display, *, units=None, codec=None, queries=None):
        units = units if units is not None else (lambda: FakeUnitOfWork(store))
        codec = codec if codec is not None else PngMaskCodec()
        queries = queries if queries is not None else FakeQueries(store)
        self.setup = ProjectSetup(units, queries, data, clock)
        self.labels = LabelService(units, queries, data, clock)
        self.work = ImageWork(units, queries, data, display, clock)
        self.annotating = Annotating(units, queries, data, codec, clock)


@pytest.fixture
def use_cases(store, data, clock, display) -> UseCases:
    """The use cases over the fake store, the tiny data folder, the fixed clock and the fake display images."""
    return UseCases(store, data, clock, display)


@pytest.fixture
def setup(use_cases):
    """``ProjectSetup``, to archive a project or to make another one."""
    return use_cases.setup


@pytest.fixture
def labels(use_cases):
    """``LabelService``."""
    return use_cases.labels


@pytest.fixture
def work(use_cases):
    """``ImageWork``."""
    return use_cases.work


@pytest.fixture
def annotating(use_cases):
    """``Annotating``."""
    return use_cases.annotating


@pytest.fixture
def projects(store):
    """The projects ``tiny`` and ``plain`` in the store, committed (``fakes.seeded``): their numbers."""
    return seeded(store)


@pytest.fixture
def carie(labels, projects):
    """The label "Cárie" in ``tiny``, made by "pai": its view, ``{"label_id": 1, "name": "Cárie", ...}``."""
    return labels.create("tiny", "Cárie", "pai")


def add_picture_project(use_cases, data, name, width, height) -> None:
    """Make the project ``name``, whose folder holds one picture, ``pic.png``, of ``width`` x ``height`` pixels.

    The project is made the way the admin makes one (``ProjectSetup.create``) over the fake data folder, so its
    image ``pic`` has the size in the database, and the display image, the scale and the size limit of a drawing
    all follow from it. It has no boxes and no queue file.
    """
    data.images[f"{name}/images"] = [ImageFile("pic", "pic.png", width, height)]
    use_cases.setup.create(ProjectRequest(name, f"{name}/images"))


# --------------------------------------------------------------------------- pictures


def png_of(mask, size=None) -> bytes:
    """The PNG the iPad uploads for a drawing: what its canvas exports.

    ``mask`` is a boolean array (rows, then columns). The picture is RGBA, opaque white where the mask is
    set and fully transparent elsewhere. It has the size ``(width, height)`` given, with the mask at its
    top-left corner, or the size of the mask itself when no size is given.
    """
    mask = np.asarray(mask, dtype=bool)
    width, height = size if size is not None else (mask.shape[1], mask.shape[0])
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[:mask.shape[0], :mask.shape[1]][mask] = 255
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def blank_png(width: int, height: int) -> bytes:
    """The PNG of a picture of this size with nothing drawn on it (1 bit a pixel: it is small)."""
    buffer = io.BytesIO()
    Image.new("1", (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


_drawings = itertools.count(1)


def draw(annotating, label_id, x0, y0, x1, y1, *, project="tiny", image="img_a", client_uuid=None,
         unsure=False, annotator="pai", active_seconds=12.0, stroke_count=3) -> dict:
    """Save a drawing shaped like the filled rectangle with corners (x0, y0) and (x1, y1), x1 and y1 not included.

    It is sent the way the iPad sends it: the PNG of the crop, with the display pixel of its top-left corner.
    The tiny images are shown as they are (scale 1), so those are also the pixels of the image. Every call is a
    new drawing unless ``client_uuid`` repeats one. The defaults are those of v1's ``draw`` fixture: saved by
    "pai", 12 seconds and 3 strokes. Returns the view of the annotation.
    """
    crop = np.ones((y1 - y0, x1 - x0), dtype=bool)
    return annotating.create(
        project, image, annotator, client_uuid=client_uuid or f"drawing-{next(_drawings)}", mask_png=png_of(crop),
        offset_xy=(x0, y0), label_id=label_id, unsure=unsure, active_seconds=active_seconds,
        stroke_count=stroke_count)


# --------------------------------------------------------------------------- watching what happens in the units of work


class WatchedUnits:
    """Makes units of work, and counts how many are open at the moment, to see what happens outside them.

    ``watch(target, *names)`` wraps the named methods of ``target`` (the data folder, the mask codec, the
    display images) so that each call notes its name and how many units were open when it was made. A use case
    that reads the disk or decodes a picture inside a unit of work holds a database transaction (and, in a write,
    the project's lock) open while it waits for the work. ``calls`` is the list of ``(name, units open)``.
    """

    def __init__(self, store):
        self._store = store
        self.open_now = 0
        self.calls: list[tuple[str, int]] = []

    @property
    def open_during_calls(self) -> list[int]:
        """How many units were open at each watched call, in order."""
        return [open_units for _, open_units in self.calls]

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

    def watch(self, target, *names):
        for name in names:
            real = getattr(target, name)

            def watched(*arguments, _real=real, _name=name, **keywords):
                self.calls.append((_name, self.open_now))
                return _real(*arguments, **keywords)

            setattr(target, name, watched)


# The calls to a repository (or the unit of work) that change what is stored.
WRITING_CALLS = frozenset({
    "projects.add", "projects.save", "projects.delete", "projects.save_queue_positions", "labels.save",
    "images.add_images", "images.add_boxes", "images.set_file_missing", "images.save", "commit"})


class _Recorded:
    """A repository seen through a recorder: each call to one of its methods is noted, and then made."""

    def __init__(self, name, repository, calls):
        self._name = name
        self._repository = repository
        self._calls = calls

    def __getattr__(self, method):
        target = getattr(self._repository, method)

        def call(*arguments, **keywords):
            self._calls.append(f"{self._name}.{method}")
            return target(*arguments, **keywords)

        return call


class _RecordingUnit(FakeUnitOfWork):
    """A fake unit of work that notes its calls, and those of its repositories, in a list."""

    def __init__(self, store, calls):
        super().__init__(store)
        self._calls = calls

    def __enter__(self):
        super().__enter__()
        self.projects = _Recorded("projects", self.projects, self._calls)
        self.labels = _Recorded("labels", self.labels, self._calls)
        self.images = _Recorded("images", self.images, self._calls)
        return self

    def commit(self):
        self._calls.append("commit")
        super().commit()


class RecordedUnits:
    """Makes units of work that note every call to their repositories, in order.

    ``units`` has one list for each unit of work made, in the order they were made, and each list has the calls
    of that unit written ``"projects.lock"``, ``"images.get"``, ``"commit"`` and so on (``lock_project`` shows
    as ``"projects.lock"``, the repository call it makes). A test reads them to see in what order a use case
    did things: that the lock came first, and which units wrote anything.
    """

    def __init__(self, store):
        self._store = store
        self.units: list[list[str]] = []

    def __call__(self):
        calls: list[str] = []
        self.units.append(calls)
        return _RecordingUnit(self._store, calls)

    @property
    def writing(self) -> list[list[str]]:
        """The units that wrote something (saved, added, deleted or committed)."""
        return [calls for calls in self.units if WRITING_CALLS & set(calls)]

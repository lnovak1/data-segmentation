"""Tests for annotator.application.export: the use cases of the COCO export, over the fakes.

``Exports`` strings three things together: the reader that takes a snapshot of the database, the function that
turns the snapshot into the COCO document, and the store that writes the document as a file. Each is handed to it,
so here each is a stand-in that notes what it was asked (``fakes.py``), and no database and no disk is used. What is
checked is the use case's own part:

* **The order.** It reads first, then builds, then writes, and each step is given what the one before gave. The
  moment of the export is the clock's, asked once, and the same moment goes to the builder (``date_created``) and
  to the store (the name of the file).
* **The answer.** ``{file, images, annotations, bytes}``: the counts are those of the document, the name and the
  size those of the file the store made.
* **What goes wrong stops it.** A project that is not there, or a folder that cannot be written, is raised as it
  came, and nothing is written when the reading failed.
* **The files.** ``list`` and ``path`` ask the store, and only about a project that exists.

What the document holds, and how the files are written, is tested with the real adapters
(``test_infrastructure_coco.py``).
"""

import pytest

from annotator.application.errors import ExportFailed, UnknownExport
from annotator.application.export import Exports
from annotator.application.ports import ExportSnapshot
from annotator.domain.errors import UnknownProject
from annotator.domain.projects import Project

from domain_support import NOW
from fakes import FakeExportReader, FakeExportStore, clock  # noqa: F401  (clock is a pytest fixture)


def snapshot_of(name: str, *, include_unfinished: bool = False) -> ExportSnapshot:
    """A snapshot with nothing in it but the project: what the use case passes on without looking inside."""
    project = Project.new(name, f"{name.lower()}/images", None, None, (), {}, NOW)
    return ExportSnapshot(project=project, include_unfinished=include_unfinished, labels=(), images=(),
                          annotations=())


class RecordingBuilder:
    """Stands for ``build_coco``: notes its arguments in ``calls`` and answers ``document``."""

    def __init__(self, document: dict):
        self.document = document
        self.calls: list[tuple[ExportSnapshot, object]] = []

    def __call__(self, snapshot, now):
        self.calls.append((snapshot, now))
        return self.document


@pytest.fixture
def parts(clock):
    """The three stand-ins and a builder that answers a document of 3 images and 2 annotations."""
    reader = FakeExportReader({"CariesXrays": snapshot_of("CariesXrays")})
    store = FakeExportStore()
    build = RecordingBuilder({"images": [{}, {}, {}], "annotations": [{}, {}]})
    return reader, store, build


@pytest.fixture
def exports(parts, clock):
    reader, store, build = parts
    return Exports(reader, store, clock, build)


# --------------------------------------------------------------------------- export


def test_export_reads_then_builds_then_writes_and_answers_with_the_counts(exports, parts):
    reader, store, build = parts

    answer = exports.export("CariesXrays")

    assert answer["file"] == "CariesXrays-coco-20261011-090000Z.json"
    assert (answer["images"], answer["annotations"]) == (3, 2)          # the counts of the document, not of the files
    assert answer["bytes"] == store.list("CariesXrays")[0]["bytes"]
    assert set(answer) == {"file", "images", "annotations", "bytes"}
    # each step gets what the one before gave
    assert reader.calls == [("CariesXrays", False)]
    assert build.calls == [(reader.snapshots["CariesXrays"], NOW)]
    assert store.written == [("CariesXrays", build.document, NOW)]


def test_the_scope_is_the_readers_job_and_defaults_to_the_finished_images(exports, parts):
    reader, _, _ = parts

    exports.export("CariesXrays")
    exports.export("CariesXrays", include_unfinished=True)

    assert reader.calls == [("CariesXrays", False), ("CariesXrays", True)]


def test_include_unfinished_is_a_keyword_so_that_it_cannot_be_swapped_for_something_else(exports):
    with pytest.raises(TypeError):
        exports.export("CariesXrays", True)


def test_the_moment_of_the_export_is_one_moment_for_the_document_and_for_the_file(clock, parts):
    reader, store, build = parts

    Exports(reader, store, clock, build).export("CariesXrays")
    clock.advance(1)
    Exports(reader, store, clock, build).export("CariesXrays")

    first, second = store.written
    assert first[2] == NOW and second[2] == clock.now() and first[2] != second[2]
    assert [moment for _, moment in build.calls] == [first[2], second[2]]      # the builder got the same ones


def test_two_exports_in_one_second_are_two_files(exports):
    first = exports.export("CariesXrays")
    second = exports.export("CariesXrays")

    assert first["file"] != second["file"]
    assert second["file"] == "CariesXrays-coco-20261011-090000Z-2.json"


def test_a_project_that_is_not_there_is_unknown_and_nothing_is_built_or_written(exports, parts):
    _, store, build = parts

    with pytest.raises(UnknownProject):
        exports.export("Nope")

    assert build.calls == [] and store.written == []


def test_a_store_that_cannot_write_raises_export_failed_as_it_came(exports, parts):
    _, store, build = parts
    store.failure = ExportFailed("the export could not be written: Permission denied")

    with pytest.raises(ExportFailed, match="Permission denied"):
        exports.export("CariesXrays")

    assert len(build.calls) == 1 and store.files == {}


# --------------------------------------------------------------------------- list and path


def test_list_gives_the_files_of_the_project_newest_first(exports, clock):
    old = exports.export("CariesXrays")
    clock.advance(60)
    new = exports.export("CariesXrays")

    listed = exports.list("CariesXrays")

    assert [item["file"] for item in listed] == [new["file"], old["file"]]
    assert set(listed[0]) == {"file", "created_at", "bytes"}
    assert listed[1]["created_at"] == "2026-10-11T09:00:00.000+00:00"


def test_list_of_a_project_with_no_export_is_empty(exports):
    assert exports.list("CariesXrays") == []


def test_path_finds_a_file_that_was_written(exports):
    made = exports.export("CariesXrays")

    path = exports.path("CariesXrays", made["file"])

    assert path.name == made["file"]


def test_path_of_a_file_that_is_not_there_is_unknown_export(exports):
    with pytest.raises(UnknownExport) as caught:
        exports.path("CariesXrays", "CariesXrays-coco-20261011-090000Z.json")

    assert (caught.value.project, caught.value.file) == ("CariesXrays", "CariesXrays-coco-20261011-090000Z.json")


@pytest.mark.parametrize("ask", [lambda exports: exports.list("Nope"),
                                 lambda exports: exports.path("Nope", "Nope-coco-20261011-090000Z.json")])
def test_the_files_of_a_project_that_is_not_there_are_not_looked_for(exports, parts, ask):
    # The name of a project reaches the disk (a folder with that name), so only the name of a project that exists
    # may: whatever else is asked for is "no such project", and the store is not asked.
    _, store, _ = parts
    store.files["Nope"] = {}                       # a folder that is there anyway does not make it a project

    with pytest.raises(UnknownProject):
        ask(exports)

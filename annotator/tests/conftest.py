"""Shared pytest fixtures for the annotator tests.

Almost every test needs a project to work on, so the fixtures below build small ones inside
pytest's temporary folder (``tmp_path``). Nothing is ever written to the real
``annotator/projects/`` folder, and every test gets a fresh, empty ``tmp_path``.

The fixtures, and what they create inside ``tmp_path``::

    tiny_files      tiny_files/images/  boxes.json  splits.json     the raw input data
    tiny_project    projects/tiny/     a project with boxes and a priority queue
    plain_project   projects/plain/    a project with no boxes and no queue
                    (its three images live in plain_files/images/)
    conn            an open connection to tiny_project's database, projects/tiny/state/
                    (a test that needs the database of another project opens its own)
    png_of, draw    two helpers for tests that need an annotation, given as functions: one makes
                    the PNG the iPad uploads, the other saves a rectangle as an annotation
    unreadable      a function that takes every permission away from a file or folder, for one
                    test (the permissions come back when it ends)

``tiny_project`` and ``plain_project`` deliberately share one ``projects/`` root. Later tests
use both in a single test and check that what happens in one project (labels, annotations)
is invisible from the other, which is only a meaningful check if both sit side by side.

The data comes from ``annotator.devdata.make_dev_files``: the same tiny dataset that is used
to try the app in a browser, so the tests and the manual checks look at the same images.
"""

import io
import os
import sqlite3
import stat
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from annotator.db import open_db
from annotator.devdata import make_dev_files
from annotator.project import ProjectConfig, create_project

# The order in which the real CariesXrays project is queued. The splits file made by
# make_dev_files has no "val" group on purpose: code must cope with a group that is named
# in the order but absent from the file.
TINY_QUEUE_ORDER = ["test_expert_priority", "test", "val", "train"]


@pytest.fixture
def tiny_files(tmp_path: Path) -> Path:
    """A folder with ``images/``, ``boxes.json`` and ``splits.json`` (3 images, 3 boxes).

    The raw material a project is created from; it stands in for ``data/cariesxrays/``.
    """
    return make_dev_files(tmp_path / "tiny_files")


@pytest.fixture
def tiny_project(tmp_path: Path, tiny_files: Path) -> ProjectConfig:
    """Project ``tiny``: three images, three boxes and a priority queue.

    Images ``img_a.png`` and ``img_b.png`` are 300x200 grey and ``img_c.jpg`` is 300x200
    colour. Boxes (xmin, ymin, xmax, ymax): ``img_a_b00`` (50, 50, 100, 100) and
    ``img_a_b01`` (150, 50, 200, 100) on img_a, none on img_b, ``img_c_b00`` (10, 10, 40, 40)
    on img_c. The queue puts img_c first, then img_a, then img_b.
    """
    return create_project(
        tmp_path / "projects",
        "tiny",
        images=tiny_files / "images",
        boxes=tiny_files / "boxes.json",
        queue=tiny_files / "splits.json",
        queue_order=TINY_QUEUE_ORDER,
    )


@pytest.fixture
def plain_project(tmp_path: Path) -> ProjectConfig:
    """Project ``plain``: the same three images, but no boxes and no queue file."""
    files = make_dev_files(tmp_path / "plain_files", with_boxes=False)
    return create_project(tmp_path / "projects", "plain", images=files / "images")


@pytest.fixture
def conn(tiny_project: ProjectConfig) -> Iterator[sqlite3.Connection]:
    """An open connection to the tiny project's database; it is closed when the test ends."""
    connection = open_db(tiny_project)
    yield connection
    connection.close()


@pytest.fixture
def png_of() -> Callable[..., bytes]:
    """The function ``png_of(mask, size=None) -> bytes``: the PNG the iPad uploads for a drawing.

    ``mask`` is a boolean array (rows, then columns). The picture is RGBA, like what a browser
    canvas exports: opaque white where the mask is set and fully transparent elsewhere. It has the
    size ``(width, height)`` that is given, with the mask at its top-left corner, or the size of
    the mask itself when no size is given.
    """

    def make(mask, size=None) -> bytes:
        mask = np.asarray(mask, dtype=bool)
        width, height = size if size is not None else (mask.shape[1], mask.shape[0])
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
        pixels[:mask.shape[0], :mask.shape[1]][mask] = 255
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        return buffer.getvalue()

    return make


@pytest.fixture
def draw(png_of) -> Callable[..., dict]:
    """The function ``draw(conn, cfg, label, x0, y0, x1, y1, ...) -> dict``: save a rectangle.

    It creates an annotation shaped like the filled rectangle with corners (x0, y0) and (x1, y1),
    x1 and y1 not included, and returns it as ``create_annotation`` does. ``label`` is a label
    as ``create_label`` returns it. The rectangle is drawn on ``image_id`` (default ``img_a``)
    with its corner at the pixel (x0, y0) of the *display*; the tiny images are shown as they are
    (scale 1), so those are also the pixels of the image. Every call is a new drawing, unless
    ``client_uuid`` repeats an earlier one. The remaining options are those of the API:
    ``unsure``, ``annotator``, ``active_seconds`` and ``stroke_count``.

    ``create_annotation`` is imported when the function runs, not when this file is loaded, so
    that a mistake in ``annotator.annotations`` breaks the tests that use it and not every test.
    """

    def make(conn, cfg, label, x0, y0, x1, y1, *, image_id="img_a", client_uuid=None,
             unsure=False, annotator="pai", active_seconds=12.0, stroke_count=3) -> dict:
        from annotator.annotations import create_annotation  # not at the top: see the docstring

        mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
        return create_annotation(
            conn, cfg, image_id, client_uuid or uuid.uuid4().hex, png_of(mask), (x0, y0),
            label["label_id"], unsure, annotator, active_seconds, stroke_count)

    return make


@pytest.fixture
def unreadable() -> Iterator[Callable[[Path], None]]:
    """The function ``unreadable(path)``: take every permission away from a file or a folder.

    For a folder that also means that nothing in it can be looked at. The permissions come back
    when the test ends (a folder without them cannot even be deleted with the rest of the test's
    files). A test that uses this checks what the program does when the operating system says
    "permission denied", and it can only do that if the account that runs the tests is really
    refused: root is not (it reads everything), and then the test is skipped, since it would
    test nothing.
    """
    changed: list[tuple[Path, int]] = []

    def take_away(path: Path) -> None:
        changed.append((path, stat.S_IMODE(path.stat().st_mode)))
        path.chmod(0o000)
        try:
            if path.is_dir():
                os.listdir(path)
            else:
                path.read_bytes()
        except PermissionError:
            return
        pytest.skip("this account is not refused access to a path with no permissions (root?)")

    yield take_away

    # Outer folders first: a path inside a folder with no permissions cannot be reached to change.
    for path, mode in sorted(changed, key=lambda item: len(item[0].parts)):
        path.chmod(mode)

"""Boxes: the reference boxes of a project, which annotation belongs to which, and the verdicts.

Some projects come with *reference boxes*: rectangles, found by another program, that mark where
a lesion may be. In CariesXrays the expert audits them: each box is either confirmed by drawing
the lesion it contains, or flagged as a *wrong box* (nothing there, a restoration, an artefact).
When every box of an image has been dealt with, the image can be marked done. A project without
boxes (no ``boxes_file`` in its ``project.yaml``) simply has none of this.

**The boxes file.** ``boxes_file`` is the ``boxes.json`` of the shared format::

    {"img_a": [{"box_id": "img_a_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100}, ...],
     "img_b": [], ...}

the boxes of each image, in the pixels of the original image, ``xmax`` and ``ymax`` not included
(a box covers ``image[ymin:ymax, xmin:xmax]``). Box ids are unique in the whole file. ``load_boxes``
reads it. Almost every request of the server and every image of an export needs the boxes, and
parsing and checking the file takes a few milliseconds (more for a big project), so the parsed
file is kept while the file on disk is unchanged: it is read again as soon as its modification
time or its size is different, which is why a new ``boxes.json`` is still picked up at once.

**Linking.** An annotation is linked to the box that holds most of it (``auto_link``): the box
with the most pixels of the mask, if those are at least half of all its pixels. The links live
in the ``box_links`` table and are written by ``annotator.annotations``, which also lets the
expert change them by hand. A box can have several annotations and an annotation several boxes.

**Decisions.** The expert's verdicts on boxes are kept in the ``box_decisions`` table, one row
for each time he made one, never changed afterwards: ``wrong_box`` flags a box, and ``cleared``
takes the flag back. Only the *latest* row about a box (the one with the highest ``row_id``)
counts, which is why the history can stay complete.

**Resolved.** A box is resolved when it has at least one linked annotation that is not deleted,
or when its latest decision is ``wrong_box``. Deleting the only annotation of a box, or
clearing its flag, makes it unresolved again. ``box_status`` and ``unresolved_boxes`` say what
state the boxes of an image are in, and ``progress`` counts them for the whole project.

**A done image has every box resolved.** An image can only be marked done when all its boxes are
resolved, and it stays done when it is opened again from the review list to be corrected. A
correction there can open a box again: deleting or unlinking the only annotation of a box,
drawing it again so that it moves to another box, or taking back a "wrong box" flag. Then
``reopen_if_unresolved`` sends the image back to the queue (``in_progress``), and "Image done"
confirms it again. Every route that makes such a change calls it, in the same transaction as the
change, so that nobody ever sees a done image with a box that is open.

**Transactions.** ``set_box_decision`` and ``reopen_if_unresolved`` run inside
``annotator.db.write_transaction`` like every function that writes: they commit before they
return, or change nothing if they raise, and they take part in a transaction that their caller
already has open. The other functions only read.
"""

import json
import sqlite3
from pathlib import Path
from typing import Literal

import numpy as np

from annotator import images
from annotator.db import utc_now, write_transaction
from annotator.project import ProjectConfig, ProjectError

# The verdicts of ``box_decisions.decision`` (the database refuses any other).
DECISIONS = ("wrong_box", "cleared")

# The share of a mask's pixels that a box must hold for the annotation to be linked to it.
LINK_MIN_SHARE = 0.5

_SIDES = ("xmin", "ymin", "xmax", "ymax")

# What ``load_boxes`` remembers: for each boxes file it has read, the parsed contents together with
# the (modification time in nanoseconds, size in bytes) the file had when it was read. The server
# runs requests on several threads; that needs no lock here, because a dict is safe to read and
# write from several threads, and two threads that miss the cache together just both parse the
# file and both store the same thing.
_cache: dict[Path, tuple[tuple[int, int], dict[str, list[dict]]]] = {}


class UnknownBoxError(KeyError):
    """The project has no box with the id that was given (or, when ``image_id`` is given, the
    image has no such box).

    It is a ``KeyError``: the id is a key that the boxes file does not have. ``box_id`` is the id
    that was given. ``str()`` of this error is the plain message, where a bare ``KeyError``
    would show it in quotes.
    """

    def __init__(self, box_id: str, image_id: str | None = None):
        where = "in the project" if image_id is None else f"on the image {image_id!r}"
        super().__init__(f"there is no box with the id {box_id!r} {where}")
        self.box_id = box_id
        self.image_id = image_id

    def __str__(self) -> str:
        return self.args[0]


# --------------------------------------------------------------------------- the boxes


def load_boxes(cfg: ProjectConfig) -> dict[str, list[dict]]:
    """The boxes of the project as ``{image_id: [{box_id, xmin, ymin, xmax, ymax}, ...]}``.

    That is the boxes file as it is, in its order. A project without a boxes file has no boxes
    and gets ``{}``. An image that has none is in the file with an empty list, and is simply
    missing from the result of a project that has no file at all, so use ``.get(image_id, [])``.

    **The result is shared.** While the file is unchanged every call returns the very same
    object (see the module docstring), so a caller must only read it, never change it. A file
    counts as changed when its modification time or its size is different from when it was read.
    That is what ``stat`` can tell without opening the file. The one edit it cannot see is a
    second rewrite that keeps the size and happens within the same tick of the file system's
    clock as the first (a few milliseconds on the usual file systems, up to two seconds on FAT);
    a person editing the file, or a program that writes it once, never does that.
    A file that cannot be read, or is bad, is never kept: the next call reads it again.

    Raises ``ProjectError`` (naming the file) if the file cannot be read, is not shaped like the
    example in the module docstring, has a coordinate that is not a whole number, or uses a box
    id twice. A bad box is not skipped, because a box that quietly goes missing would never be
    reviewed.
    """
    path = cfg.boxes_file
    if path is None:
        return {}
    try:
        # The file is looked at before it is read: if it changes in between, what is kept is
        # the newer text under the older stamp, which the next call sees as out of date.
        status = path.stat()
        stamp = (status.st_mtime_ns, status.st_size)
        kept = _cache.get(path)
        if kept is not None and kept[0] == stamp:
            return kept[1]
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:  # ValueError covers both bad JSON and bad UTF-8
        raise ProjectError(f"{path} cannot be read: {error}") from error
    _check_boxes(cfg, data)
    _cache[path] = (stamp, data)
    return data


def _check_boxes(cfg: ProjectConfig, data: object) -> None:
    """Raise ``ProjectError`` unless ``data`` is a boxes file as the module docstring shows."""
    where = cfg.boxes_file
    if not isinstance(data, dict):
        raise ProjectError(f'{where} must be a JSON object like {{"image_id": [boxes]}}')
    seen: set[str] = set()
    for image_id, image_boxes in data.items():
        if not isinstance(image_boxes, list):
            raise ProjectError(f"{where}: the boxes of {image_id!r} must be a list")
        for box in image_boxes:
            if not isinstance(box, dict):
                raise ProjectError(f"{where}: a box of {image_id!r} must be an object, "
                                   f"not {box!r}")
            box_id = box.get("box_id")
            if not isinstance(box_id, str):
                raise ProjectError(f"{where}: a box of {image_id!r} needs a box_id, written "
                                   f"as text")
            for side in _SIDES:
                value = box.get(side)
                # bool is a kind of int in Python, and "true" is not a position.
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ProjectError(f"{where}: {side} of the box {box_id!r} must be a "
                                       f"whole number, not {value!r}")
            if box_id in seen:
                raise ProjectError(f"{where}: the box id {box_id!r} is used twice, and box "
                                   f"ids must be unique")
            seen.add(box_id)


def auto_link(mask: np.ndarray, bbox: tuple[int, int, int, int], boxes: list[dict]) -> str | None:
    """The id of the box that an annotation with this mask belongs to, or ``None``.

    ``mask`` is the annotation's mask cut to its tight bounds and ``bbox`` is ``(x0, y0, x1, y1)``,
    where it sits in the image (``x1`` and ``y1`` not included), as ``annotator.masks.place_mask``
    returns them. ``boxes`` are the boxes of that image, as ``load_boxes`` gives them.

    Each box is given the number of mask pixels that lie inside it. The box with the most wins,
    if it holds at least half of all the pixels of the mask (``LINK_MIN_SHARE``): a drawing that
    lies mostly outside every box belongs to none. When two boxes hold the same number of pixels
    (two boxes that overlap, or a mask split evenly between two) the one listed first wins. An
    empty mask, or one that touches no box, gets ``None``.

    Raises ``ValueError`` if the mask does not have the size that ``bbox`` says.
    """
    mask = np.asarray(mask, dtype=bool)
    x0, y0, x1, y1 = bbox
    if mask.shape != (y1 - y0, x1 - x0):
        raise ValueError(f"a mask of {mask.shape[1]} x {mask.shape[0]} pixels does not fit "
                         f"the bbox {tuple(bbox)}")

    best_box, best_inside = None, 0
    for box in boxes:
        # The part of the box that is over the mask's rectangle, in the image's coordinates.
        left, right = max(box["xmin"], x0), min(box["xmax"], x1)
        top, bottom = max(box["ymin"], y0), min(box["ymax"], y1)
        if left >= right or top >= bottom:
            continue
        inside = int(np.count_nonzero(mask[top - y0:bottom - y0, left - x0:right - x0]))
        if inside > best_inside:  # ">" and not ">=": on a tie the first box keeps the place
            best_box, best_inside = box["box_id"], inside
    if best_box is not None and best_inside >= LINK_MIN_SHARE * np.count_nonzero(mask):
        return best_box
    return None


# --------------------------------------------------------------------------- decisions


def set_box_decision(conn: sqlite3.Connection, cfg: ProjectConfig, box_id: str,
                     decision: Literal["wrong_box", "cleared"], reason: str | None,
                     annotator: str) -> None:
    """Record the expert's verdict on a box.

    ``decision`` is ``"wrong_box"`` to flag the box (``reason`` is the optional quick reason:
    healthy, restoration, artefact, other) or ``"cleared"`` to take the flag back. A new row is
    added to ``box_decisions`` each time, with the image of the box, who decided and when; the
    earlier rows stay. The box is resolved while its latest decision is ``wrong_box``.

    Raises ``UnknownBoxError`` if the boxes file does not have the box, and ``ValueError`` for
    a decision that is not in ``DECISIONS``. Nothing is written in either case.
    """
    if decision not in DECISIONS:
        raise ValueError(f"unknown decision {decision!r}; the decisions are "
                         f"{', '.join(DECISIONS)}")
    image_id = image_of_box(cfg, box_id)
    with write_transaction(conn):
        conn.execute(
            "INSERT INTO box_decisions(box_id, image_id, annotator, decision, reason, decided_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (box_id, image_id, annotator, decision, reason, utc_now()))


def image_of_box(cfg: ProjectConfig, box_id: str) -> str:
    """The id of the image that has the box; ``UnknownBoxError`` if no image does.

    A project without a boxes file has no boxes, so every id is unknown there.
    """
    for image_id, image_boxes in load_boxes(cfg).items():
        if any(box["box_id"] == box_id for box in image_boxes):
            return image_id
    raise UnknownBoxError(box_id)


# --------------------------------------------------------------------------- status and progress


def box_status(conn: sqlite3.Connection, cfg: ProjectConfig, image_id: str) -> list[dict]:
    """The state of every box of an image, in the order of the boxes file.

    One dict for each box, ``{box_id, xmin, ymin, xmax, ymax, decision, linked_annotations,
    resolved}``:

    * ``decision`` is the latest verdict on the box, ``"wrong_box"`` or ``"cleared"``, and
      ``None`` if there has never been one;
    * ``linked_annotations`` are the numbers of the annotations linked to the box that are not
      deleted, lowest first;
    * ``resolved`` is true if there is at least one of those or the decision is ``"wrong_box"``.

    An image without boxes, or one that is not in the boxes file (or a project with no boxes
    file), gets an empty list; no error is raised for it.
    """
    image_boxes = load_boxes(cfg).get(image_id, [])
    if not image_boxes:
        return []
    links = _live_links(conn, image_id)
    decisions = _latest_decisions(conn, image_id)
    return [{"box_id": box["box_id"], "xmin": box["xmin"], "ymin": box["ymin"],
             "xmax": box["xmax"], "ymax": box["ymax"],
             "decision": decisions.get(box["box_id"]),
             "linked_annotations": links.get(box["box_id"], []),
             "resolved": _is_resolved(links.get(box["box_id"]), decisions.get(box["box_id"]))}
            for box in image_boxes]


def unresolved_boxes(conn: sqlite3.Connection, cfg: ProjectConfig, image_id: str) -> list[str]:
    """The ids of the boxes of an image that are not resolved yet, in the order of the file.

    An image can be marked done when this is empty (a project without boxes is always empty).
    """
    return [status["box_id"] for status in box_status(conn, cfg, image_id)
            if not status["resolved"]]


def reopen_if_unresolved(conn: sqlite3.Connection, cfg: ProjectConfig, image_id: str,
                         annotator: str) -> bool:
    """Send a done image back to the queue if one of its boxes is not resolved any more.

    Call it after a change that can leave a box open (see "A done image has every box resolved"
    at the top of this module), inside the same transaction as the change. If the image is
    ``done`` and ``unresolved_boxes`` is not empty, it becomes ``in_progress`` for ``annotator``,
    who made the change (``annotator.images.set_status``: ``done_at`` stays as it was, and only
    means something while the image is done). Returns whether it did. An image that is not done,
    or not registered (a box may be flagged on an image that has no file), is left as it is.
    """
    with write_transaction(conn):
        try:
            if images.image_status(conn, image_id) != "done":
                return False
        except images.UnknownImageError:
            return False
        if not unresolved_boxes(conn, cfg, image_id):
            return False
        images.set_status(conn, image_id, "in_progress", annotator)
        return True


def progress(conn: sqlite3.Connection, cfg: ProjectConfig) -> dict:
    """How far the project has got, as ``{images_total, images_done, boxes_total, boxes_resolved}``.

    Everything is counted over the images registered in the database (see
    ``annotator.images.sync_images``): ``images_done`` are those whose status is ``done``, and
    the boxes are those of the boxes file that belong to a registered image, so a box of an
    image that has no file is not part of the work. A project without boxes has none, and a
    box counts once however it came to be resolved.
    """
    registered = conn.execute("SELECT image_id, status FROM images").fetchall()
    all_boxes = load_boxes(cfg)
    links = _live_links(conn)
    decisions = _latest_decisions(conn)

    boxes_total = boxes_resolved = 0
    for image in registered:
        for box in all_boxes.get(image["image_id"], []):
            boxes_total += 1
            boxes_resolved += _is_resolved(links.get(box["box_id"]),
                                           decisions.get(box["box_id"]))
    return {"images_total": len(registered),
            "images_done": sum(image["status"] == "done" for image in registered),
            "boxes_total": boxes_total, "boxes_resolved": boxes_resolved}


def _is_resolved(linked_annotations: list[int] | None, decision: str | None) -> bool:
    """The one rule of the module: a live annotation on the box, or a box flagged as wrong."""
    return bool(linked_annotations) or decision == "wrong_box"


def _live_links(conn: sqlite3.Connection, image_id: str | None = None) -> dict[str, list[int]]:
    """``{box_id: [annotation numbers]}`` for the annotations that are not deleted.

    Only those of one image if ``image_id`` is given, otherwise those of the whole project. The
    numbers are in ascending order. A box with no such annotation is not in the result.
    """
    sql = ("SELECT l.box_id, l.annotation_id FROM box_links AS l "
           "JOIN annotations AS a ON a.annotation_id = l.annotation_id WHERE a.deleted = 0")
    params: tuple = ()
    if image_id is not None:
        sql += " AND a.image_id = ?"
        params = (image_id,)
    links: dict[str, list[int]] = {}
    for row in conn.execute(sql + " ORDER BY l.annotation_id", params):
        links.setdefault(row["box_id"], []).append(row["annotation_id"])
    return links


def _latest_decisions(conn: sqlite3.Connection, image_id: str | None = None) -> dict[str, str]:
    """``{box_id: latest decision}``, for one image if ``image_id`` is given, else for all.

    The rows are read oldest first and each one replaces what the dict holds for its box, so
    what is left is the row with the highest ``row_id``: the latest verdict. (``row_id`` and not
    the time, which two verdicts made within a millisecond could share.)
    """
    sql = "SELECT box_id, decision FROM box_decisions"
    params: tuple = ()
    if image_id is not None:
        sql += " WHERE image_id = ?"
        params = (image_id,)
    rows = conn.execute(sql + " ORDER BY row_id", params)
    return {row["box_id"]: row["decision"] for row in rows}

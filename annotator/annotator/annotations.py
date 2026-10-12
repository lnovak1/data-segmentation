"""Annotations: one drawn mask with its label, its links to reference boxes, and its history.

An *annotation* is one thing the expert outlined on an image: a lesion, a restoration, anything
that gets a label. An image can have many, and they may overlap. This module is the whole life of
an annotation: ``create_annotation`` saves a new one, ``update_annotation`` changes it (the
drawing, the label, the unsure flag), ``set_links`` changes the boxes it belongs to,
``delete_annotation`` removes it, and ``list_annotations`` / ``get_annotation`` read them. Every
function returns the annotation as a dict, always the same one::

    {"annotation_id", "image_id", "label_id", "label_name", "color", "unsure", "deleted",
     "source", "linked_boxes", "bbox": [x0, y0, x1, y1], "area", "version"}

``label_name`` and ``color`` are the label's current ones, ``bbox`` is the tight box of the mask
in the pixels of the original image (``x1`` and ``y1`` not included), ``linked_boxes`` are the
ids of the boxes it is linked to, and ``source`` says where it comes from: ``"box"`` if it is
linked to a reference box, ``"expert_added"`` if the project has boxes and it is linked to none
(the expert saw something the boxes missed), and ``None`` in a project without boxes.

**Versions.** Nothing the expert does is lost. ``annotations`` holds the *current* state of each
annotation, and every change (the drawing, the label, the unsure flag, the links, the deletion)
adds a row to ``annotation_versions`` and raises ``version`` by one: version 1 is the creation.
The history row says what the annotation looked like at that version, who saved it, when, and how
much work went into it. Each change is *based on* a version: the caller says which one it was
looking at (``base_version``), and if the annotation has moved on since (another tab, another
iPad, a double tap that arrived twice) the change is refused with ``VersionConflictError``, which
tells the current version, instead of overwriting the newer work. A *delete* is a version too:
``deleted`` is set and the row stays, with its history, its mask and its links.

**Mask files.** The mask of an annotation is a 1-bit PNG, cut to the tight box and kept in
full-resolution coordinates (``annotator.masks``), in ``state/instance_masks/``. A file is
named for the annotation and the version that wrote it, ``<annotation_id>_v<version>.png``, is
written once, and is never changed or removed afterwards. A new file is written *only* when the
drawing changes (creating, or updating with a ``mask_png``). A version that changes only the
label, the flag, the links or the deletion uses the file of the version before: its
``mask_path`` is the same, in the ``annotations`` row and in the history row. So the file of a
version is found by following ``mask_path`` (``current_mask_path`` does it for the current one),
never by building ``_v<version>`` from the version number. ``mask_path`` is kept relative to
``state/``, so a project folder, or a backup of one, can be moved.

**Boxes.** When a drawing is saved in a project with boxes, it is linked to the box that holds
most of it (``annotator.boxes.auto_link``). The expert can set the links by hand (``set_links``);
from then on the annotation is ``links_manual``, and drawing it again does not run the automatic
choice again. Links are not versioned in a table of their own: ``box_links`` holds the current
ones and every history row keeps the list of its version in ``linked_boxes``. ``source`` follows
the links, whoever made them. It is about the *annotation*, not the label: linking a lesion that
the boxes missed to a box turns it into a box annotation, and unlinking one makes it
expert-added.

**Who and when.** The ``annotator`` of the ``annotations`` row is its author, who created it;
each history row has the annotator who saved that version. Every time (``created_at``,
``updated_at``, ``saved_at``) is ``annotator.db.utc_now``, because ``annotator.labels`` orders
the label list by the latest ``updated_at`` of the annotations that use each label.
``active_seconds`` and ``stroke_count`` of the row are the totals over all versions; each
history row has the amount that went into that version only (negative, infinite or
not-a-number time counts as 0).

**Transactions.** Every function that writes runs inside ``annotator.db.write_transaction``:
the write lock is taken first, then the annotation is looked at, then it is changed, and the row
and its history row are written together, so two requests that arrive at the same time run one
after the other and the second sees the first's work; it commits before it returns, or changes
nothing if it raises. If the caller already has a transaction open, the function takes part in it
and the caller commits (and, if the caller rolls back, any mask file written meanwhile stays on
the disk with nothing pointing to it, which does no harm). The pure work, decoding and placing
the drawing and choosing the box, is done before the lock is taken. The mask file is written
inside the lock, after every check has passed, because its name has the number of the new
annotation or version, which exists only there; if the transaction then fails, the file is removed
again, so a failed save leaves nothing behind. (Writing it earlier, under its final name, would let
a save that loses a race remove the file of the one that wins.)

**Errors.** ``VersionConflictError``, ``UnknownAnnotationError`` (a ``KeyError``, like
``annotator.images.UnknownImageError``), ``EmptyMaskError`` and ``InvalidMaskError`` (from
``annotator.masks``), ``UnknownLabelError`` (the labels module's ``LabelNotFoundError`` under the
plan's name), ``annotator.boxes.UnknownBoxError`` and ``annotator.images.UnknownImageError``.
"""

import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from annotator import images, masks
from annotator.boxes import UnknownBoxError, auto_link, load_boxes
from annotator.db import utc_now, write_transaction
from annotator.labels import LabelNotFoundError
from annotator.masks import EmptyMaskError
from annotator.project import ProjectConfig

# Where the mask files are, inside the project's state folder.
MASK_FOLDER = "instance_masks"

# The plan calls the error for a label that does not exist UnknownLabelError. The labels module
# already has one for that, so this is another name for it and not a second class.
UnknownLabelError = LabelNotFoundError

# The columns of an annotation that a version can change. A history row records them all but
# ``source`` and ``links_manual``, which describe how the links were made (its ``linked_boxes``
# has the links themselves).
_STATE_COLUMNS = ("label_id", "unsure", "deleted", "source", "links_manual", "mask_path",
                  "x0", "y0", "x1", "y1", "area")

# What the functions that read an annotation start from: the row and the name and colour of its
# label, which are not stored on the annotation, so that renaming a label is seen at once.
_SELECT = ("SELECT a.annotation_id, a.image_id, a.label_id, l.name AS label_name, l.color, "
           "       a.unsure, a.deleted, a.source, a.x0, a.y0, a.x1, a.y1, a.area, a.version "
           "FROM annotations AS a JOIN labels AS l ON l.label_id = a.label_id")


class VersionConflictError(Exception):
    """The annotation is not at the version that the change was based on.

    ``current_version`` is the version it is at now. The caller should load the annotation
    again and decide what to do; nothing was changed.
    """

    def __init__(self, current_version: int):
        super().__init__(f"the annotation is at version {current_version}, not at the version "
                         f"that the change was based on")
        self.current_version = current_version


class UnknownAnnotationError(KeyError):
    """The project has no annotation with the number that was given.

    It is a ``KeyError``: the number is a key that the annotations table does not have.
    ``annotation_id`` is the number that was given. ``str()`` of this error is the plain
    message, where a bare ``KeyError`` would show it in quotes.
    """

    def __init__(self, annotation_id: int):
        super().__init__(f"there is no annotation with the number {annotation_id!r} "
                         f"in the project")
        self.annotation_id = annotation_id

    def __str__(self) -> str:
        return self.args[0]


# --------------------------------------------------------------------------- reading


def get_annotation(conn: sqlite3.Connection, annotation_id: int) -> dict:
    """The annotation as the dict described at the top of this module, deleted or not.

    Raises ``UnknownAnnotationError`` if there is no such annotation.
    """
    row = conn.execute(_SELECT + " WHERE a.annotation_id = ?", (annotation_id,)).fetchone()
    if row is None:
        raise UnknownAnnotationError(annotation_id)
    return _as_dict(conn, row)


def list_annotations(conn: sqlite3.Connection, image_id: str,
                     include_deleted: bool = False) -> list[dict]:
    """The annotations of an image, oldest first, each as the dict described at the top.

    The ones that were deleted are left out unless ``include_deleted`` is true. An image that has
    none, or that does not exist, gives an empty list.
    """
    sql = _SELECT + " WHERE a.image_id = ?"
    if not include_deleted:
        sql += " AND a.deleted = 0"
    rows = conn.execute(sql + " ORDER BY a.annotation_id", (image_id,)).fetchall()
    return [_as_dict(conn, row) for row in rows]


def current_mask_path(conn: sqlite3.Connection, cfg: ProjectConfig, annotation_id: int) -> Path:
    """The file with the mask of the annotation's current version, as an absolute path.

    This is the file to open (``annotator.masks.load_mask``) or to send to the iPad, together
    with the ``bbox`` of the annotation, which says where in the image the mask belongs. It is
    not always named for the current version: see "Mask files" at the top of this module.
    Raises ``UnknownAnnotationError`` if there is no such annotation.
    """
    row = conn.execute("SELECT mask_path FROM annotations WHERE annotation_id = ?",
                       (annotation_id,)).fetchone()
    if row is None:
        raise UnknownAnnotationError(annotation_id)
    return cfg.state_dir / row["mask_path"]


# --------------------------------------------------------------------------- writing


def create_annotation(conn: sqlite3.Connection, cfg: ProjectConfig, image_id: str,
                      client_uuid: str, mask_png: bytes, offset_xy: tuple[int, int],
                      label_id: int, unsure: bool, annotator: str, active_seconds: float,
                      stroke_count: int) -> dict:
    """Save a new annotation, as version 1, and return it.

    ``mask_png`` is the PNG the iPad uploaded and ``offset_xy`` the display pixel where its
    top-left corner is (see ``annotator.masks``). The drawing is put in the pixels of the
    original image, clipped to the image and cut to its tight bounds, and is stored in
    ``state/instance_masks/<annotation_id>_v1.png``. In a project with boxes it is linked to the
    box that holds most of it, if there is one (``annotator.boxes.auto_link`` has the rule), and
    its ``source`` is then ``"box"``; otherwise it is marked ``"expert_added"``. In a project
    without boxes its ``source`` is ``None``.
    ``active_seconds`` and ``stroke_count`` are the time and the strokes it took.

    ``client_uuid`` is made up by the iPad for each new drawing, and makes saving *idempotent*:
    if an annotation with that ``client_uuid`` exists, nothing is saved and that annotation is
    returned as it is now, whatever else this call carried. So a Save that is tapped twice, or
    sent again after a timeout, gives one annotation. (The lookup is made after the write lock
    is taken, so two such requests at the same moment are told apart too.)

    Raises ``UnknownImageError`` for an image that is not registered, ``InvalidMaskError`` for
    a ``mask_png`` that is not a readable PNG, ``EmptyMaskError`` if no pixel of the drawing is
    inside the image, ``UnknownLabelError`` for a label that does not exist, ``ValueError`` for
    a blank ``client_uuid``, ``ProjectError`` if the project's boxes file is damaged, and
    ``FileNotFoundError`` if the file of the registered image has been removed since. Nothing
    is saved, and no file is left, when any of these is raised.
    """
    if not isinstance(client_uuid, str) or not client_uuid.strip():
        raise ValueError("client_uuid is required: it is what makes a repeated save the same save")
    mask, bbox = _place(cfg, image_id, mask_png, offset_xy)
    links = _auto_links(cfg, image_id, mask, bbox)
    seconds, strokes = _effort(active_seconds, stroke_count)

    with _saving(conn) as new_files:
        existing = conn.execute("SELECT annotation_id FROM annotations WHERE client_uuid = ?",
                                (client_uuid,)).fetchone()
        if existing is not None:
            return get_annotation(conn, existing["annotation_id"])
        _require_label(conn, label_id)

        now = utc_now()
        state = {"label_id": label_id, "unsure": int(bool(unsure)), "deleted": 0,
                 "source": _source(cfg, links), "links_manual": 0, "mask_path": "",
                 "x0": bbox[0], "y0": bbox[1], "x1": bbox[2], "y1": bbox[3],
                 "area": int(np.count_nonzero(mask))}
        cursor = conn.execute(
            "INSERT INTO annotations(client_uuid, image_id, label_id, annotator, source, unsure, "
            "  deleted, links_manual, mask_path, x0, y0, x1, y1, area, created_at, updated_at, "
            "  active_seconds, stroke_count, version) "
            "VALUES (:client_uuid, :image_id, :label_id, :annotator, :source, :unsure, "
            "  :deleted, :links_manual, :mask_path, :x0, :y0, :x1, :y1, :area, :now, :now, "
            "  :seconds, :strokes, 1)",
            {**state, "client_uuid": client_uuid, "image_id": image_id, "annotator": annotator,
             "now": now, "seconds": seconds, "strokes": strokes})
        annotation_id = cursor.lastrowid

        # The file is named for the annotation, which has a number only now. The row was written
        # with an empty path, which nobody can see before the transaction ends, and gets its
        # real one here.
        state["mask_path"] = _write_mask(cfg, new_files, annotation_id, 1, mask)
        conn.execute("UPDATE annotations SET mask_path = ? WHERE annotation_id = ?",
                     (state["mask_path"], annotation_id))
        _set_box_links(conn, annotation_id, links)
        _add_history_row(conn, annotation_id, 1, state, links, annotator, now, seconds, strokes)
        return get_annotation(conn, annotation_id)


def update_annotation(conn: sqlite3.Connection, cfg: ProjectConfig, annotation_id: int,
                      base_version: int, annotator: str, *, mask_png: bytes | None = None,
                      offset_xy: tuple[int, int] | None = None, label_id: int | None = None,
                      unsure: bool | None = None, active_seconds: float = 0.0,
                      stroke_count: int = 0) -> dict:
    """Change an annotation, as a new version, and return it.

    ``base_version`` is the version the caller is looking at. Only what is given changes:

    * ``mask_png`` with ``offset_xy`` is a new drawing, put in the image exactly as
      ``create_annotation`` does. It is written to a file of its own, ``<id>_v<new version>.png``;
      the old file stays. Unless the links were set by hand (``links_manual``), the box is
      chosen again for the new drawing, and so is ``source``;
    * ``label_id`` is a new label;
    * ``unsure`` is a new value of the flag.

    ``active_seconds`` and ``stroke_count`` are the time and the strokes of *this* change, and
    are added to the totals of the annotation. Every call that is accepted makes a version, even
    one that gives nothing new: it is a request to save, and the history is a record of saves.
    A deleted annotation can be updated too, and it stays deleted.

    Raises ``VersionConflictError`` if ``base_version`` is not the current version,
    ``UnknownAnnotationError``, ``UnknownLabelError``, ``InvalidMaskError`` and
    ``EmptyMaskError`` as ``create_annotation`` does, and ``ValueError`` for a ``mask_png``
    given without ``offset_xy``. Nothing is changed, and no file is left, when one is raised.
    """
    if mask_png is not None and offset_xy is None:
        raise ValueError("a new mask needs its offset_xy: the display pixel where its "
                         "top-left corner is")
    placed = None
    if mask_png is not None:
        image_id = _image_id_of(conn, annotation_id)
        mask, bbox = _place(cfg, image_id, mask_png, offset_xy)
        placed = (mask, bbox, _auto_links(cfg, image_id, mask, bbox))
    seconds, strokes = _effort(active_seconds, stroke_count)

    with _saving(conn) as new_files:
        current = _current(conn, annotation_id, base_version)
        changes: dict = {}
        links = None  # None: the links stay as they are
        if label_id is not None:
            _require_label(conn, label_id)
            changes["label_id"] = label_id
        if unsure is not None:
            changes["unsure"] = int(bool(unsure))
        if placed is not None:
            mask, bbox, chosen = placed
            path = _write_mask(cfg, new_files, annotation_id, _next_version(current), mask)
            changes.update(mask_path=path, x0=bbox[0], y0=bbox[1], x1=bbox[2], y1=bbox[3],
                           area=int(np.count_nonzero(mask)))
            if not current["links_manual"]:
                links = chosen
                changes["source"] = _source(cfg, links)
        _save_version(conn, current, annotator, changes, links, seconds, strokes)
        return get_annotation(conn, annotation_id)


def delete_annotation(conn: sqlite3.Connection, annotation_id: int, base_version: int,
                      annotator: str) -> dict:
    """Delete an annotation, softly, as a new version, and return it with ``deleted`` true.

    The row, the history, the mask file and the links stay; the annotation is left out of
    ``list_annotations`` (unless asked for) and stops resolving its boxes. Raises
    ``VersionConflictError`` if ``base_version`` is not the current version and
    ``UnknownAnnotationError`` if there is no such annotation.
    """
    with write_transaction(conn):
        current = _current(conn, annotation_id, base_version)
        _save_version(conn, current, annotator, {"deleted": 1}, None, 0.0, 0)
        return get_annotation(conn, annotation_id)


def set_links(conn: sqlite3.Connection, cfg: ProjectConfig, annotation_id: int,
              base_version: int, box_ids: list[str], annotator: str) -> dict:
    """Set by hand the boxes that an annotation is linked to, as a new version, and return it.

    ``box_ids`` replaces the links the annotation has (an empty list takes them all away); the
    order does not matter and an id given twice counts once. The boxes must be boxes of the
    annotation's image. The annotation becomes ``links_manual``, so that drawing it again does not
    choose the box again, and its ``source`` becomes ``"box"`` if it has links and
    ``"expert_added"`` if it has none (``None`` in a project without boxes). The drawing is not
    changed, and so is not saved again.

    Raises ``UnknownBoxError`` for an id that is not a box of the image (and nothing is changed,
    even if other ids were good), ``VersionConflictError`` and ``UnknownAnnotationError`` as
    ``update_annotation`` does.
    """
    wanted = sorted(set(box_ids))
    with write_transaction(conn):
        current = _current(conn, annotation_id, base_version)
        on_the_image = {box["box_id"] for box in load_boxes(cfg).get(current["image_id"], [])}
        for box_id in wanted:
            if box_id not in on_the_image:
                raise UnknownBoxError(box_id, current["image_id"])
        changes = {"links_manual": 1, "source": _source(cfg, wanted)}
        _save_version(conn, current, annotator, changes, wanted, 0.0, 0)
        return get_annotation(conn, annotation_id)


# --------------------------------------------------------------------------- the pieces


@contextmanager
def _saving(conn: sqlite3.Connection) -> Iterator[list[Path]]:
    """``write_transaction``, plus: the mask files written inside it are removed if it fails.

    The block gets a list. A function that writes a mask file puts its path on the list first,
    and if the block raises, or the commit at the end does, every file on the list is removed
    before the error goes on. A file on the list was made by this very save, under a name that no
    saved version has (a new annotation, or a new version), so nothing that is kept is removed.
    """
    new_files: list[Path] = []
    try:
        with write_transaction(conn):
            yield new_files
    except BaseException:
        for path in new_files:
            path.unlink(missing_ok=True)
        raise


def _place(cfg: ProjectConfig, image_id: str, mask_png: bytes, offset_xy: tuple[int, int]
           ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """The drawing in the pixels of the original image: ``(mask, bbox)`` as ``place_mask`` gives.

    The scale between the display image and the original is worked out from the size of the
    original, the same way ``annotator.images.display_image`` does. Raises ``UnknownImageError``,
    ``InvalidMaskError`` or ``EmptyMaskError``.
    """
    size = images.image_size(cfg, image_id)
    scale = images.display_scale(*size)
    placed = masks.place_mask(masks.decode_mask_png(mask_png), offset_xy, scale, size)
    if placed is None:
        raise EmptyMaskError("the drawing has no pixel inside the image")
    return placed


def _auto_links(cfg: ProjectConfig, image_id: str, mask: np.ndarray,
                bbox: tuple[int, int, int, int]) -> list[str]:
    """The boxes to link a new drawing to: the one box that ``auto_link`` chooses, or none."""
    box_id = auto_link(mask, bbox, load_boxes(cfg).get(image_id, []))
    return [] if box_id is None else [box_id]


def _source(cfg: ProjectConfig, links: list[str]) -> str | None:
    """``source`` for an annotation with these links: see the top of this module."""
    if cfg.boxes_file is None:
        return None
    return "box" if links else "expert_added"


def _effort(active_seconds: float, stroke_count: int) -> tuple[float, int]:
    """The time and the strokes to add up: what makes no sense (negative, infinite, NaN) is 0."""
    seconds = float(active_seconds)
    return (seconds if math.isfinite(seconds) and seconds > 0 else 0.0,
            max(0, int(stroke_count)))


def _require_label(conn: sqlite3.Connection, label_id: int) -> None:
    """Raise ``UnknownLabelError`` unless the project has the label."""
    if conn.execute("SELECT 1 FROM labels WHERE label_id = ?", (label_id,)).fetchone() is None:
        raise UnknownLabelError(f"there is no label with the number {label_id!r}")


def _image_id_of(conn: sqlite3.Connection, annotation_id: int) -> str:
    """The image an annotation is on (which never changes); ``UnknownAnnotationError`` if none."""
    row = conn.execute("SELECT image_id FROM annotations WHERE annotation_id = ?",
                       (annotation_id,)).fetchone()
    if row is None:
        raise UnknownAnnotationError(annotation_id)
    return row["image_id"]


def _current(conn: sqlite3.Connection, annotation_id: int, base_version: int) -> sqlite3.Row:
    """The row of an annotation that is at ``base_version``; the first thing a change looks at.

    Raises ``UnknownAnnotationError``, or ``VersionConflictError`` if the annotation is at
    another version. Call it inside the write lock, so that the answer is still true when the
    change is written.
    """
    row = conn.execute("SELECT * FROM annotations WHERE annotation_id = ?",
                       (annotation_id,)).fetchone()
    if row is None:
        raise UnknownAnnotationError(annotation_id)
    if row["version"] != base_version:
        raise VersionConflictError(row["version"])
    return row


def _next_version(current: sqlite3.Row) -> int:
    """The number that the version after ``current`` gets."""
    return current["version"] + 1


def _write_mask(cfg: ProjectConfig, new_files: list[Path], annotation_id: int, version: int,
                mask: np.ndarray) -> str:
    """Write the mask file of a version and return its path as kept in the database.

    The path is relative to the project's ``state/`` folder and always uses ``/``. The file is
    put on ``new_files`` before it is written (see ``_saving``).
    """
    relative = f"{MASK_FOLDER}/{annotation_id}_v{version}.png"
    new_files.append(cfg.state_dir / relative)
    masks.save_mask(cfg.state_dir / relative, mask)
    return relative


def _set_box_links(conn: sqlite3.Connection, annotation_id: int, box_ids: list[str]) -> None:
    """Make ``box_ids`` the boxes the annotation is linked to (the current ones, not history)."""
    conn.execute("DELETE FROM box_links WHERE annotation_id = ?", (annotation_id,))
    conn.executemany("INSERT INTO box_links(box_id, annotation_id) VALUES (?, ?)",
                     [(box_id, annotation_id) for box_id in box_ids])


def _linked_boxes(conn: sqlite3.Connection, annotation_id: int) -> list[str]:
    """The ids of the boxes the annotation is linked to now, in alphabetical order."""
    rows = conn.execute("SELECT box_id FROM box_links WHERE annotation_id = ? ORDER BY box_id",
                        (annotation_id,))
    return [row["box_id"] for row in rows]


def _save_version(conn: sqlite3.Connection, current: sqlite3.Row, annotator: str,
                  changes: dict, links: list[str] | None, seconds: float, strokes: int) -> None:
    """Make the version after ``current``: the new state in the row, and the history row.

    ``changes`` are the columns from ``_STATE_COLUMNS`` that differ from ``current``; the others
    are carried over, which is how a version that does not draw anything keeps the mask path of
    the one before. ``links`` is the new list of box ids, or ``None`` if the links stay.
    ``seconds`` and ``strokes`` are added to the totals of the row. Call it inside the write
    lock, with the row ``_current`` returned.
    """
    annotation_id, version, now = current["annotation_id"], _next_version(current), utc_now()
    state = {column: current[column] for column in _STATE_COLUMNS} | changes
    conn.execute(
        "UPDATE annotations SET label_id = :label_id, unsure = :unsure, deleted = :deleted, "
        "  source = :source, links_manual = :links_manual, mask_path = :mask_path, "
        "  x0 = :x0, y0 = :y0, x1 = :x1, y1 = :y1, area = :area, updated_at = :now, "
        "  active_seconds = active_seconds + :seconds, stroke_count = stroke_count + :strokes, "
        "  version = :version WHERE annotation_id = :annotation_id",
        {**state, "now": now, "seconds": seconds, "strokes": strokes, "version": version,
         "annotation_id": annotation_id})
    if links is not None:
        _set_box_links(conn, annotation_id, links)
    linked = _linked_boxes(conn, annotation_id)
    _add_history_row(conn, annotation_id, version, state, linked, annotator, now, seconds, strokes)


def _add_history_row(conn: sqlite3.Connection, annotation_id: int, version: int, state: dict,
                     linked_boxes: list[str], annotator: str, saved_at: str, seconds: float,
                     strokes: int) -> None:
    """Add the row of ``annotation_versions`` that records one version of an annotation."""
    conn.execute(
        "INSERT INTO annotation_versions(annotation_id, version, label_id, unsure, deleted, "
        "  mask_path, x0, y0, x1, y1, area, linked_boxes, annotator, saved_at, active_seconds, "
        "  stroke_count) "
        "VALUES (:annotation_id, :version, :label_id, :unsure, :deleted, :mask_path, "
        "  :x0, :y0, :x1, :y1, :area, :linked_boxes, :annotator, :saved_at, :seconds, :strokes)",
        {**state, "annotation_id": annotation_id, "version": version,
         "linked_boxes": json.dumps(linked_boxes), "annotator": annotator,
         "saved_at": saved_at, "seconds": seconds, "strokes": strokes})


def _as_dict(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    """An annotation as the dict that every function of this module returns."""
    return {"annotation_id": row["annotation_id"], "image_id": row["image_id"],
            "label_id": row["label_id"], "label_name": row["label_name"], "color": row["color"],
            "unsure": bool(row["unsure"]), "deleted": bool(row["deleted"]),
            "source": row["source"], "linked_boxes": _linked_boxes(conn, row["annotation_id"]),
            "bbox": [row["x0"], row["y0"], row["x1"], row["y1"]], "area": row["area"],
            "version": row["version"]}

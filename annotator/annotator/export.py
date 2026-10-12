"""Export: write the annotations of a project in the shared format that the training code reads.

The annotator keeps its work in a database and in one small mask file per annotation. That suits
drawing, editing and the history, but a network is trained on pictures of labels, one per image.
``export_project`` makes those pictures. The format is a contract between this project and the
training project, which never import each other, so it is written down here in full. It is plain
files in the project's ``export_dir``::

    labels.json                   the label list
    manifest.csv                  one row per image of the project
    semantic/<image_id>.png       the label of every pixel
    instances/<image_id>.png      the annotation of every pixel
    instances/<image_id>.json     what each annotation of the image is

The text files (JSON and CSV) are UTF-8, so label names keep their accents. Next to them is a
hidden file, ``.annotator-export``, that says which project the export is of,
``{"project": "CariesXrays"}``. It is the annotator's own (see "Replacing the previous export"
below): the training code reads only the four entries above, and a name that starts with a dot
is not one of them.

**labels.json** is ``[{"id": 1, "name": "Cárie", "color": "#e6194b"}, ...]``, every label of the
project, sorted by ``id``. The ``id`` is the number that the semantic masks hold. Names are the
current ones: a renamed label shows its new name everywhere.

**semantic/<image_id>.png** is a PNG of mode ``L`` (8 bits, grey), the size of the original image.
A pixel holds ``0`` for background, the ``id`` of a label (1 to 254), or ``255``, "ignore":

* where annotations overlap, the **smallest** one decides, so a small lesion drawn inside a large
  area keeps its own label. Size is the area, the number of pixels of the annotation. Two
  annotations with exactly the same area are decided by their number: **the lower
  ``annotation_id`` (the older one) wins**. The same rule picks the instance of a pixel, below;
* an annotation the expert marked *unsure* never decides a pixel that a certain annotation
  covers, even when the unsure one is smaller. A pixel covered **only** by unsure annotations is
  ``255``, so that training and scoring skip it instead of calling it background.

**instances/<image_id>.png** is a PNG of mode ``I;16`` (16 bits, grey), the same size. A pixel
holds the *index* of the annotation that wins it, by the rule above (unsure ones included, they
are annotations like the others), or ``0`` where there is none. The indexes are ``1`` to ``N`` in
``annotation_id`` order among the annotations of the image that are not deleted. A deleted
annotation is never exported: it takes no index and no pixel.

**instances/<image_id>.json** says what each index is::

    {"image_id": "img_a", "width": 300, "height": 200, "status": "done",
     "wrong_boxes": ["img_a_b01"],
     "instances": [{"index": 1, "annotation_id": 7, "label_id": 3, "label": "Cárie",
                    "unsure": false, "source": "box", "linked_boxes": ["img_a_b00"],
                    "bbox": [50, 50, 90, 90], "area": 1600,
                    "hidden_runs": [[60, 55, 65], [61, 55, 65]]}, ...]}

``status`` is the image's status. ``wrong_boxes`` are the reference boxes of the image that the
expert flagged as wrong (their latest verdict is "wrong box"; a flag that was taken back does not
count), in the order of the boxes file. For each instance: ``source`` is ``"box"`` when the
annotation is linked to a reference box, ``"expert_added"`` when the project has boxes and it is
linked to none, and ``null`` in a project without boxes; ``linked_boxes`` are its boxes;
``bbox`` is ``[x0, y0, x1, y1]``, the smallest rectangle that holds it, with ``x1`` and ``y1`` not
included; ``area`` is its number of pixels.

The picture shows each pixel as one instance only, so where a bigger annotation is covered by a
smaller one, the bigger one looks smaller than it is. ``hidden_runs`` gives that part back: the
pixels of the instance that the picture shows as *another*, smaller instance, written as row
runs ``[y, x0, x1]``, the pixels ``x0`` to ``x1 - 1`` of row ``y`` of the image, ``x1`` not
included, in the order of the rows and then of ``x0``. So the whole mask of an instance is the
pixels of the picture equal to its index, plus its runs. ``reconstruct_instances`` does exactly
that, and gives back every annotation as it was drawn, overlaps included::

    masks = reconstruct_instances("instances/img_a.png", "instances/img_a.json")
    masks[1]          # a boolean array, the size of the image: the pixels of instance 1

**manifest.csv** (comma separated, a header row, lines ending in ``\\n``) has one row for
**every** image registered in the project, whether it was exported or not, sorted by
``image_id``. The columns are, in this order:

    image_id, status, annotator, n_annotations, annotations_by_label, boxes_total, boxes_linked,
    boxes_wrong, n_expert_added, done_at

``status`` is todo, in_progress, done or skipped; ``annotator`` is whoever last changed the
status (empty if nobody did); ``n_annotations`` counts the annotations that are not deleted;
``annotations_by_label`` is a JSON object ``{"label name": count}`` (``{}`` for none; the quotes
inside a CSV field are doubled, as the ``csv`` module does and reads); ``boxes_total`` is how many
reference boxes the image has, ``boxes_linked`` how many of them have at least one annotation and
``boxes_wrong`` how many are flagged wrong (all 0 in a project without boxes);
``n_expert_added`` counts the annotations with ``source`` ``"expert_added"``; ``done_at`` is when
the image was marked done, and empty unless its status is done now.

**Which images get masks.** An image is exported (its three files are written) if its status is
``done``, **or** it has at least one annotation that is not deleted, **or** at least one of its
boxes is flagged wrong. A done image with nothing drawn is exported with blank masks: the expert
looked and found nothing, which is information. The other images are only in the manifest. Only
the images with status ``done`` are finished work; the others are exported as they stand.

**Replacing the previous export.** The new export is built in a hidden folder next to
``export_dir`` (``.<name>.building-<random>``) and put in place only when it is complete: the old
folder is renamed to ``.<name>.old-<random>``, the new one is renamed to ``export_dir``, and the
old one is deleted. These are separate steps, **not one atomic operation**. Someone who looks
at ``export_dir`` between the two renames finds no folder, and if the program is killed in
that moment ``export_dir`` stays missing until the next export (the previous export is then
in the ``.old-`` folder and the new one in the ``.building-`` folder; renaming either to
``export_dir`` by hand also works). In every other case a failed export leaves ``export_dir``
exactly as it was and removes its temporary folder. Everything in ``export_dir`` goes with the
old folder, so ``export_dir`` must hold nothing but an earlier export of the same project, and
``export_project`` checks that first (``check_export_dir``): it replaces a folder that does not
exist yet, an empty one, or one with an earlier export of this project, and refuses anything
else (a project's folder, its ``state/`` or ``backups/``, the images, a folder with files of its
own, the export of another project) without changing anything.

**Consistency.** The server keeps working while an export runs, so the export reads the whole
database in one read transaction, before it does anything slow. Whatever it writes is the
state at that one moment. The mask files need no such care: a mask file is written once and
never changed or removed, so the files that the snapshot points to are still there.
"""

import csv
import json
import os
import shutil
import sqlite3
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from annotator.annotations import current_mask_path, list_annotations
from annotator.backup import BACKUP_FOLDER
from annotator.boxes import box_status
from annotator.images import image_size, save_png_atomic
from annotator.labels import list_labels
from annotator.masks import load_mask
from annotator.project import STATE_FOLDER, ProjectConfig, ProjectError, project_folders

# What a pixel of a semantic mask holds where only unsure annotations were drawn: "ignore". The
# label numbers are 1 to 254 and 0 is background, so 255 is free for it (see annotator.labels).
IGNORE = 255

# The columns of manifest.csv, in the order of the file.
MANIFEST_COLUMNS = ("image_id", "status", "annotator", "n_annotations", "annotations_by_label",
                    "boxes_total", "boxes_linked", "boxes_wrong", "n_expert_added", "done_at")

# The hidden file in every export that says which project it is of: {"project": "<name>"}.
MARKER_FILE = ".annotator-export"

# What an export writes at the top of its folder (the marker aside): the only things that may be
# in an existing export_dir, since replacing the folder deletes whatever is in it.
_EXPORT_FILES = ("labels.json", "manifest.csv")
_EXPORT_FOLDERS = ("semantic", "instances")


@dataclass
class _Image:
    """What the export needs to know about one image of the project, read from the database.

    ``annotations`` are the ones that are not deleted, by annotation number, as
    ``annotator.annotations.list_annotations`` gives them; ``mask_files`` maps each annotation
    number to the file with its current mask; ``boxes`` are the boxes of the image as
    ``annotator.boxes.box_status`` gives them (empty for an image without boxes).
    """

    image_id: str
    status: str
    annotator: str | None
    done_at: str | None
    annotations: list[dict]
    mask_files: dict[int, Path]
    boxes: list[dict]

    @property
    def wrong_boxes(self) -> list[str]:
        """The ids of the boxes whose latest verdict is "wrong box", in the order of the file."""
        return [box["box_id"] for box in self.boxes if box["decision"] == "wrong_box"]

    @property
    def is_exported(self) -> bool:
        """Whether the image gets masks: done, or annotated, or with a box flagged wrong."""
        return self.status == "done" or bool(self.annotations) or bool(self.wrong_boxes)


@dataclass
class _Shape:
    """One annotation of an image, ready to be painted: its index, its data and its mask."""

    index: int
    annotation: dict
    mask: np.ndarray  # as stored: cut to the annotation's bounds

    @property
    def window(self) -> tuple[slice, slice]:
        """Where the mask belongs in the full image: ``image[window]`` has the mask's shape."""
        x0, y0, x1, y1 = self.annotation["bbox"]
        return slice(y0, y1), slice(x0, x1)


# --------------------------------------------------------------------------- the export


def export_project(conn: sqlite3.Connection, cfg: ProjectConfig) -> dict:
    """Write the project's export into ``cfg.export_dir`` and return counts of what it holds.

    The files and their formats are described at the top of this module. They are built in a
    temporary folder next to ``export_dir`` and then swapped in; see "Replacing the previous
    export" there for what that does and does not guarantee. The previous export, if any, is
    replaced as a whole.

    Returns ``{"labels", "images_total", "images_exported", "images_done", "annotations"}``:
    the number of labels, of images in the manifest (the registered images), of images that got
    masks, of images whose status is done, and of annotations written.

    Raises ``ProjectError`` if ``export_dir`` may not be replaced (``check_export_dir``), if an
    image file or an annotation's mask file is missing or unreadable, or if a mask does not fit
    its bounds in the image (a damaged project; better to stop than to write a wrong export),
    and whatever ``annotator.boxes.load_boxes`` raises for a damaged boxes file. Nothing at
    ``export_dir`` is changed, and no temporary folder is left, when any error is raised.
    """
    check_export_dir(cfg)

    with _snapshot(conn):
        labels = sorted(list_labels(conn), key=lambda label: label["label_id"])
        rows = conn.execute("SELECT image_id, status, annotator, done_at FROM images "
                            "ORDER BY image_id").fetchall()
        images = [_read_image(conn, cfg, row) for row in rows]
    exported = [image for image in images if image.is_exported]

    target = cfg.export_dir
    target.parent.mkdir(parents=True, exist_ok=True)
    building = target.with_name(f".{target.name}.building-{uuid.uuid4().hex[:8]}")
    building.mkdir()
    try:
        (building / "semantic").mkdir()
        (building / "instances").mkdir()
        _write_marker(building, cfg.name)
        _write_labels(building, labels)
        _write_manifest(building, images)
        for image in exported:
            _write_image(cfg, building, image)
        _swap_in(building, target)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise

    return {"labels": len(labels), "images_total": len(images),
            "images_exported": len(exported),
            "images_done": sum(image.status == "done" for image in images),
            "annotations": sum(len(image.annotations) for image in exported)}


def reconstruct_instances(png_path: Path, json_path: Path) -> dict[int, np.ndarray]:
    """Read an exported image back into one full-size mask per annotation.

    ``png_path`` is ``instances/<image_id>.png`` and ``json_path`` the ``.json`` next to it.
    Returns ``{index: mask}`` with an entry for every instance of the sidecar. Each mask is a
    boolean array of the image's size (rows, then columns), ``True`` on the annotation's pixels.

    The pixels of an instance are the pixels of the picture that hold its index, plus its
    ``hidden_runs``: the picture shows a pixel that two annotations cover as the smaller one
    only, and the runs give the bigger one its pixels back. The result is exactly the mask that
    was drawn, also for an instance that is covered so completely that the picture does not
    show it at all. An image with no annotation gives ``{}``.
    """
    with Image.open(png_path) as picture:
        indexes = np.asarray(picture)
    sidecar = json.loads(Path(json_path).read_text(encoding="utf-8"))

    masks = {}
    for instance in sidecar["instances"]:
        mask = indexes == instance["index"]
        for y, x0, x1 in instance["hidden_runs"]:
            mask[y, x0:x1] = True
        masks[instance["index"]] = mask
    return masks


# --------------------------------------------------------------------------- reading the database


@contextmanager
def _snapshot(conn: sqlite3.Connection) -> Iterator[None]:
    """Make everything read inside the block see the database as it was when the block began.

    The database is in WAL mode, where a read transaction keeps seeing the data as it was at its
    first read, however many saves are committed meanwhile (and without holding them up). Python
    does not start a transaction for a ``SELECT`` by itself, so each question would see the
    newest data; ``BEGIN`` makes the questions of the block one transaction. It is only read, so
    it is rolled back at the end, which lets go of the snapshot. If the caller already has a
    transaction open, the block takes part in it and leaves it open, as
    ``annotator.db.write_transaction`` does.
    """
    if conn.in_transaction:
        yield
        return
    conn.execute("BEGIN")
    try:
        yield
    finally:
        conn.rollback()


def _read_image(conn: sqlite3.Connection, cfg: ProjectConfig, row: sqlite3.Row) -> _Image:
    """Everything the export needs from the database about the image of an ``images`` row."""
    annotations = list_annotations(conn, row["image_id"])
    return _Image(
        image_id=row["image_id"], status=row["status"], annotator=row["annotator"],
        done_at=row["done_at"], annotations=annotations,
        # The current file is not always named for the current version: use current_mask_path.
        mask_files={annotation["annotation_id"]:
                    current_mask_path(conn, cfg, annotation["annotation_id"])
                    for annotation in annotations},
        boxes=box_status(conn, cfg, row["image_id"]))


# --------------------------------------------------------------------------- writing the files


def _write_marker(folder: Path, project: str) -> None:
    """Write the hidden ``.annotator-export``: ``{"project": "<name>"}`` (see ``check_export_dir``)."""
    (folder / MARKER_FILE).write_text(json.dumps({"project": project}) + "\n", encoding="utf-8")


def _write_labels(folder: Path, labels: list[dict]) -> None:
    """Write ``labels.json``: ``[{"id", "name", "color"}]``, in the order of ``labels``."""
    listing = [{"id": label["label_id"], "name": label["name"], "color": label["color"]}
               for label in labels]
    (folder / "labels.json").write_text(
        json.dumps(listing, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_manifest(folder: Path, images: list[_Image]) -> None:
    """Write ``manifest.csv``: the header, then one row for each of ``images``."""
    with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(_manifest_row(image) for image in images)


def _manifest_row(image: _Image) -> dict:
    """The manifest row of an image, as a dict with a key for each of ``MANIFEST_COLUMNS``."""
    # Counted by (label number, name), so that the names come out in the order of the numbers.
    per_label = Counter((annotation["label_id"], annotation["label_name"])
                        for annotation in image.annotations)
    return {
        "image_id": image.image_id,
        "status": image.status,
        "annotator": image.annotator or "",
        "n_annotations": len(image.annotations),
        "annotations_by_label": json.dumps(
            {name: count for (_, name), count in sorted(per_label.items())},
            ensure_ascii=False),
        "boxes_total": len(image.boxes),
        "boxes_linked": sum(bool(box["linked_annotations"]) for box in image.boxes),
        "boxes_wrong": len(image.wrong_boxes),
        "n_expert_added": sum(annotation["source"] == "expert_added"
                              for annotation in image.annotations),
        # images.done_at keeps the last time the image became done, even if it was opened again
        # since (see annotator.images.set_status); it only means something while it is done.
        "done_at": (image.done_at or "") if image.status == "done" else "",
    }


def _write_image(cfg: ProjectConfig, folder: Path, image: _Image) -> None:
    """Write the three files of an exported image: its semantic mask, instance picture, sidecar."""
    width, height = _original_size(cfg, image.image_id)
    shapes = [_Shape(index, annotation, _stored_mask(cfg, image, annotation, width, height))
              for index, annotation in enumerate(image.annotations, start=1)]
    semantic, picture = _paint(shapes, width, height)

    sidecar = {
        "image_id": image.image_id, "width": width, "height": height, "status": image.status,
        "wrong_boxes": image.wrong_boxes,
        "instances": [
            {"index": shape.index, "annotation_id": shape.annotation["annotation_id"],
             "label_id": shape.annotation["label_id"], "label": shape.annotation["label_name"],
             "unsure": shape.annotation["unsure"], "source": shape.annotation["source"],
             "linked_boxes": shape.annotation["linked_boxes"], "bbox": shape.annotation["bbox"],
             "area": shape.annotation["area"], "hidden_runs": _hidden_runs(shape, picture)}
            for shape in shapes],
    }
    save_png_atomic(folder / "semantic" / f"{image.image_id}.png", Image.fromarray(semantic))
    save_png_atomic(folder / "instances" / f"{image.image_id}.png", Image.fromarray(picture))
    (folder / "instances" / f"{image.image_id}.json").write_text(
        json.dumps(sidecar, ensure_ascii=False) + "\n", encoding="utf-8")


def _original_size(cfg: ProjectConfig, image_id: str) -> tuple[int, int]:
    """``(width, height)`` of the original image file; ``ProjectError`` if it cannot be read."""
    try:
        return image_size(cfg, image_id)
    except OSError as error:  # the file is gone (FileNotFoundError), or is not a picture
        raise ProjectError(f"the file of the image {image_id!r} cannot be read from "
                           f"{cfg.images_dir}: {error}") from error


def _stored_mask(cfg: ProjectConfig, image: _Image, annotation: dict, width: int,
                 height: int) -> np.ndarray:
    """The mask file of an annotation, read and checked against the bounds in the database.

    Raises ``ProjectError`` if the file cannot be read, or if its picture is not the size that
    the bounds say or the bounds are not inside the image. Painting such a mask would put it in
    the wrong place, or fail with an error that does not say which annotation is at fault.
    """
    path = image.mask_files[annotation["annotation_id"]]
    who = f"annotation {annotation['annotation_id']} of the image {image.image_id!r}"
    try:
        mask = load_mask(path)
    except OSError as error:  # missing (FileNotFoundError) or damaged
        raise ProjectError(f"{who}: its mask file cannot be read ({path}): {error}") from error
    x0, y0, x1, y1 = annotation["bbox"]
    if mask.shape != (y1 - y0, x1 - x0) or x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ProjectError(
            f"{who}: its mask file ({path}) does not fit its bounds {annotation['bbox']} in "
            f"the {width} x {height} image; its picture is {mask.shape[1]} x {mask.shape[0]}")
    return mask


def _paint(shapes: list[_Shape], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Paint the semantic mask and the instance picture of an image; return ``(semantic, picture)``.

    The rule is "the smallest annotation decides, the lower number if the areas are equal". It is
    done by painting from the biggest to the smallest, so that a pixel ends up with whatever was
    painted last, the winner. Sorting by ``(area, annotation_id)``, biggest first, puts the
    smallest area last and, among equal areas, the lowest number last.

    The semantic mask needs two passes. Unsure annotations are painted first, all as ``IGNORE``;
    then the certain ones paint their labels over them. A certain annotation therefore wins its
    pixels even from a smaller unsure one, and what is left as ``IGNORE`` is covered by unsure
    annotations only. The instance picture has one pass over all the annotations.
    """
    semantic = np.zeros((height, width), dtype=np.uint8)
    picture = np.zeros((height, width), dtype=np.uint16)
    biggest_first = sorted(
        shapes, key=lambda shape: (shape.annotation["area"], shape.annotation["annotation_id"]),
        reverse=True)
    for shape in biggest_first:
        if shape.annotation["unsure"]:
            semantic[shape.window][shape.mask] = IGNORE
    for shape in biggest_first:
        if not shape.annotation["unsure"]:
            semantic[shape.window][shape.mask] = shape.annotation["label_id"]
        picture[shape.window][shape.mask] = shape.index
    return semantic, picture


def _hidden_runs(shape: _Shape, picture: np.ndarray) -> list[list[int]]:
    """The pixels of an annotation that the instance picture shows as another one, as row runs."""
    x0, y0, _, _ = shape.annotation["bbox"]
    hidden = shape.mask & (picture[shape.window] != shape.index)
    return _row_runs(hidden, x0, y0)


def _row_runs(pixels: np.ndarray, x_offset: int, y_offset: int) -> list[list[int]]:
    """The ``True`` pixels of a 2-D boolean array as ``[y, x0, x1]`` runs, ``x1`` not included.

    Runs are listed row by row, left to right. ``x_offset`` and ``y_offset`` are where the array's
    top-left corner is in the image, added so that the runs are in the image's coordinates. The
    run starts and ends are found by putting a ``False`` column at each side of every row and
    looking at where the value changes: from ``False`` to ``True`` starts a run, and from ``True``
    to ``False`` ends one (the end is then the first column after the run, as wanted). The numbers
    are plain Python ints, which is what ``json`` needs.
    """
    if not pixels.any():
        return []
    padded = np.pad(pixels, ((0, 0), (1, 1))).astype(np.int8)
    change = np.diff(padded, axis=1)
    # np.nonzero lists the places row by row, so the n-th start and the n-th end are one run.
    rows, starts = np.nonzero(change == 1)
    _, ends = np.nonzero(change == -1)
    return np.column_stack((rows + y_offset, starts + x_offset, ends + x_offset)).tolist()


# --------------------------------------------------------------------------- replacing the folder


def check_export_dir(cfg: ProjectConfig) -> None:
    """Raise ``ProjectError`` unless an export may replace ``cfg.export_dir`` as a whole.

    Putting a new export in place deletes the old ``export_dir`` with everything in it (see
    "Replacing the previous export" at the top of this module). A mistyped setting, such as
    ``--export data/cariesxrays`` instead of ``data/cariesxrays/expert``, or the folder of another
    project, would delete what is there. So what may be replaced is a short list, and everything
    else is refused:

    * **Where it is.** It must not be, or hold, anything a project is made of: the project's own
      folder, its images folder, boxes file or queue file, or the folder of any project of the
      projects folder (the folder that holds this project's folder, ``cfg.dir.parent``); and it
      must not be inside the ``state/`` folder (the database and the masks) or the ``backups/``
      folder of any of them, this project included.
    * **What it holds.** A folder that does not exist yet is fine (the export makes it), and so is
      an empty one. A folder that is there may hold only what an export writes: ``labels.json``,
      ``manifest.csv``, ``semantic/`` and ``instances/``. Names that start with a dot do not
      count, such as the ``.DS_Store`` that macOS leaves in a folder it has shown, and the
      export's own marker, ``.annotator-export``. The marker must name this project: two
      projects given the same ``export_dir`` would replace each other's export. (An export from
      before the markers has none, and is taken as this project's: it holds export files only.)

    It is also refused if ``export_dir`` is a file. ``create_project`` runs this check too, so
    that a mistake is caught when the project is made. Nothing is changed by the check.
    """
    export_dir = cfg.export_dir
    if export_dir.exists() and not export_dir.is_dir():
        raise ProjectError(f"export_dir is not a folder: {export_dir}")
    _check_where_it_is(cfg, export_dir)
    if export_dir.is_dir():
        _check_what_it_holds(cfg, export_dir)


def _check_where_it_is(cfg: ProjectConfig, export_dir: Path) -> None:
    """The first half of ``check_export_dir``: ``export_dir`` is away from every project's data."""
    advice = f"give the export a folder of its own, such as {cfg.dir / 'export'}"
    for what, path in (("the project folder", cfg.dir), ("the images folder", cfg.images_dir),
                       ("the boxes file", cfg.boxes_file), ("the queue file", cfg.queue_file)):
        if path is not None and path.is_relative_to(export_dir):
            raise ProjectError(f"export_dir {export_dir} would be replaced as a whole, but it is "
                               f"or holds {what} ({path}); {advice}")
    # The project's own folder is one of them even before it exists (create_project checks first).
    folders = {cfg.dir, *(folder.resolve() for folder in project_folders(cfg.dir.parent))}
    for folder in sorted(folders):
        if folder.is_relative_to(export_dir):
            raise ProjectError(f"export_dir {export_dir} would be replaced as a whole, but it is "
                               f"or holds the folder of the project {folder.name!r} ({folder}); "
                               f"{advice}")
        for kept in (STATE_FOLDER, BACKUP_FOLDER):
            if export_dir.is_relative_to(folder / kept):
                raise ProjectError(f"export_dir {export_dir} is inside the {kept} folder of the "
                                   f"project {folder.name!r}, and replacing it would delete the "
                                   f"project's {kept}; {advice}")


def _check_what_it_holds(cfg: ProjectConfig, export_dir: Path) -> None:
    """The second half of ``check_export_dir``: the existing ``export_dir`` holds an export of ours."""
    others = sorted(f"{entry.name}/" if entry.is_dir() else entry.name
                    for entry in export_dir.iterdir()
                    if not entry.name.startswith(".") and not _is_export_entry(entry))
    if others:
        raise ProjectError(
            f"export_dir {export_dir} holds what an export does not write ({', '.join(others)}), "
            f"and an export replaces the folder as a whole, which would delete it; give the export "
            f"a new or empty folder of its own, such as {cfg.dir / 'export'}")
    owner = _marked_project(export_dir)
    if owner is not None and owner != cfg.name:
        raise ProjectError(
            f"export_dir {export_dir} holds the export of the project {owner!r}, not of "
            f"{cfg.name!r}; two projects would replace each other's export there, so give each "
            f"project an export folder of its own")


def _is_export_entry(entry: Path) -> bool:
    """Whether ``entry``, at the top of a folder, is one of the things an export writes there."""
    return ((entry.name in _EXPORT_FILES and entry.is_file())
            or (entry.name in _EXPORT_FOLDERS and entry.is_dir()))


def _marked_project(export_dir: Path) -> str | None:
    """The project that the marker of an export folder names; ``None`` if it has no marker.

    A marker that is there but cannot be read, or does not name a project, is a ``ProjectError``:
    whose export the folder holds cannot be told then, and replacing it could be a mistake.
    """
    marker = export_dir / MARKER_FILE
    if not marker.exists():
        return None
    try:
        content = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):      # ValueError covers both bad JSON and bad UTF-8
        content = None
    owner = content.get("project") if isinstance(content, dict) else None
    if not isinstance(owner, str):
        raise ProjectError(f"export_dir {export_dir} has a {MARKER_FILE} that does not say which "
                           f"project the export is of; move the folder aside, or give the export "
                           f"a new or empty folder of its own")
    return owner


def _swap_in(new: Path, target: Path) -> None:
    """Put the finished folder ``new`` where ``target`` is, and delete the old ``target``.

    The old folder is renamed aside, the new one is renamed to ``target``, and the old one is
    deleted. If a rename fails the old folder is put back, and the error is raised. These are
    separate steps and not one atomic operation (see "Replacing the previous export" at the top
    of this module). The deletion at the end cannot fail the export, which is complete by then:
    a leftover ``.old-`` folder is harmless, and can be deleted by hand.
    """
    aside = None
    try:
        if target.exists():
            aside = target.with_name(f".{target.name}.old-{uuid.uuid4().hex[:8]}")
            os.rename(target, aside)
        os.rename(new, target)
    except BaseException:
        if aside is not None and not target.exists():
            os.rename(aside, target)
        raise
    if aside is not None:
        shutil.rmtree(aside, ignore_errors=True)

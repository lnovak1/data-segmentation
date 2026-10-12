"""Images: which images a project has, in what order to work on them, and how they are shown.

A project's images are plain files in its ``images_dir``. This module does three jobs with them.

**1. Registering the files.** ``sync_images`` gives every image file a row in the ``images``
table (see ``annotator.db``). The row's key, ``image_id``, is the file name without its
extension: ``000001.png`` is the image ``000001``. That id is what the rest of the program
uses: the database, the web addresses and the exports all say ``000001``, never the file. Two
files that would get the same id (``a.png`` and ``a.jpg``) are refused. The file name is kept
in the row (``file_name``), and a function that needs the file looks it up there, so an id that
arrives from the outside is only ever a key in the table, and never part of a path.

**2. The work queue.** Each row also says where the image stands in the queue. ``queue_group``
and ``queue_rank`` are worked out by ``sync_images`` from the project's queue file (for
CariesXrays, ``splits.json``) and its ``queue_order``, for the new images and again, at every
call, for the registered ones, so that the queue follows the file if it is regenerated; see
``sync_images`` for the rules. ``queue`` then lists what is left to do. How far an image has
got is its ``status``::

    todo         nobody has opened it yet
    in_progress  opened, work under way                      ``opened_at``: the first time only
    skipped      put aside; it comes back after the others   ``skipped_at``: every time
    done         the expert confirmed the whole image        ``done_at``: every time

``image_status`` reads it, ``set_status`` changes it and stamps the time shown on the right,
and ``add_active_seconds`` adds up the time the expert really spent on the image.

**3. Display images.** The iPad draws on a canvas, and a canvas has a size limit (the project
keeps the picture to 4096 pixels on the long side and 16 million pixels in all). The CariesXrays
images are well inside it and are shown as they are, but a project can have larger ones, such as
the 5472 x 3648 pictures of a 20-megapixel camera. So the iPad is not sent the original:
``display_image`` makes one PNG per image, within the limit, keeps it in ``state/cache/display/``
and says by what factor it was shrunk (``display_scale``, 1 when nothing had to be done);
``display_size`` is the size in pixels that the picture has. Masks are drawn on the display image
and are stored at the size of the original, so that factor is how one is turned into the other.
Only 8-bit pictures are supported, which is what CariesXrays has (8-bit grey PNG).

**Unknown ids.** Whatever function is given an ``image_id`` that is not in the table raises
``UnknownImageError``. That includes the file name of a real image (``img_a.png``) and an id
that looks like a path (``../x``): only registered ids are accepted.

**Transactions.** The functions that write run inside ``annotator.db.write_transaction``, the
same helper that ``annotator.labels`` uses: they take the database's write lock first and commit
their change before they return, or change nothing if they raise. The one exception is a caller
that has a transaction of its own open: the function then takes part in it, and the caller
commits. The functions that take a ``cfg`` instead of a ``conn`` (``image_size``,
``display_image``) open a connection of their own for the lookup and close it again.
"""

import json
import math
import os
import sqlite3
import uuid
from collections.abc import Collection
from contextlib import closing
from pathlib import Path

from PIL import Image, ImageChops

from annotator.db import open_db, utc_now, write_transaction
from annotator.project import ProjectConfig, ProjectError

# The files of the image folder that count as images. The extension is compared in lower case,
# so ``SCAN.JPG`` counts too.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

# The values of ``images.status`` (the database refuses any other).
STATUSES = ("todo", "in_progress", "done", "skipped")

# The ``queue_group`` of an image that none of the lists of the queue file contains.
UNQUEUED = "unqueued"

# The limits of the display image, which come from the size limit of a canvas on the iPad: the
# long side is at most 4096 pixels and the whole picture at most 16 million pixels.
MAX_DISPLAY_SIDE = 4096
MAX_DISPLAY_PIXELS = 16_000_000

# While an image is open the iPad reports the time spent on it every 30 seconds (and the client
# itself never reports more than 60). This is the most that one report counts for here, a second
# safety net, so that a tablet left on the table or a report gone wrong cannot add hours.
MAX_SECONDS_PER_CALL = 120

# A bit of slack for ``display_size`` (see there). It is far larger than the rounding error of
# floating point numbers and far smaller than anything that matters in a picture.
_TOLERANCE = 1e-6


class UnknownImageError(KeyError):
    """The project has no registered image with the id that was given.

    It is a ``KeyError``: the id is a key that the images table does not have. ``image_id`` is
    the id that was given. Running ``sync_images`` registers the files that are in the folder.
    ``str()`` of this error is the plain message, where a bare ``KeyError`` would show it in quotes.
    """

    def __init__(self, image_id: str):
        super().__init__(f"there is no image with the id {image_id!r} in the project")
        self.image_id = image_id

    def __str__(self) -> str:
        return self.args[0]


# --------------------------------------------------------------------------- registering


def sync_images(conn: sqlite3.Connection, cfg: ProjectConfig) -> int:
    """Register the new image files, bring the queue up to date, and return how many are new.

    A row is made for each new file whose extension is in ``IMAGE_EXTENSIONS`` (any case).
    Hidden files, which start with a dot, are skipped: macOS leaves a ``._name.png`` next to
    ``name.png`` on some disks, and that is not a picture. Folders inside the image folder are
    not searched. The id of an image is the file name without its extension; two files that would
    get the same id raise ``ProjectError``, and then nothing at all is changed.

    ``queue_group`` is the first group of ``cfg.queue_order`` whose list in the queue file
    contains the id, and ``"unqueued"`` if there is none (always, when the project has no queue
    file). ``queue_rank`` is the image's position in the order that results from joining the lists
    of the groups, in the order of ``queue_order``, and dropping every id that appeared before.
    The images that are in no list come after that, sorted by id (as text, so ``img_10`` comes
    before ``img_2``). An id that is in the queue file and has no file still takes its position,
    so the ranks can have gaps; the rank of a queued image then depends on the queue file alone,
    not on which files are in the folder. A group named in ``queue_order`` that is not in the
    file simply has no images, and a group of the file that is not in ``queue_order`` is
    ignored. ``ProjectError`` is raised if the queue file cannot be read or is not shaped like
    ``{"group": ["id", ...]}``.

    These two columns are worked out again at every call, for **all** the registered images and
    not only for the new ones, from the queue file and ``queue_order`` as they are now. So the
    queue follows them: regenerate ``splits.json``, or change ``queue_order``, and the next call
    (the server makes one when it starts) puts the images in the new order. The order is worked
    out over the registered images together with the files of the folder, so that no two images
    share a rank. Nothing else of a registered image is touched: not its ``file_name``, nor its
    ``status``, ``annotator``, ``opened_at``, ``done_at``, ``skipped_at`` or ``active_seconds``,
    so the work done is safe. A row is never deleted: an image whose file has gone stays
    registered, in its place in the order.
    """
    files = _image_files(cfg)
    # The queue file is read and checked before the lock is taken: a bad file fails at once, and
    # the lock is held for the work on the database only.
    groups = _queue_groups(cfg)
    with write_transaction(conn):
        registered = {row["image_id"] for row in conn.execute("SELECT image_id FROM images")}
        plan = _queue_plan(cfg.queue_order, groups, registered | set(files))
        # "ON CONFLICT DO NOTHING" leaves a registered image alone, so the number of rows this
        # writes is the number of new images.
        cursor = conn.executemany(
            "INSERT INTO images(image_id, file_name, queue_group, queue_rank) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(image_id) DO NOTHING",
            [(image_id, file_name, *plan[image_id]) for image_id, file_name in files.items()])
        added = cursor.rowcount
        # The images registered before follow the queue file as it is now. These two columns
        # are all that is written: the work done on an image is not touched.
        conn.executemany(
            "UPDATE images SET queue_group = ?, queue_rank = ? WHERE image_id = ?",
            [(*plan[image_id], image_id) for image_id in registered])
    return added


def _image_files(cfg: ProjectConfig) -> dict[str, str]:
    """The image files of the project's folder, as ``{image_id: file name}``.

    Raises ``ProjectError`` if two files would have the same id.
    """
    names_by_id: dict[str, list[str]] = {}
    for path in cfg.images_dir.iterdir():
        if (path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.startswith(".")
                and path.is_file()):
            names_by_id.setdefault(path.stem, []).append(path.name)

    clashes = [" and ".join(sorted(names)) for names in names_by_id.values() if len(names) > 1]
    if clashes:
        raise ProjectError(
            f"{cfg.images_dir}: an image's id is its file name without the extension, so these "
            f"files would be the same image: {'; '.join(sorted(clashes))}")
    return {image_id: names[0] for image_id, names in names_by_id.items()}


def _queue_groups(cfg: ProjectConfig) -> dict[str, list[str]]:
    """The queue file as ``{group: [image ids]}``; empty if the project has no queue file.

    Only the groups named in ``cfg.queue_order`` are checked (the others are never used).
    """
    if cfg.queue_file is None:
        return {}
    try:
        groups = json.loads(cfg.queue_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:  # ValueError covers both bad JSON and bad UTF-8
        raise ProjectError(f"{cfg.queue_file} cannot be read: {error}") from error
    if not isinstance(groups, dict):
        raise ProjectError(f'{cfg.queue_file} must be a JSON object like {{"test": ["id", ...]}}')
    for group in cfg.queue_order:
        ids = groups.get(group, [])
        if not isinstance(ids, list) or not all(isinstance(image_id, str) for image_id in ids):
            raise ProjectError(f"{cfg.queue_file}: the group {group!r} must be a list of image ids")
    return groups


def _queue_plan(queue_order: list[str], groups: dict[str, list[str]],
                image_ids: Collection[str]) -> dict[str, tuple[str, int]]:
    """Where each of the ``image_ids`` goes in the queue, as ``{image_id: (group, rank)}``.

    ``groups`` is the queue file as ``_queue_groups`` returns it, and ``queue_order`` says which
    of its groups count, first to be worked on first. The ids may come in any order. The ones
    that are in no group come last, sorted by id.
    """
    # Every id of the queue file, with the group that claims it first and its position in the
    # joined list. setdefault keeps the first claim; len(placed) is the number of ids placed
    # so far, which is the position of the next one.
    placed: dict[str, tuple[str, int]] = {}
    for group in queue_order:
        for image_id in groups.get(group, []):
            placed.setdefault(image_id, (group, len(placed)))

    plan = {image_id: placed[image_id] for image_id in image_ids if image_id in placed}
    unqueued = sorted(image_id for image_id in image_ids if image_id not in placed)
    for position, image_id in enumerate(unqueued, start=len(placed)):
        plan[image_id] = (UNQUEUED, position)
    return plan


# --------------------------------------------------------------------------- the queue


def queue(conn: sqlite3.Connection) -> list[str]:
    """The ids of the images still to be worked on, in the order to work on them.

    First the ``todo`` and ``in_progress`` images by ``queue_rank``, then the ``skipped`` ones,
    the one skipped longest ago first, so that skipping an image sends it behind everything else,
    skipped images included. ``done`` images are not in the queue (``review_list`` has them).
    An image that was skipped and is then opened again is ``in_progress`` and is back in its
    place by rank.
    """
    rows = conn.execute("""
        SELECT image_id FROM images
        WHERE status != 'done'
        ORDER BY status = 'skipped',                                -- 0 for todo, in_progress
                 CASE WHEN status = 'skipped' THEN skipped_at END,  -- skipped: oldest skip first
                 queue_rank, image_id                               -- the rest, and any ties
        """).fetchall()
    return [row["image_id"] for row in rows]


def review_list(conn: sqlite3.Connection) -> list[dict]:
    """The finished images as ``{image_id, done_at}``, the one finished last first."""
    rows = conn.execute("SELECT image_id, done_at FROM images WHERE status = 'done' "
                        "ORDER BY done_at DESC, image_id").fetchall()
    return [{"image_id": row["image_id"], "done_at": row["done_at"]} for row in rows]


# --------------------------------------------------------------------------- status and time


def image_status(conn: sqlite3.Connection, image_id: str) -> str:
    """Where the image stands: one of ``STATUSES``.

    Raises ``UnknownImageError`` for an id that is not registered. It only reads, so it takes no
    lock. A caller that looks at the status and then changes it, to decide *whether* to change
    it, should do both inside ``write_transaction`` so that nobody changes it in between.
    """
    row = conn.execute("SELECT status FROM images WHERE image_id = ?", (image_id,)).fetchone()
    if row is None:
        raise UnknownImageError(image_id)
    return row["status"]


def set_status(conn: sqlite3.Connection, image_id: str, status: str, annotator: str) -> None:
    """Move an image to ``status`` (one of ``STATUSES``), made by ``annotator``.

    ``annotator`` is stored on the image, replacing whoever was there. The time (``utc_now``)
    is stored as ``opened_at`` the first time the image becomes ``in_progress``, as ``done_at``
    each time it becomes ``done`` and as ``skipped_at`` each time it becomes ``skipped``. A time
    is only ever stamped, never cleared: an image that is opened again keeps its ``opened_at``,
    one that is done after having been skipped keeps its ``skipped_at``, and one that is opened
    again for review keeps its ``done_at``. So ``done_at`` and ``skipped_at`` say when the image
    last became ``done`` or ``skipped``, and only mean something while ``status`` is that. Any
    status can follow any other; it is for the caller to decide which moves make sense.

    Raises ``ValueError`` for a status that is not in ``STATUSES`` and ``UnknownImageError``
    for an id that is not registered. Nothing is changed in either case.
    """
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}; the statuses are {', '.join(STATUSES)}")
    with write_transaction(conn):
        # One statement does it all, so there is no gap between looking at opened_at and
        # writing it: COALESCE keeps the time that is there and uses the new one only if none is.
        cursor = conn.execute(
            "UPDATE images SET status = :status, annotator = :annotator, "
            "  opened_at = CASE WHEN :status = 'in_progress' "
            "                   THEN COALESCE(opened_at, :now) ELSE opened_at END, "
            "  done_at = CASE WHEN :status = 'done' THEN :now ELSE done_at END, "
            "  skipped_at = CASE WHEN :status = 'skipped' THEN :now ELSE skipped_at END "
            "WHERE image_id = :image_id",
            {"status": status, "annotator": annotator, "now": utc_now(), "image_id": image_id})
        if cursor.rowcount == 0:
            raise UnknownImageError(image_id)


def add_active_seconds(conn: sqlite3.Connection, image_id: str, seconds: float) -> None:
    """Add ``seconds`` to the time the expert has spent on the image.

    The iPad calls this every 30 seconds or so while the image is open and in use. Each call
    counts for between 0 and ``MAX_SECONDS_PER_CALL`` (120) seconds: a longer time is cut to
    120, and a negative one, or one that is not a number, counts for 0. The limit is on each
    call, not on the total. Raises ``UnknownImageError`` for an id that is not registered.
    """
    # "seconds > 0" is false for NaN, as every comparison with NaN is, so NaN counts for 0 too.
    counted = min(seconds, MAX_SECONDS_PER_CALL) if seconds > 0 else 0.0
    with write_transaction(conn):
        cursor = conn.execute(
            "UPDATE images SET active_seconds = active_seconds + ? WHERE image_id = ?",
            (counted, image_id))
        if cursor.rowcount == 0:
            raise UnknownImageError(image_id)


# --------------------------------------------------------------------------- display images


def image_size(cfg: ProjectConfig, image_id: str) -> tuple[int, int]:
    """The width and height in pixels of the original image file.

    The size is what is stored in the file. A JPEG's EXIF orientation tag (it can say "show me
    turned by 90 degrees") is deliberately not applied: masks are stored on the pixels as they
    are in the file. Only the file's header is read, so this is fast even for a large image.
    Raises ``UnknownImageError`` for an id that is not registered (and ``FileNotFoundError``
    if the file of a registered image has been removed since).
    """
    return _size_of(_source_path(cfg, image_id))


def display_scale(width: int, height: int) -> float:
    """By what factor an image of this size is shrunk to be shown, at most 1.

    The factor makes the longest side fit in 4096 pixels and the whole picture in 16 million
    pixels, and is 1 for an image that already does. A position in the display image, times
    ``1 / display_scale``, is the position in the original. The sizes must be positive.
    """
    return min(1.0,
               MAX_DISPLAY_SIDE / max(width, height),
               math.sqrt(MAX_DISPLAY_PIXELS / (width * height)))


def display_image(cfg: ProjectConfig, image_id: str) -> tuple[Path, float]:
    """The picture the iPad shows for an image, and the factor by which it was shrunk.

    Returns ``(path, scale)``. ``path`` is ``<project>/state/cache/display/<id>.png``, made the
    first time it is asked for and kept: decoding and shrinking a 20-megapixel picture takes
    about half a second. It is made again if the file is missing, so deleting it, or the whole
    ``cache/`` folder, is a safe way to start over. ``scale`` is ``display_scale`` of the
    original's size.

    The picture is a PNG, which loses nothing (a JPEG would add blocks to a thin lesion). It is
    mode ``L`` (one grey channel) when the source is ``L``, or ``RGB`` with the three channels
    exactly equal everywhere, and RGB otherwise (a transparency channel, if any, is dropped).
    An image that is within the limits keeps its size and its pixels; a larger one is shrunk
    with a high-quality filter (Lanczos) to ``display_size``. The file is written by
    ``save_png_atomic`` (under a temporary name, then renamed), so a request that comes in
    meanwhile never gets a half-written picture.

    Raises ``UnknownImageError`` for an id that is not registered, and ``ProjectError`` if the
    picture has more than 8 bits per pixel, since turning it into 8 bits needs a decision (which
    range of values to keep) that nobody has made, and a wrong guess would show an almost
    white picture and say nothing. ``FileNotFoundError`` is raised if the file of a registered
    image has been removed since.
    """
    source = _source_path(cfg, image_id)
    width, height = _size_of(source)
    cached = cfg.state_dir / "cache" / "display" / f"{image_id}.png"
    if not cached.is_file():
        _make_display_image(source, display_size(width, height), cached)
    return cached, display_scale(width, height)


def display_size(width: int, height: int) -> tuple[int, int]:
    """The size in pixels of the display image of a ``width`` x ``height`` picture.

    This is the one place where that size is worked out: ``display_image`` makes the picture this
    size, and the API refuses a drawing larger than it (``annotator.server``).

    Each side is the original side times ``display_scale``, **rounded down**, and at least 1.
    Rounding to the nearest pixel is the usual choice, but it can give 16,003,072 pixels for a
    3910 x 4099 picture, over the limit of 16 million; a side that is rounded down cannot go
    over a limit that the exact size respects. The ``_TOLERANCE`` keeps the rounding down from
    being too eager: in floating point ``4237 * (4096 / 4237)`` is 4095.9999999999995, not 4096,
    and the long side would lose a pixel for no reason. The tolerance cannot push a picture
    over a limit either, because the sides are whole numbers and 16 million is one.
    """
    scale = display_scale(width, height)
    return (max(1, int(width * scale + _TOLERANCE)),
            max(1, int(height * scale + _TOLERANCE)))


def _source_path(cfg: ProjectConfig, image_id: str) -> Path:
    """The file of a registered image, found through the ``file_name`` in the images table.

    Raises ``UnknownImageError`` if the id is not in the table.
    """
    with closing(open_db(cfg)) as conn:
        row = conn.execute("SELECT file_name FROM images WHERE image_id = ?",
                           (image_id,)).fetchone()
    if row is None:
        raise UnknownImageError(image_id)
    return cfg.images_dir / row["file_name"]


def _size_of(path: Path) -> tuple[int, int]:
    """The width and height stored in an image file (only the header is read)."""
    with Image.open(path) as picture:
        return picture.size


def _make_display_image(source: Path, size: tuple[int, int], target: Path) -> None:
    """Write the display image of the file ``source``, shrunk to ``size``, to ``target``."""
    with Image.open(source) as original:
        picture = _as_grey_or_rgb(original, source)
        if picture.size != size:
            picture = picture.resize(size, Image.Resampling.LANCZOS)
        save_png_atomic(target, picture)


def _as_grey_or_rgb(picture: Image.Image, path: Path) -> Image.Image:
    """The picture in mode ``L`` if it is grey, else in mode ``RGB`` (see ``display_image``)."""
    # 16-bit grey is the one picture that Pillow does not bring down to 8 bits by itself (16-bit
    # colour and grey-with-transparency pictures come in as 8-bit RGB and RGBA).
    if picture.mode.startswith("I;16"):
        raise ProjectError(f"{path} is a {picture.mode} picture, with 16 bits per pixel; "
                           f"only 8-bit images are supported")
    if picture.mode == "L":
        return picture
    rgb = picture.convert("RGB")
    if picture.mode == "RGB" and _channels_equal(rgb):
        return rgb.getchannel("R")
    return rgb


def _channels_equal(rgb: Image.Image) -> bool:
    """True if red, green and blue are equal at every pixel: a grey picture stored as RGB."""
    red, green, blue = rgb.split()
    # The difference of two equal channels is 0 everywhere, and then it has no bounding box.
    return (ImageChops.difference(red, green).getbbox() is None
            and ImageChops.difference(red, blue).getbbox() is None)


def save_png_atomic(path: Path, image: Image.Image, *, durable: bool = False) -> None:
    """Write ``image`` to ``path`` as a PNG, so that nobody ever reads a half-written file.

    The folders above ``path`` are made if they are missing. The picture is written to a file
    with a name of its own and then renamed, which the operating system does in one step: a file
    that is at ``path`` is the whole picture, and one that was there before is replaced in the
    same step. If anything goes wrong the temporary file is removed again. The name has a random
    part, so two requests that write the same file at the same moment do not write to the same
    temporary file.

    **``durable``** is for a file that is the only copy of something, such as the mask of an
    annotation. Without it the operating system may keep what was written in memory for a while
    and put it on the disk later: after a power cut the file could be empty, or missing, while the
    database row that points to it was already committed (SQLite forces its own writes onto the
    disk). With it, the file is forced onto the disk (``os.fsync``) before it is renamed into
    place, and then the folder, which holds the new name, is too. A file that can be made again,
    such as a display image, does without: forcing costs time and protects nothing that is lost.

    This is the one place that does this. The display images (``display_image``) use it, and so
    does ``annotator.masks.save_mask`` for the mask of an annotation, ``durable``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            image.save(stream, format="PNG")  # the name does not say PNG, so say it here
            if durable:
                stream.flush()                # from Python's buffer to the operating system...
                os.fsync(stream.fileno())     # ...and from there to the disk
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    if durable:
        _fsync_folder(path.parent)


def _fsync_folder(folder: Path) -> None:
    """Force the list of names of ``folder`` onto the disk, so that a new name in it stays there.

    A rename changes the folder, not the file, so the folder is what has to be forced after it.
    Some systems cannot open a folder for this (Windows: its file system journals a rename by
    itself) or will not force one (some network disks). There this step is skipped instead of
    failing the save: the file's content is on the disk already, and the rename is as safe as
    that system makes it.
    """
    try:
        descriptor = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)

"""Display images: the pictures the iPad draws on, made from the X-rays and kept in a cache.

The iPad draws on a canvas, and a canvas has a size limit: the picture is kept to 4096 pixels on the long side
and 16 million pixels in all (``domain.geometry.display_size`` works out what a picture's size must be). The
CariesXrays images are well inside it and are shown as they are, but a project can have larger ones, such as the
5472 x 3648 pictures of a 20-megapixel camera. So the iPad is not sent the original. It is sent the *display
image*: the original as a PNG, shrunk if it has to be. ``CachedDisplayImages`` is the adapter of the
``DisplayImages`` port (``application/ports.py``) that makes it::

    shown = CachedDisplayImages(Path("/app/data"), Path("/app/cache"))
    shown.display_png(project, task)        # Path("/app/cache/3/412-5d41402abc4b2a76.png")

**Where it is kept.** The first request for an image makes its display image, which takes about half a second for
a 20-megapixel picture, and keeps it in ``<cache>/<project_id>/<image_id>-<fingerprint>.png``. The two numbers are
the database's. The *fingerprint* names the original file the picture was made from: 16 hexadecimal digits of the
SHA-256 of the file's path in the data folder (after links are followed), its size in bytes and its modification time
in nanoseconds (``_fingerprint``). The cache is only a copy: deleting a file, or the whole folder, is a safe way to
start over.

**Why the numbers are not enough.** The database numbers projects and images with sequences, and a sequence never
gives a number twice *while the database lives*. A restore puts the database back as it was when the backup was made,
the sequences with it, so every number given after the backup is given again; and the cache is a volume of its own
(``cache`` in ``compose.yaml``), which a restore does not touch. Keyed by the numbers alone, an image registered after
a restore could find the picture of one registered before it: another X-ray, perhaps of another patient, on which the
expert would draw, and the masks would be stored and exported against the wrong image without a word. (A ``pgdata``
volume deleted by hand does the same.) With the fingerprint in the name, numbers that now point at another file ask
for another name, and the picture is made from the right file. The fingerprint is a hash, so the name holds no path of
this computer, and it is made from the path *relative to the data folder*, so the same folder elsewhere gives the
same names.

**When it is made again.** When there is no file with its name: the first time, after the cache was emptied, and
whenever the original is not the same file any more. Another path, another size or another modification time is
another fingerprint: an X-ray replaced by a newer file, and also by an older one, which a copy that keeps the times
(``cp -p``, ``rsync -a``) can put in place. The modification time of the display image itself does not matter. The
picture made from the file that was there before is **left** in the cache: it is only a cache, an original is rarely
replaced, and deleting it could take a file away from a request that is sending it. Emptying the cache clears such
leftovers.

**What the picture is.** A PNG, which loses nothing (a JPEG would add blocks to a thin lesion). Its size is
``display_size`` of the size *stored in the database* for the image, not the size the file has now: the masks are
placed with the scale that follows the stored size, so the picture the expert draws on must have the size that
follows it too. It is mode ``L`` (one grey channel) when the original is ``L``, or is ``RGB`` with the three
channels exactly equal everywhere (a grey picture stored as colour). Any other picture is ``RGB`` (a transparency
channel, if there is one, is dropped). A picture within the limits keeps its pixels; a larger one is shrunk with a
high-quality filter (Lanczos). A JPEG's EXIF orientation tag ("show me turned by 90 degrees") is deliberately
**not** applied: masks are stored on the pixels as they are in the file.

**What cannot be shown.** A picture with more than 8 bits per pixel is refused (``UnsupportedImage``). Bringing
it down to 8 bits needs a decision (which range of values to keep) that nobody has made, and a wrong guess would
show an almost white picture without a word. A file that has gone, a link that leads out of the data folder and a
path that cannot be followed (a link that loops, a NUL character in the name) are ``ImageFileMissing``: there is no
file to show. A file that is not a picture, is cut short, is too large to open safely (Pillow's decompression-bomb
guard), or that the system will not read, is ``UnreadableImage``. Failing to *write* the picture (a full disk) is
not the picture's fault, and the ``OSError`` is not changed.

**One fence, one set of words.** The scan of a folder (``data_folder.py``) looks at the same pictures when a
project is made, and the two must agree, so this module does not keep its own copy of anything they share. The
fence that keeps a path inside the data root is the data folder's (``resolve_inside``); the 8-bit rule and its
sentence are its ``more_than_8_bits``, and what is said of a picture that cannot be opened is its
``picture_problem``. So the sentence the admin read when the folder was scanned is the one the expert is given when
the picture is asked for. Every message names the file as the data folder knows it (``tiny/images/img_a.png``) and
never a path of this computer: they are fixed sentences, or the system's own reason without the path (``why``).

**Written atomically.** Two requests can ask for the same picture at the same moment, and the iPad must never be
sent half a file. The PNG is written under a name of its own in the same folder and then renamed into place
(``os.replace``), which the operating system does in one step; if anything goes wrong the temporary file is
removed. A file that is at the final name is therefore always whole, and when two requests race, the second
rename simply replaces the first picture with an identical one.
"""

import hashlib
import os
import uuid
from pathlib import Path

from PIL import Image, ImageChops

from annotator.application.errors import ImageFileMissing, UnreadableImage, UnsupportedImage
from annotator.domain.errors import InvalidPath
from annotator.domain.geometry import display_size
from annotator.domain.images import ImageTask
from annotator.domain.projects import Project, check_data_path
from annotator.infrastructure.data_folder import (
    PICTURE_ERRORS,
    more_than_8_bits,
    picture_problem,
    resolve_inside,
    why,
)

# How many hexadecimal digits of the SHA-256 go into a name. 16 digits are 64 bits: two different originals of one
# image get the same fingerprint with a chance of one in about 18 billion billion, and the name stays short.
FINGERPRINT_DIGITS = 16


class CachedDisplayImages:
    """The display images of the projects, made from the data folder and kept in a cache folder.

    ``data_root`` is the folder the datasets live in (read only), and ``cache_dir`` the folder the display
    pictures are written to. See the module docstring.
    """

    def __init__(self, data_root: Path, cache_dir: Path):
        # Resolved once, so that every original is compared with the real place of the root (on macOS, /var is a link).
        self._data_root = Path(data_root).resolve()
        self._cache_dir = Path(cache_dir)

    def display_png(self, project: Project, task: ImageTask) -> Path:
        """The file of the image's display PNG, made if there is none yet for the original file as it is now.

        The name says which file the picture was made from (``<image_id>-<fingerprint>.png``), so a file that has the
        name is the right picture, and one that has not is made. Raises ``ImageFileMissing``, ``UnreadableImage`` and
        ``UnsupportedImage`` (see the module docstring).
        """
        shown = f"{project.images_dir}/{task.file_name}"
        original = self._original(project, task, shown)
        name = f"{task.image_id}-{self._fingerprint(original, shown)}.png"
        cached = self._cache_dir / str(project.project_id) / name
        if not cached.is_file():
            picture = _display_picture(original, shown, display_size(task.width, task.height))
            _save_atomically(picture, cached)
        return cached

    def _original(self, project: Project, task: ImageTask, shown: str) -> Path:
        """The real place of the original's file, which must be a file inside the data folder.

        The folder and the file name come from the database, and a name is only ever looked up. But a link in
        the folder could lead anywhere, so the path goes through the data folder's fence, ``resolve_inside``:
        it is followed on the disk and must end inside the root, exactly as the scan of a folder insists. There
        is no file to show, and the answer is ``ImageFileMissing``, when the file is not there, when the path
        leads outside the root, and when it cannot be followed (a link that loops, a NUL character in the name).
        If the system will not even say whether the file is there (a name that is too long, a folder it will not
        let be searched) it is ``UnreadableImage``, with the system's own reason.
        """
        try:
            folder = check_data_path(project.images_dir)
            original = resolve_inside(self._data_root, f"{folder}/{task.file_name}", shown=shown)
            is_file = original.is_file()
        except InvalidPath as error:
            raise ImageFileMissing(shown) from error
        except OSError as error:
            raise UnreadableImage(f"{shown}: cannot be read ({why(error)})") from error
        if not is_file:
            raise ImageFileMissing(shown)
        return original

    def _fingerprint(self, original: Path, shown: str) -> str:
        """The fingerprint of the original's file as it is now: 16 hexadecimal digits (see the module docstring).

        ``original`` is the real place that ``_original`` found inside the data folder, so a link is fingerprinted as
        the file it leads to. What is hashed is the file's path relative to the data folder (written with ``/``), its
        size in bytes and its modification time in nanoseconds, as ``os.stat`` gives them: a file that differs in any
        of the three gets another fingerprint, and nothing of where the data folder is on this computer goes in. The
        size and the time are digits and come last, so no two different files give the same text to hash. A file that
        has gone in the last instant is ``ImageFileMissing``, and one the system says nothing about is
        ``UnreadableImage``, with the system's own reason, as in ``_original``.
        """
        try:
            found = original.stat()
        except FileNotFoundError as error:
            raise ImageFileMissing(shown) from error
        except OSError as error:
            raise UnreadableImage(f"{shown}: cannot be read ({why(error)})") from error
        relative = os.fsencode(original.relative_to(self._data_root).as_posix())   # any name the system allows
        identity = relative + f"|{found.st_size}|{found.st_mtime_ns}".encode("ascii")
        return hashlib.sha256(identity).hexdigest()[:FINGERPRINT_DIGITS]


def _display_picture(original: Path, shown: str, size: tuple[int, int]) -> Image.Image:
    """The display picture in memory: the original in mode L or RGB, shrunk to ``size`` if it is not that size.

    The pixels are decoded here, so that a file that is cut short fails here and not when the picture is
    saved. What Pillow raises is turned into the application's errors; ``shown`` is the file's name in them.
    """
    try:
        with Image.open(original) as opened:
            too_deep = more_than_8_bits(opened.mode, shown)
            if too_deep is not None:
                raise UnsupportedImage(too_deep)
            opened.load()
            picture = _as_grey_or_rgb(opened)
    except (FileNotFoundError, NotADirectoryError) as error:        # kinds of OSError: they come first
        raise ImageFileMissing(shown) from error
    except PICTURE_ERRORS as error:
        raise UnreadableImage(picture_problem(error, shown)) from error
    if picture.size != size:
        picture = picture.resize(size, Image.Resampling.LANCZOS)
    return picture


def _as_grey_or_rgb(picture: Image.Image) -> Image.Image:
    """A new picture in mode ``L`` if the original is grey, else in mode ``RGB`` (see the module docstring).

    The result does not depend on the file: the opened picture is closed when the caller is done with it, and a
    closed picture cannot be used.
    """
    if picture.mode == "L":
        return picture.copy()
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


def _save_atomically(picture: Image.Image, path: Path) -> None:
    """Write ``picture`` to ``path`` as a PNG, so that nobody ever reads a half-written file.

    The folders above ``path`` are made if they are missing. The picture is written to a file with a name of its
    own and then renamed, which the operating system does in one step: a file that is at ``path`` is the whole
    picture, and one that was there before is replaced in the same step. If anything goes wrong the temporary
    file is removed again. The name has a random part, so two requests that write the same file at the same
    moment do not write to the same temporary file. The write is not forced onto the disk (``fsync``): a display
    image can be made again, so forcing would cost time and protect nothing that is lost.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            picture.save(stream, format="PNG")        # the name does not say PNG, so say it here
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

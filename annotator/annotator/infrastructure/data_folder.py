"""The data folder: the datasets on the disk, read through a fence.

The datasets (the X-ray images, ``boxes.json``, ``splits.json``) live in one folder, the *data root*:
``./data`` on the host, ``/app/data`` inside the container, where it is mounted read-only. The program
reads from there and never writes. ``LocalDataFolder`` is the adapter of the ``DataFolder`` port
(``application/ports.py``) and answers four questions, always about paths relative to the root
(``tiny/images``, ``tiny/boxes.json``)::

    listing()               what the admin can pick from: the folders that hold pictures, and the JSON files
    scan_images(folder)     the pictures of a folder: key, file name and size of each, and what is wrong
    read_json(path)         the content of a JSON file
    folder_problem(folder)  why a folder cannot be used, or None

**Every path is resolved, and kept inside the root.** The paths come from outside: the admin picks them
in a form, and a project stores them. The domain's ``check_data_path`` is the first fence, and it looks
at the *text*: it refuses ``../secrets``, ``/etc`` and ``.hidden``. But text is not where a path goes. If
``data/shortcut`` is a link to ``/Users/someone/Documents``, then ``shortcut/notes`` is a perfectly
plain relative path, and it leads out of the data root. Only the disk knows. So this adapter is the
second fence: it takes the path, has the operating system follow every ``..`` and every link
(``Path.resolve()``), and refuses the result unless it lies inside the root, which is resolved too (the
root may itself be reached through a link: on macOS ``/var`` is one). It does not trust its caller to
have called ``check_data_path``; it calls it again, because a fence that depends on somebody else
remembering is not a fence. A path that fails is an ``InvalidPath``, the same error the domain raises
for a path it dislikes. The same care goes for what is *found* in a folder: a picture that is a link
to a file outside the root is a problem of the scan, and a link out of the root is never followed by
the listing.

**What the scan reads** is v1's rules for an image folder, unchanged:

* a file is a picture if its extension is ``.png``, ``.jpg`` or ``.jpeg`` in any case; hidden files (macOS
  leaves a ``._name.png`` beside ``name.png`` on some disks), folders and subfolders do not count, and
  subfolders are not searched;
* the picture's *key* is its file name without the extension: ``000001`` for ``000001.png``. It is the
  image's id everywhere, so two files that would have the same key (``a.png`` and ``a.jpg``) are a
  problem, and neither is offered;
* the size comes from the file's header (``Image.open(...).size`` reads no pixels), as stored: a JPEG's
  EXIF orientation is not applied, because masks are stored on the pixels as they are in the file;
* a picture with more than 8 bits per pixel is a problem: turning it into 8 bits needs a decision
  (which range of values to keep) that nobody has made, and a wrong guess would show an almost white
  picture without a word. Pillow brings 16-bit colour pictures down to 8 bits by itself, so the one
  that has to be looked for is 16-bit grey (mode ``I;16``);
* a file that is not a picture at all is a problem too. A picture that was cut short *after* its header
  passes the scan, since the pixels are never read, and fails later, when it is shown.

Problems are lines for a person, each beginning with the file it is about (``tiny/images/x.png: ...``) and
never with an absolute path of this computer.
"""

import json
import os
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from annotator.application.ports import FolderScan, ImageFile
from annotator.domain.errors import InvalidPath
from annotator.domain.projects import check_data_path

# The files of an image folder that count as pictures; the extension is compared in lower case.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

# The listing looks this many levels below the root: ``tiny`` is level 1, ``tiny/images`` level 2.
LISTING_DEPTH = 3

# What may go wrong when the system is asked to follow a path: a link that loops (RuntimeError, for
# Path.resolve), a name with a NUL character in it (ValueError), a name too long, a folder in the way
# that cannot be searched (OSError).
_UNFOLLOWABLE = (OSError, ValueError, RuntimeError)


def _why(error: Exception) -> str:
    """What went wrong, in the operating system's words, without the absolute path it repeats."""
    return error.strerror if isinstance(error, OSError) and error.strerror else str(error)


class LocalDataFolder:
    """The data root on this computer's disk (port: ``DataFolder``). It only reads."""

    def __init__(self, root: Path):
        # Resolved once, so that every path is compared with the real place of the root.
        self._root = Path(root).resolve()

    # ----------------------------------------------------------------------- the fence

    def _resolve(self, path: str) -> Path:
        """The real place of ``path``, which must be inside the root; ``InvalidPath`` if it is not.

        ``path`` is a path relative to the root, checked as text first (``check_data_path``), and then
        followed on the disk, links included.
        """
        cleaned = check_data_path(path)
        try:
            resolved = (self._root / cleaned).resolve()
        except _UNFOLLOWABLE as error:
            raise InvalidPath(f"{path!r} is not a path inside the data folder: it cannot be followed "
                              f"(a link that loops, or a name the system refuses)") from error
        if not self._is_inside(resolved):
            raise InvalidPath(f"{path!r} is not a path inside the data folder: it leads outside it "
                              f"(through a link?)")
        return resolved

    def _is_inside(self, resolved: Path) -> bool:
        """True if an already resolved path is the root or lies below it."""
        return resolved == self._root or resolved.is_relative_to(self._root)

    def _folder(self, path: str) -> Path:
        """The real place of a folder of the data root; ``InvalidPath`` if it is not one, or cannot be seen."""
        folder = self._resolve(path)
        try:
            is_folder = folder.is_dir()
        except _UNFOLLOWABLE as error:
            raise InvalidPath(f"{path!r} cannot be read: {_why(error)}") from error
        if not is_folder:
            raise InvalidPath(f"{path!r} is not a folder in the data folder")
        return folder

    def _leads_outside(self, entry: os.DirEntry) -> bool:
        """True if a folder entry is a link whose real place is outside the root."""
        if not entry.is_symlink():
            return False
        try:
            return not self._is_inside(Path(entry.path).resolve())
        except _UNFOLLOWABLE:
            return False             # a link that cannot be followed is not "outside": it is just broken

    # ----------------------------------------------------------------------- the listing

    def listing(self) -> dict:
        """The folders that hold pictures and the JSON files, up to three levels below the root.

        ``{"folders": [{"path": "tiny/images", "images": 3}], "json_files": ["tiny/boxes.json"]}``.
        A folder is listed if it directly holds at least one picture (the count is of files with a
        picture's extension, not checked further); the root itself is not, since a project cannot name
        it. Hidden entries are skipped, a link that leads out of the root is not followed, and a
        folder that cannot be read is left out: this is what dropdowns are made from, and the reason
        a folder typed in cannot be used is what ``folder_problem`` says. Both lists are sorted by
        path, as text.
        """
        folders: list[dict] = []
        json_files: list[str] = []
        self._walk(self._root, "", 0, folders, json_files)
        folders.sort(key=lambda folder: folder["path"])
        json_files.sort()
        return {"folders": folders, "json_files": json_files}

    def _walk(self, folder: Path, relative: str, level: int, folders: list[dict], json_files: list[str]) -> None:
        """List ``folder`` (``level`` levels below the root, ``relative`` is its path with a final "/")."""
        try:
            with os.scandir(folder) as entries:
                found = sorted(entries, key=lambda entry: entry.name)
        except _UNFOLLOWABLE:
            return
        images = 0
        for entry in found:
            if entry.name.startswith("."):
                continue
            try:
                is_folder = entry.is_dir() and not self._leads_outside(entry)
                is_file = not is_folder and entry.is_file()
            except _UNFOLLOWABLE:
                continue
            if is_folder:
                if level < LISTING_DEPTH:
                    self._walk(Path(entry.path), f"{relative}{entry.name}/", level + 1, folders, json_files)
            elif is_file:
                suffix = os.path.splitext(entry.name)[1].lower()
                if suffix in IMAGE_EXTENSIONS:
                    images += 1
                elif suffix == ".json" and level < LISTING_DEPTH:
                    json_files.append(relative + entry.name)
        if images and level >= 1:
            folders.append({"path": relative.removesuffix("/"), "images": images})

    # ----------------------------------------------------------------------- the pictures of a folder

    def scan_images(self, images_dir: str) -> FolderScan:
        """The pictures of a folder, with their sizes, and a line for each thing that is wrong.

        Raises ``InvalidPath`` for a path that leads outside the root, a folder that does not exist,
        and one that cannot be read. The rules of the scan are in the module docstring. The pictures
        are sorted by key, as text, and the problems come in the same order.
        """
        cleaned = check_data_path(images_dir)
        folder = self._folder(cleaned)
        try:
            with os.scandir(folder) as entries:
                found = sorted(entries, key=lambda entry: entry.name)
        except _UNFOLLOWABLE as error:
            raise InvalidPath(f"{cleaned!r} cannot be read: {_why(error)}") from error

        files_by_key: dict[str, list[os.DirEntry]] = {}
        for entry in found:
            key, extension = os.path.splitext(entry.name)
            if entry.name.startswith(".") or extension.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                if entry.is_file():                      # a folder with a picture's name is not a picture
                    files_by_key.setdefault(key, []).append(entry)
            except _UNFOLLOWABLE:
                continue

        images: list[ImageFile] = []
        problems: list[str] = []
        for key in sorted(files_by_key):
            entries = files_by_key[key]
            if len(entries) > 1:
                names = " and ".join(sorted(entry.name for entry in entries))
                problems.append(f"{cleaned}: an image's id is its file name without the extension, so "
                                f"these files would be the same image: {names}")
                continue
            picture = self._look_at(entries[0], f"{cleaned}/{entries[0].name}")
            if isinstance(picture, str):
                problems.append(picture)
            else:
                images.append(ImageFile(key, entries[0].name, *picture))
        return FolderScan(images=images, problems=problems)

    def _look_at(self, entry: os.DirEntry, shown: str) -> tuple[int, int] | str:
        """``(width, height)`` of the picture, or the line that says why it cannot be used.

        ``shown`` is the path to write in that line. Only the header is read, never the pixels.
        """
        if self._leads_outside(entry):
            return f"{shown}: is a link to a file outside the data folder"
        try:
            with Image.open(entry.path) as picture:
                width, height = picture.size
                mode = picture.mode
        except Image.DecompressionBombError:
            return f"{shown}: is too large to open safely"
        except UnidentifiedImageError:
            return f"{shown}: is not a picture that can be read (a PNG or JPEG)"
        except (OSError, SyntaxError, ValueError) as error:
            return f"{shown}: cannot be read as a picture ({_why(error)})"
        if mode.startswith("I;16") or mode in ("I", "F"):
            bits = 16 if mode.startswith("I;16") else 32
            return (f"{shown}: is a {mode} picture, with {bits} bits per pixel; "
                    f"only 8-bit pictures are supported")
        return width, height

    # ----------------------------------------------------------------------- JSON files and folders

    def read_json(self, path: str) -> object:
        """The parsed content of a JSON file. Objects keep the order in which the file lists their keys.

        Raises ``InvalidPath`` for a path that leads outside the root or is not a file, and
        ``ValueError`` (whose message starts with the path) for a file that cannot be read, is not
        UTF-8, or is not JSON.
        """
        cleaned = check_data_path(path)
        file = self._resolve(cleaned)
        try:
            is_file = file.is_file()
        except _UNFOLLOWABLE as error:
            raise InvalidPath(f"{cleaned!r} cannot be read: {_why(error)}") from error
        if not is_file:
            raise InvalidPath(f"{cleaned!r} is not a file in the data folder")
        try:
            return json.loads(file.read_text(encoding="utf-8"))
        # ValueError covers both bad JSON and bad UTF-8; RecursionError is a file of "[[[[[[..." nested deeply.
        except (OSError, ValueError, RecursionError) as error:
            raise ValueError(f"{cleaned} cannot be read: {_why(error)}") from error

    def folder_problem(self, images_dir: str) -> str | None:
        """Why the folder cannot be used, as a sentence, or ``None`` if it can be read.

        It never raises. The expert's requests ask it for every project, to tell a project whose
        folder has gone from a healthy one, so it only looks at the folder and does not list it.
        """
        try:
            folder = self._folder(images_dir)
            with os.scandir(folder):                     # opens the folder, which is what "can be read" means
                pass
        except InvalidPath as error:
            return str(error)
        except _UNFOLLOWABLE as error:
            return f"{images_dir!r} cannot be read: {_why(error)}"
        return None

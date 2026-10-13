"""Export: the use cases that write a project's annotations as one COCO file, list the files, and find one.

What an export is for
---------------------

The expert's drawings live in the database. The training study does not talk to the database: it reads one file,
in the COCO format that ``pycocotools`` and every segmentation library know. Exporting is making that file, from
a project, at a moment the admin chooses::

    exports = Exports(reader, store, clock, build_coco)
    exports.export("CariesXrays")                       # only the finished images
    {"file": "CariesXrays-coco-20261020-101500Z.json", "images": 250, "annotations": 412, "bytes": 1893224}
    exports.export("CariesXrays", include_unfinished=True)      # every image, each with its status

The training config then names that exact file. The program never overwrites or removes an export, so the file a
result was trained on is still there, as it was, when someone asks how the result came to be.

The three steps
---------------

``export`` is three steps, each done by something that is handed to the use case::

    snapshot = reader.read(project, include_unfinished=...)    1. look at the database, at one moment
    document = build(snapshot, now)                            2. turn what was read into the COCO document
    written  = store.write(project, document, now)             3. put the document in a file, whole or not at all

* **The reader** (``ExportReader``) reads the project's labels, images, boxes and annotations in one transaction
  that sees the world as it was when it began. While it reads, the expert goes on saving: a drawing saved halfway
  through is in the file entirely or not at all, and no image is "finished" in one part of the file and "in
  progress" in another. The file shows a single moment.
* **The builder** (``CocoBuilder``) is a function from the snapshot to a dictionary: the format of spec 8.1. It
  needs ``pycocotools`` to code the masks, and the application layer imports nothing but the domain (the rule that
  ``tests/test_architecture.py`` checks), so the use case is *given* the function instead of importing it. This is
  the same inversion as for the database, for a smaller thing: the arrow of the dependency points inwards, and
  ``bootstrap.py`` is the one place that knows that the function is ``infrastructure.coco.build_coco``.
* **The store** (``ExportStore``) writes the file, names it, and finds it again for the list and the download.

The clock is asked once, after the reading, and the moment it gives is used twice: it is the document's
``date_created`` and the file's name, so the two cannot disagree.

Nothing here touches the database's rows: an export reads only, and takes no lock. The project's lock is for
writers (spec 4.6), and a read that needed it would hold the expert up for as long as the file takes to make.

The files
---------

``list`` and ``path`` are the admin screen's: the project's earlier exports, newest first, and the place of one of
them to send as a download. Both are about a project that exists. A project's exports are in a folder named after
it, so the name of a project is the one thing about a request that reaches the disk; ``reader.exists`` is asked
first, and a name that is no project's is ``UnknownProject`` and never a path.

Errors are not caught here: ``UnknownProject`` (the project is not there), ``ExportFailed`` (the disk said no) and
``UnknownExport`` (not an export of that project) go up to the interface, which has an answer for each.
"""

from pathlib import Path

from annotator.application.ports import Clock, CocoBuilder, ExportReader, ExportStore
from annotator.domain.errors import UnknownProject


class Exports:
    """The use cases of the export. Make one with the reader, the store, the clock and the builder of the document.

    ``reader`` takes the snapshot, ``store`` keeps the files, ``clock`` says what time it is and ``build`` is the
    function that makes the document from a snapshot (see "The three steps" in the module docstring).
    """

    def __init__(self, reader: ExportReader, store: ExportStore, clock: Clock, build: CocoBuilder):
        self._reader = reader
        self._store = store
        self._clock = clock
        self._build = build

    def export(self, project: str, *, include_unfinished: bool = False) -> dict:
        """Write the project's COCO file and answer ``{"file", "images", "annotations", "bytes"}``.

        By default only the images that are ``done`` are in the file; ``include_unfinished=True`` puts every image
        of the project in, each with its status. In both cases the annotations are the current versions of those
        that are not deleted. ``file`` is the name of the new file among the project's exports (not a path: ask
        ``path`` for that), ``images`` and ``annotations`` are how many the file holds, ``bytes`` its size.

        The keyword is required (``export(project, True)`` is an error): a bare ``True`` tells the reader of the
        call nothing. Raises ``UnknownProject``, and ``ExportFailed`` if the file cannot be written, in which case
        nothing is left behind.
        """
        snapshot = self._reader.read(project, include_unfinished=include_unfinished)
        now = self._clock.now()
        document = self._build(snapshot, now)
        written = self._store.write(project, document, now)
        return {"file": written["file"], "images": len(document["images"]),
                "annotations": len(document["annotations"]), "bytes": written["bytes"]}

    def path(self, project: str, file: str) -> Path:
        """The place of one of the project's exports, for the web layer to send.

        Raises ``UnknownProject`` for a name that is no project's, and ``UnknownExport`` for a ``file`` that is not
        one of that project's exports (the store checks it against the pattern of an export's name and against what
        the project's folder holds).
        """
        self._require(project)
        return self._store.path(project, file)

    # Last, because inside the class body the name "list" means this method from here on.
    def list(self, project: str) -> list[dict]:
        """The project's exports, newest first: ``[{"file", "created_at", "bytes"}]``.

        ``created_at`` is the UTC second in the name of the file, as a JSON time. A project that has no export has
        an empty list. Raises ``UnknownProject``, and ``ExportFailed`` if the folder cannot be read.
        """
        self._require(project)
        return self._store.list(project)

    def _require(self, project: str) -> None:
        """Raise ``UnknownProject`` unless a project has exactly this name."""
        if not self._reader.exists(project):
            raise UnknownProject(project)

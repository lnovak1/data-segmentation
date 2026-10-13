"""Views: the plain dictionaries the use cases hand to the screens.

A use case works with domain objects, a ``Project``, an ``ImageTask``, a ``datetime``. A screen cannot
use those: what it receives is JSON. So a use case ends by turning what it found into a *view*, a
dictionary (or a list of them) made only of what JSON can carry: text, numbers, ``True`` and ``False``,
``None``, lists and dictionaries. No ``datetime`` and no domain object is ever inside one. The layer
above, the web interface, sends the view as it is, and that is the reason the shapes are written down
here, in one place: **the shape of a view is part of the API**, and a change to it is a change the
screens have to know about.

There are two sets. The views of **project set-up** are the admin's: the report of ``ProjectSetup.check`` and
the answer of ``refresh``. (The summary of a project, ``{"name", "archived", "created_at", ...}``, is made by
``Queries.project_summaries``, because the database counts the images and boxes better than a use case
could.) The views of the **expert's work** are the shapes that the iPad reads, which did not change from the
first version of the program (spec 7.1), with the same keys in the same order::

    label_view(label, n_uses)                 {"label_id", "name", "color", "n_uses"}
    annotation_view(annotation, key, catalog) {"annotation_id", "image_id", "label_id", "label_name", "color",
                                               "unsure", "deleted", "source", "linked_boxes", "bbox", "area",
                                               "version"}
    box_view(state)                           {"box_id", "xmin", "ymin", "xmax", "ymax", "decision",
                                               "linked_annotations", "resolved"}
    image_view(task, catalog)                 {"image_id", "width", "height", "display_scale", "status",
                                               "boxes", "annotations"}

The smaller answers (``{"image_id", "status"}`` for an image that was opened, the list of projects) are
written in the use case that gives them, where they are described.

Times
-----

Every time in a view is text in one format, ``2026-10-11T14:03:22.123+00:00``: UTC, with milliseconds.
``format_time`` writes it. Times are kept as ``datetime`` everywhere else, and are turned into text at
this last step, never earlier, so that nobody compares or adds up pieces of text.
"""

from datetime import datetime, timezone

from annotator.domain.boxes import BoxState
from annotator.domain.images import Annotation, ImageTask
from annotator.domain.labels import Label, LabelCatalog


def format_time(moment: datetime | None) -> str | None:
    """A time as the JSON answers write it: UTC, with milliseconds. ``None`` stays ``None``.

    ``datetime(2026, 10, 11, 11, 3, 22, 123999, tzinfo=<UTC-3>)`` becomes
    ``"2026-10-11T14:03:22.123+00:00"``: the same moment in UTC, cut to the millisecond (not rounded,
    so a time never moves forward). The milliseconds are always written, even when they are zero, so
    that every time has the same length. ``moment`` must know its time zone.
    """
    return None if moment is None else moment.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def report_view(*, name: str, images: int, boxes: int, groups: list[dict], queue_order: list[str],
                problems: list[str], warnings: list[str]) -> dict:
    """The report of a check, which is what the new-project form shows::

        {"name": "tiny", "images": 3, "boxes": 3,
         "groups": [{"name": "test_expert_priority", "images": 1}, ...],
         "queue_order": ["test_expert_priority", "test", "val", "train"],
         "problems": ["..."], "warnings": ["..."]}

    ``images`` and ``boxes`` are how many the project would have. ``groups`` has one entry for each
    name of the queue order, in that order, with how many images the queue would put in it. The
    ``problems`` block the creation of the project and the ``warnings`` do not; each is a sentence for
    a person.
    """
    return {"name": name, "images": images, "boxes": boxes, "groups": groups, "queue_order": queue_order,
            "problems": problems, "warnings": warnings}


def refresh_view(*, added: int, missing: int, requeued: int, problems: list[str]) -> dict:
    """The answer of a refresh::

        {"added": 2, "missing": 0, "requeued": 5, "problems": []}

    ``added`` is how many new images were registered, ``missing`` how many registered images have no
    file in the folder now, and ``requeued`` how many registered images got another place in the
    queue. ``problems`` has a line for each file that was skipped because it could not be used, and
    is an empty list when none was. The key is **always there**, so that a screen never has to ask
    whether it exists: the shape of the answer does not depend on how the refresh went.
    """
    return {"added": added, "missing": missing, "requeued": requeued, "problems": problems}


# --------------------------------------------------------------------------- the expert's work


def label_view(label: Label, n_uses: int) -> dict:
    """A label as the iPad reads it::

        {"label_id": 1, "name": "Cárie", "color": "#e6194b", "n_uses": 3}

    ``n_uses`` is how many annotations use the label, the deleted ones too: 0 means that the label can be
    deleted. A ``Label`` cannot say it (annotations belong to other aggregates), so the use case counts the
    uses and hands the number in.
    """
    return {"label_id": label.label_id, "name": label.name, "color": label.color, "n_uses": n_uses}


def annotation_view(annotation: Annotation, image_key: str, catalog: LabelCatalog) -> dict:
    """An annotation as the iPad reads it::

        {"annotation_id": 7, "image_id": "000001", "label_id": 1, "label_name": "Cárie", "color": "#e6194b",
         "unsure": False, "deleted": False, "source": "box", "linked_boxes": ["000001_b00"],
         "bbox": [50, 50, 100, 100], "area": 2300, "version": 2}

    ``image_key`` is the image the annotation is on (the annotation does not know it) and ``catalog`` the
    project's labels: ``label_name`` and ``color`` are the label's *now*, so renaming a label is seen on every
    annotation at once. ``source`` is ``"box"``, ``"expert_added"`` or ``None`` (a project without boxes);
    ``bbox`` is ``[x0, y0, x1, y1]`` in the pixels of the original, ``x1`` and ``y1`` not included, and
    ``area`` the number of pixels drawn. The annotation must have been saved: it needs its number.
    """
    label = catalog.get(annotation.label_id)
    return {"annotation_id": annotation.annotation_id, "image_id": image_key, "label_id": annotation.label_id,
            "label_name": label.name, "color": label.color, "unsure": annotation.unsure,
            "deleted": annotation.deleted, "source": annotation.source,
            "linked_boxes": list(annotation.linked_boxes), "bbox": annotation.bbox.as_list(),
            "area": annotation.area, "version": annotation.version}


def box_view(state: BoxState) -> dict:
    """A reference box and where it stands, as the iPad reads it::

        {"box_id": "000001_b00", "xmin": 50, "ymin": 50, "xmax": 100, "ymax": 100,
         "decision": "wrong_box", "linked_annotations": [7], "resolved": True}

    The corners are in the pixels of the original, ``xmax`` and ``ymax`` not included. ``decision`` is the
    latest verdict on the box (``"wrong_box"``, ``"cleared"``) or ``None``; ``linked_annotations`` are the
    numbers of the annotations that are linked to it and not deleted; ``resolved`` says that the box is dealt
    with, by one of those or by a ``wrong_box`` verdict.
    """
    box = state.box
    return {"box_id": box.box_id, "xmin": box.bbox.x0, "ymin": box.bbox.y0, "xmax": box.bbox.x1,
            "ymax": box.bbox.y1, "decision": state.decision, "linked_annotations": list(state.linked_annotations),
            "resolved": state.resolved}


def image_view(task: ImageTask, catalog: LabelCatalog) -> dict:
    """Everything the screen of an image needs, as the iPad reads it::

        {"image_id": "000001", "width": 1024, "height": 768, "display_scale": 1.0, "status": "in_progress",
         "boxes": [box_view, ...], "annotations": [annotation_view, ...]}

    ``width`` and ``height`` are those of the original, in whose pixels the boxes and the masks are;
    ``display_scale`` says by what factor the picture the iPad draws on was shrunk (1.0 for none). The
    ``boxes`` come in the order of the boxes file and the ``annotations`` are those that are not deleted,
    by number. ``catalog`` is the project's labels, for the names and colours.
    """
    return {"image_id": task.key, "width": task.width, "height": task.height,
            "display_scale": task.display_scale, "status": task.status,
            "boxes": [box_view(state) for state in task.box_states()],
            "annotations": [annotation_view(annotation, task.key, catalog)
                            for annotation in task.live_annotations()]}

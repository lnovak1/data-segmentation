"""Boxes: the reference boxes of an image, the verdicts on them, and the rule that links a drawing.

Some projects come with *reference boxes*: rectangles, found by another program, that mark where
a lesion may be. In CariesXrays the expert audits them. Each box is either confirmed, by drawing
the lesion it contains, or flagged as a *wrong box* (nothing there, a restoration, an artefact).
When every box of an image has been dealt with, the image can be marked done. A project without
boxes simply has none of this.

This module holds the small pieces that never change, and the one rule that needs only them. The
rules that tie the boxes to an image's annotations and to its progress are in ``ImageTask``
(``images.py``), because each of them needs the whole image at once.

**The box.** ``ReferenceBox(box_id, bbox)`` is an id, unique in the project (``img_a_b00``), and a
``BBox`` in the pixels of the original image, with ``x1`` and ``y1`` not included like everywhere
in the domain: a box with ``BBox(50, 50, 100, 100)`` covers the pixels 50 to 99. Boxes are fixed
when the project is created, and an image lists them in the order of the boxes file.

**Linking.** When the expert saves a drawing in a project with boxes, the annotation is linked to
the box that holds most of it (``auto_link``): the box with the most pixels of the mask, if those
are at least half of all the pixels of the mask (``LINK_MIN_SHARE``). A drawing that lies mostly
outside every box belongs to none, and then it is something the expert saw that the boxes missed::

    mask of 100 pixels, 70 inside box A and 30 inside box B    ->  "A"
    mask of 100 pixels, 40 inside A, 30 inside B, 30 outside   ->  None   (40 % is less than half)

When two boxes hold the same number of pixels (boxes that overlap, or a mask split evenly) the one
listed first wins. The expert can set the links by hand afterwards, and from then on the program
leaves them alone (see ``ImageTask.set_links``).

**Decisions.** The expert's verdict on a box is a ``BoxDecision``: ``wrong_box`` flags the box and
``cleared`` takes the flag back. A decision is never changed or removed: each one is a line added
to the history, and only the *latest* line about a box counts. That is how the history stays
complete (who flagged the box, why, when, and who changed their mind) while the box still has one
answer.

**Resolved.** A box is *resolved* when an annotation that is not deleted is linked to it, or when
its latest decision is ``wrong_box``. Deleting the only annotation of a box, or clearing its flag,
makes it unresolved again. ``BoxState`` is the answer for one box at one moment; the image makes
them (``ImageTask.box_states``) because the answer depends on its annotations and its decisions.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from annotator.domain.geometry import BBox
from annotator.domain.masks import Mask

# The two verdicts on a box. (The database refuses any other.)
WRONG_BOX = "wrong_box"
CLEARED = "cleared"
DECISIONS = (WRONG_BOX, CLEARED)

# The share of a mask's pixels that a box must hold for the annotation to be linked to it.
LINK_MIN_SHARE = 0.5


@dataclass(frozen=True)
class ReferenceBox:
    """A box to review: its id, and where it is on the image (``x1`` and ``y1`` not included).

    It is a value: frozen, and equal to any box with the same id and corners.
    """

    box_id: str
    bbox: BBox


@dataclass(frozen=True)
class BoxDecision:
    """One verdict on a box: ``wrong_box`` or ``cleared``, with who gave it, why, and when.

    ``reason`` is the optional quick reason the expert picked (healthy, restoration, artefact,
    other), ``annotator`` the person, and ``decided_at`` a ``datetime`` in UTC. Frozen, because a
    verdict is a line of the history and the history is only ever added to.
    """

    box_id: str
    decision: str
    reason: str | None
    annotator: str | None
    decided_at: datetime


def auto_link(mask: Mask, boxes: Sequence[ReferenceBox]) -> str | None:
    """The id of the box that an annotation with this mask belongs to, or ``None``.

    ``mask`` is the annotation's mask, cut to its tight bounds, with the ``bbox`` that says where
    it sits in the image. ``boxes`` are the boxes of that image.

    Each box is given the number of mask pixels that lie inside it. The box with the most wins,
    if it holds at least half of all the pixels of the mask (``LINK_MIN_SHARE``): a drawing that
    lies mostly outside every box belongs to none. When two boxes hold the same number of pixels
    the one listed first wins. A mask with no pixel set, or one that touches no box, gets ``None``.
    Nothing is changed.
    """
    placed = mask.bbox
    best_box, best_inside = None, 0
    for box in boxes:
        # The part of the box that is over the mask's rectangle, in the image's coordinates.
        left, right = max(box.bbox.x0, placed.x0), min(box.bbox.x1, placed.x1)
        top, bottom = max(box.bbox.y0, placed.y0), min(box.bbox.y1, placed.y1)
        if left >= right or top >= bottom:
            continue
        inside = int(np.count_nonzero(
            mask.pixels[top - placed.y0:bottom - placed.y0, left - placed.x0:right - placed.x0]))
        if inside > best_inside:  # ">" and not ">=": on a tie the first box keeps the place
            best_box, best_inside = box.box_id, inside
    if best_box is not None and best_inside >= LINK_MIN_SHARE * mask.area:
        return best_box
    return None


@dataclass
class BoxState:
    """Where one box stands: its latest verdict, the annotations on it, and whether it is settled.

    ``decision`` is the latest verdict on the box, ``"wrong_box"`` or ``"cleared"``, and ``None``
    if there has never been one. ``linked_annotations`` are the numbers of the annotations linked
    to the box that are not deleted, lowest first; an annotation that has not been saved yet has
    no number, so it is not listed, although it does settle the box. ``resolved`` is true if the
    box has such an annotation or its decision is ``"wrong_box"``.

    It is a picture of the moment, made by ``ImageTask.box_states``: changing it changes nothing.
    """

    box: ReferenceBox
    decision: str | None
    linked_annotations: list[int]
    resolved: bool

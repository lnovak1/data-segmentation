"""Geometry: the box of an annotation, and how large the picture on the iPad is.

**The box.** ``BBox(x0, y0, x1, y1)`` is the smallest rectangle of the image that holds an
annotation. Its corners are pixel positions, counted from the top-left corner of the image with x
going right and y going down, and the far edges, ``x1`` and ``y1``, are **not** part of the box.
That is how Python slices work, so a box cuts its pixels straight out of an image::

    image[box.y0:box.y1, box.x0:box.x1]

``BBox(50, 50, 90, 90)`` is 40 pixels wide and 40 high and covers the pixels 50 to 89. Because the
far edges are left out, a box whose far edge is not past its near edge (``x1 <= x0``) has no pixel
at all, and that is refused: an annotation always has at least one pixel.

Two other readers want the box written another way, and ``BBox`` writes both::

    box.as_list()   [50, 50, 90, 90]   x0, y0, x1, y1: the corners, as the API sends them
    box.as_coco()   [50, 50, 40, 40]   x, y, width, height: the layout of the COCO file format

**The display image.** The iPad draws on a canvas, and a canvas has a size limit (the picture is
kept to 4096 pixels on the long side and 16 million pixels in all). The CariesXrays images are
well inside it and are shown as they are, but a project can have larger ones, such as the
5472 x 3648 pictures of a 20-megapixel camera. So the iPad is not sent the original, but a
*display image*: the original shrunk, if it has to be, to fit. ``display_scale`` says by what
factor (1 when nothing had to be done) and ``display_size`` says the size in pixels that the
display image has::

    display_scale(5472, 3648)   0.7485...   the factor that brings 5472 down to 4096
    display_size(5472, 3648)    (4096, 2730)

Masks are drawn on the display image and kept at the size of the original, so the scale is also
how one is turned into the other (see ``masks.py``). Making the picture itself is a job for
infrastructure; the sizes it must have are worked out here, once, so that every part of the
program agrees on them.
"""

import math
import operator
from dataclasses import dataclass

# The limits of the display image, which come from the size limit of a canvas on the iPad: the
# long side is at most 4096 pixels and the whole picture at most 16 million pixels.
MAX_DISPLAY_SIDE = 4096
MAX_DISPLAY_PIXELS = 16_000_000

# A bit of slack for ``display_size`` (see there). It is far larger than the rounding error of
# floating point numbers and far smaller than anything that matters in a picture.
_TOLERANCE = 1e-6


@dataclass(frozen=True)
class BBox:
    """A rectangle of pixels: ``image[y0:y1, x0:x1]``. The far edges, ``x1`` and ``y1``, are out.

    It is a value: frozen (it cannot be changed once made), equal to any box with the same
    corners, and usable as a dictionary key. The corners are plain ``int``s whatever was given:
    numbers that come out of a numpy array are turned into Python integers, which is what the
    database drivers accept, and a float is refused with a ``TypeError``, since a pixel position
    is a whole number. Raises ``ValueError`` for a box with no pixel, ``x1 <= x0`` or ``y1 <= y0``.
    """

    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        # The class is frozen, so the usual ``self.x0 = ...`` is refused; object.__setattr__ is
        # the way to set a field while the object is still being made.
        for name in ("x0", "y0", "x1", "y1"):
            object.__setattr__(self, name, operator.index(getattr(self, name)))
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"the box {self.as_list()} is empty: x1 must be larger than x0 and "
                             f"y1 larger than y0 (x1 and y1 are not part of the box)")

    @property
    def width(self) -> int:
        """How many pixels wide the box is, ``x1 - x0``."""
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        """How many pixels high the box is, ``y1 - y0``."""
        return self.y1 - self.y0

    def as_list(self) -> list[int]:
        """The corners, ``[x0, y0, x1, y1]``: how the annotator's API writes a box."""
        return [self.x0, self.y0, self.x1, self.y1]

    def as_coco(self) -> list[int]:
        """The box as COCO writes it, ``[x, y, width, height]``: the near corner and the size."""
        return [self.x0, self.y0, self.width, self.height]


def display_scale(width: int, height: int) -> float:
    """By what factor an image of this size is shrunk to be shown, at most 1.

    The factor makes the longest side fit in 4096 pixels and the whole picture in 16 million
    pixels, and is 1 for an image that already does. A position in the display image, times
    ``1 / display_scale``, is the position in the original. The sizes must be positive.
    """
    return min(1.0,
               MAX_DISPLAY_SIDE / max(width, height),
               math.sqrt(MAX_DISPLAY_PIXELS / (width * height)))


def display_size(width: int, height: int) -> tuple[int, int]:
    """The size in pixels of the display image of a ``width`` x ``height`` picture.

    This is the one place where that size is worked out: the display image is made this size,
    and the API refuses a drawing larger than it.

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

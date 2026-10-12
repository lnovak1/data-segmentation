"""Masks: the pixels of one annotation, and how the Pencil's drawing becomes one.

A *mask* says which pixels of an image belong to an annotation: a boolean array, ``True`` where
the expert painted. ``Mask`` holds that array together with the ``BBox`` that says where in the
image it belongs. This module is about pixels only. It knows nothing about the database, labels or
boxes, and it reads and writes no picture: turning an uploaded PNG into a boolean array, and a
mask into the PNG that is kept, is the job of infrastructure's mask codec.

**Two sizes of the same image.** The iPad draws on the *display image*, which can be smaller than
the original (see ``geometry.display_scale``: at most 4096 pixels on the long side and 16 million
in all). Masks are always kept at the size of the *original*, so that they stay right if the
display image is ever made differently. The two are tied by ``scale``, the display size divided by
the original size (1 when the image is shown as it is, less than 1 when it was shrunk): a point
(x, y) of the original is at (x * scale, y * scale) on the display.

**From the drawing to the mask.** The iPad does not upload a picture of the whole image. It sends
a *crop*: a picture just big enough to hold the strokes, together with ``offset_xy``, the display
pixel where the crop's top-left corner is. The codec reads the picture as ``True``/``False``
pixels, and then ``Mask.place`` puts the crop in the original's pixels in three steps:

1. the crop is enlarged by 1 / ``scale`` with nearest-neighbour: every pixel of the original takes
   the value of the display pixel it falls in, so no pixel becomes half drawn;
2. it is cut off at the edges of the image: a stroke that ran past the border is clipped there;
3. it is trimmed to the smallest box that holds all the drawn pixels.

It gives the mask, or raises ``EmptyMask`` if no drawn pixel is left. A small example: a 2 x 2
blob drawn at the display position (10, 10), on an image shown at half size, covers 4 x 4 pixels
of the original from (20, 20) on::

    Mask.place(np.ones((2, 2), dtype=bool), (10, 10), 0.5, (300, 200)).bbox
    BBox(x0=20, y0=20, x1=24, y1=24)

**A mask is trimmed.** What ``place`` makes holds no empty margin: ``pixels`` is exactly as large as
the box, ``bbox.height`` rows by ``bbox.width`` columns, and the drawing touches all four of its
sides. So the pixel at row ``r`` and column ``c`` of the array is the pixel ``(bbox.x0 + c,
bbox.y0 + r)`` of the image, and a mask the size of a lesion costs the memory of a lesion, not of
an X-ray. ``Mask.to_full`` is the way back: the mask on a blank picture the size of the image,
which is what an export wants.

**A ``Mask`` is not frozen, and two masks are equal only if they are the same object.** The pixels
are a numpy array, which Python cannot lock, so the object is only as unchangeable as its users are
careful: nothing in the program changes a mask once it is made. And ``==`` on two arrays gives an
array of answers and not one yes or no, which the ``==`` that a dataclass writes for itself cannot
use, so it is switched off (``eq=False``). To compare what two masks hold, compare their ``bbox``
and use ``np.array_equal`` on their ``pixels``.
"""

import math
from dataclasses import dataclass

import numpy as np

from annotator.domain.errors import EmptyMask
from annotator.domain.geometry import BBox


@dataclass(eq=False)
class Mask:
    """The pixels of one annotation, and the box that says where they belong in the image.

    ``pixels`` is a boolean array of ``bbox.height`` rows and ``bbox.width`` columns, ``True`` where
    the expert painted. A mask made by ``Mask.place`` is also trimmed (see the module docstring).
    The constructor checks the two things that are cheap and always a bug if wrong, the type and
    the shape of the array (``ValueError``). It does not look for the drawing's edges again.
    """

    pixels: np.ndarray
    bbox: BBox

    def __post_init__(self) -> None:
        if not isinstance(self.pixels, np.ndarray) or self.pixels.dtype != np.bool_:
            raise ValueError("a mask's pixels must be a numpy array of booleans (True where drawn)")
        if self.pixels.shape != (self.bbox.height, self.bbox.width):
            raise ValueError(f"the pixels have the shape {self.pixels.shape} (rows, columns), but "
                             f"the box {self.bbox.as_list()} needs {self.bbox.height} rows by "
                             f"{self.bbox.width} columns")

    @property
    def area(self) -> int:
        """How many pixels are drawn: the ``True`` ones, not the size of the box."""
        return int(np.count_nonzero(self.pixels))

    @classmethod
    def place(cls, crop: np.ndarray, offset_xy: tuple[int, int], scale: float,
              image_size: tuple[int, int]) -> "Mask":
        """Put a crop drawn on the display into the pixels of the original image.

        ``crop`` is a 2-D array that is ``True`` where drawn and ``offset_xy`` is the display pixel
        ``(x, y)`` of its top-left corner; it can be negative, since a stroke may start outside
        the image. ``scale`` is the display size over the original size and ``image_size`` is
        ``(width, height)`` of the *original*.

        Every pixel of the original takes the value of the display pixel that contains its centre,
        that is, the pixel (x, y) of the original takes the pixel ``floor((x + 0.5) * scale)`` of
        the display (and the same for y). That is nearest-neighbour enlargement by 1 / ``scale``:
        at ``scale`` 0.5, one display pixel becomes a block of 2 x 2; at 0.75, three display pixels
        become four. Pixels of the original that the crop does not cover, or that are outside the
        image, are dropped; so are the empty margins around what was drawn.

        Returns the ``Mask``: a boolean array of ``y1 - y0`` rows and ``x1 - x0`` columns, and the
        box ``BBox(x0, y0, x1, y1)`` that holds it in the original, the smallest box that has all
        the drawn pixels, with ``x1`` and ``y1`` not included (the mask is ``image[y0:y1, x0:x1]``).
        The numbers of the box are Python integers.

        Raises ``EmptyMask`` when no drawn pixel is left, and ``ValueError`` for a crop that is
        not 2-D or a scale that is not a positive number.
        """
        crop = np.asarray(crop, dtype=bool)
        if crop.ndim != 2:
            raise ValueError(f"a crop has rows and columns, so 2 dimensions, not {crop.ndim}")
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"the scale must be a positive number, not {scale!r}")
        width, height = image_size
        offset_x, offset_y = int(offset_xy[0]), int(offset_xy[1])
        crop_height, crop_width = crop.shape

        # The display column (or row) of the crop that each column (or row) of the original falls
        # in, and which of them the crop covers. The display position never goes down as the
        # original's does, so the covered ones are a single run of neighbours.
        crop_columns = np.floor((np.arange(width) + 0.5) * scale).astype(np.int64) - offset_x
        crop_rows = np.floor((np.arange(height) + 0.5) * scale).astype(np.int64) - offset_y
        columns = np.flatnonzero((crop_columns >= 0) & (crop_columns < crop_width))
        rows = np.flatnonzero((crop_rows >= 0) & (crop_rows < crop_height))
        if columns.size == 0 or rows.size == 0:
            raise EmptyMask()

        # The covered part of the original, in one step: ix_ picks, for every row and column of it,
        # the display pixel at the crossing of its row and its column.
        covered = crop[np.ix_(crop_rows[rows], crop_columns[columns])]

        drawn_rows = np.flatnonzero(covered.any(axis=1))
        drawn_columns = np.flatnonzero(covered.any(axis=0))
        if drawn_rows.size == 0:
            raise EmptyMask()
        top, bottom = drawn_rows[0], drawn_rows[-1] + 1
        left, right = drawn_columns[0], drawn_columns[-1] + 1

        # copy() so that the mask does not hold on to the (possibly much larger) covered part.
        pixels = covered[top:bottom, left:right].copy()
        x0, y0 = int(columns[0] + left), int(rows[0] + top)
        return cls(pixels, BBox(x0, y0, x0 + int(right - left), y0 + int(bottom - top)))

    def to_full(self, image_size: tuple[int, int]) -> np.ndarray:
        """The mask on a blank picture the size of the image: a boolean array of (height, width).

        ``image_size`` is ``(width, height)`` of the original, like the one given to ``place``.
        Everything outside the box is ``False``. Raises ``ValueError`` if the box does not lie
        inside an image of that size, which means the mask belongs to another image.
        """
        width, height = image_size
        box = self.bbox
        if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height:
            raise ValueError(f"the box {box.as_list()} does not fit in an image of "
                             f"{width} x {height} pixels")
        full = np.zeros((height, width), dtype=bool)
        full[box.y0:box.y1, box.x0:box.x1] = self.pixels
        return full

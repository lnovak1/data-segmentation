"""Masks: the pixels of one annotation, from the Pencil's drawing to the file that is kept.

A *mask* says which pixels of an image belong to an annotation: a boolean array, ``True`` where
the expert painted. This module is about pixels and PNG files only; it knows nothing about the
database, labels or boxes (``annotator.annotations`` puts those together).

**Two sizes of the same image.** The iPad draws on the *display image*, which can be smaller
than the original (see ``annotator.images.display_scale``: at most 4096 pixels on the long side
and 16 million in all). Masks are always kept at the size of the *original*, so that they stay
right if the display image is ever made differently. The two are tied by ``scale``, the display
size divided by the original size (1 when the image is shown as it is, less than 1 when it was
shrunk): a point (x, y) of the original is at (x * scale, y * scale) on the display.

**From the drawing to the mask.** The iPad does not upload a picture of the whole image. It
sends a *crop*: a PNG just big enough to hold the strokes, together with ``offset_xy``, the
display pixel where the crop's top-left corner is. In four steps:

1. ``decode_mask_png`` reads the PNG as ``True``/``False`` pixels. A browser canvas exports RGBA
   pictures that are transparent where nothing was drawn, so the *alpha* channel is what counts;
   a picture with no alpha channel is read by its brightness instead.
2. ``place_mask`` puts the crop in the original's pixels: it is enlarged by 1 / ``scale`` with
   nearest-neighbour (every pixel of the original takes the value of the display pixel it falls
   in, so no pixel becomes half drawn), cut off at the edges of the image (a stroke that ran past
   the border is clipped there) and trimmed to the smallest box that holds all the drawn pixels.
   It gives that box with the mask, or ``None`` if nothing is left.
3. ``save_mask`` writes the trimmed mask as a 1-bit PNG (white where drawn). The box says where
   in the image the file belongs; the annotation keeps it in the database.
4. ``load_mask`` reads such a file back.

Nothing in this module deletes a mask file. ``annotator.annotations`` gives every file a name of
its own (the annotation and the version) and writes each one once, so a kept mask is never
replaced either.
"""

import io
import math
from pathlib import Path

import numpy as np
from PIL import Image

from annotator.images import save_png_atomic

# A pixel counts as drawn when its alpha (or, without alpha, its brightness) is at least this,
# on the scale of an 8-bit channel, 0 to 255: the middle of the range.
THRESHOLD = 128


class InvalidMaskError(ValueError):
    """The bytes are not a PNG picture that can be read as a mask (cut short, damaged, or not
    a PNG at all)."""


class EmptyMaskError(ValueError):
    """The drawing has no pixel inside the image, so there is nothing to save as an annotation."""


def decode_mask_png(data: bytes) -> np.ndarray:
    """Read the PNG that the iPad uploaded and return its pixels as a boolean array.

    The array has one row per row of the picture; ``True`` means drawn. If the picture has an
    alpha channel (modes RGBA and LA, or a palette or colour-key transparency) the alpha says
    it: a value of 128 or more is drawn. Without one, the brightness does the same job, so a
    black and white picture of the mask works too (a colour picture is converted to grey in the
    usual way). Only PNG is accepted.

    Raises ``InvalidMaskError`` if the bytes are not a readable PNG.
    """
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as picture:
            if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
                values = picture.convert("RGBA").getchannel("A")
            else:
                values = picture.convert("L")
            return np.asarray(values) >= THRESHOLD
    # Pillow reports a picture it cannot read in several ways: UnidentifiedImageError and a
    # file that ends too early are OSError, a damaged chunk is SyntaxError, and a size that is
    # a risk to memory is DecompressionBombError.
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidMaskError(f"the mask is not a readable PNG picture: {error}") from error


def place_mask(crop: np.ndarray, offset_xy: tuple[int, int], scale: float,
               image_size: tuple[int, int]
               ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Put a crop drawn on the display into the pixels of the original image.

    ``crop`` is a 2-D array that is ``True`` where drawn (``decode_mask_png`` makes one) and
    ``offset_xy`` is the display pixel ``(x, y)`` of its top-left corner; it can be negative,
    since a stroke may start outside the image. ``scale`` is the display size over the original
    size and ``image_size`` is ``(width, height)`` of the *original*.

    Every pixel of the original takes the value of the display pixel that contains its centre,
    that is, the pixel (x, y) of the original takes the pixel ``floor((x + 0.5) * scale)`` of
    the display (and the same for y). That is nearest-neighbour enlargement by 1 / ``scale``:
    at ``scale`` 0.5, one display pixel becomes a block of 2 x 2; at 0.75, three display pixels
    become four. Pixels of the original that the crop does not cover, or that are outside the
    image, are dropped; so are the empty margins around what was drawn.

    Returns ``(mask, (x0, y0, x1, y1))``: a boolean array of ``y1 - y0`` rows and ``x1 - x0``
    columns, and the box that holds it in the original, the smallest box that has all the drawn
    pixels, with ``x1`` and ``y1`` not included (the mask is ``image[y0:y1, x0:x1]``). The
    numbers of the box are Python integers. Returns ``None`` when no drawn pixel is left.

    Raises ``ValueError`` for a crop that is not 2-D or a scale that is not a positive number.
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
        return None

    # The covered part of the original, in one step: ix_ picks, for every row and column of it,
    # the display pixel at the crossing of its row and its column.
    covered = crop[np.ix_(crop_rows[rows], crop_columns[columns])]

    drawn_rows = np.flatnonzero(covered.any(axis=1))
    drawn_columns = np.flatnonzero(covered.any(axis=0))
    if drawn_rows.size == 0:
        return None
    top, bottom = drawn_rows[0], drawn_rows[-1] + 1
    left, right = drawn_columns[0], drawn_columns[-1] + 1

    # copy() so that the mask does not hold on to the (possibly much larger) covered part.
    mask = covered[top:bottom, left:right].copy()
    x0, y0 = int(columns[0] + left), int(rows[0] + top)
    return mask, (x0, y0, x0 + int(right - left), y0 + int(bottom - top))


def save_mask(path: Path, mask: np.ndarray) -> None:
    """Write a mask to ``path`` as a 1-bit PNG: white where drawn, black elsewhere.

    The write is atomic and makes the folders above ``path`` if they are missing (it is
    ``annotator.images.save_png_atomic``), and durable: the file is on the disk, under its name,
    before this returns, because a mask is the expert's work and exists nowhere else. The picture
    has the size of the mask, so what the file does not say, where in the image it belongs, is
    for the caller to keep.
    """
    save_png_atomic(path, Image.fromarray(np.asarray(mask, dtype=bool)), durable=True)


def load_mask(path: Path) -> np.ndarray:
    """Read a mask file that ``save_mask`` wrote and return it as a boolean array.

    Raises ``FileNotFoundError`` if there is no such file.
    """
    with Image.open(path) as picture:
        return np.asarray(picture.convert("L")) >= THRESHOLD

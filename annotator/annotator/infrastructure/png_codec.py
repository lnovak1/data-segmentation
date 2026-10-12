"""The PNG codec: masks as PNG pictures, in both directions.

A mask is a grid of True and False pixels (a numpy array of booleans, ``True`` where drawn). Two
kinds of PNG carry one.

* **The upload.** The iPad sends each drawing as the picture its canvas exports: RGBA, opaque where
  the expert drew and transparent elsewhere. ``decode_mask_png`` turns it into True/False pixels.
  A picture with an alpha channel (RGBA, LA, or a palette or a colour with transparency) is read by
  its alpha, and one without by its brightness, so a black and white picture of a mask works too;
  either way, 128 or more on the scale of 0 to 255 counts as drawn. Only PNG is accepted: a mask is
  a PNG by contract, and a JPEG would only work by accident.
* **The stored mask.** Each drawing is kept in the ``masks`` table as a 1-bit PNG (Pillow's mode
  ``"1"``, white where drawn), cropped to the drawing's box. ``encode_mask_png`` writes it and
  ``decode_mask_png`` reads it back. A 1-bit PNG of a lesion is a few hundred bytes.

``png_size`` reads only the start of a PNG, where its width and height are written, and decodes
nothing. That lets the server refuse a drawing larger than the image it was drawn on *before*
decoding it, which matters because a PNG is compressed: a few kilobytes can decode into gigabytes::

    png_size(upload)           (412, 230)                    width and height, from the header
    decode_mask_png(upload)    230 rows x 412 columns of True/False

All three raise the domain's ``InvalidMask`` when the bytes are not a PNG they can read: empty, cut
short, damaged, or a picture of another format.

``PngMaskCodec`` puts the three together as one object. It is the codec that the use cases are
handed, so they can turn PNGs into masks without importing Pillow.
"""

import io

import numpy as np
from PIL import Image

from annotator.domain.errors import InvalidMask

# A pixel counts as drawn when its alpha (or, without alpha, its brightness) is at least this, on
# the scale of an 8-bit channel, 0 to 255: the middle of the range.
THRESHOLD = 128

# The ways Pillow says "I cannot read this picture": an unknown format and a file that ends too
# early are OSError (UnidentifiedImageError is one), a damaged chunk is SyntaxError, a bad value is
# ValueError, and a size that would endanger the memory is DecompressionBombError.
_UNREADABLE = (OSError, SyntaxError, ValueError, Image.DecompressionBombError)


def decode_mask_png(data: bytes) -> np.ndarray:
    """Read a PNG mask and return its pixels as a boolean array, one row per row of the picture.

    ``True`` means drawn. If the picture has an alpha channel (modes RGBA and LA, or a palette or a
    colour-key transparency) the alpha says it: 128 or more is drawn. Without one, the brightness
    does the same job (a colour picture is turned to grey in the usual way). Raises
    ``InvalidMask`` if the bytes are not a readable PNG.
    """
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as picture:
            if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
                values = picture.convert("RGBA").getchannel("A")
            else:
                values = picture.convert("L")
            return np.asarray(values) >= THRESHOLD
    except _UNREADABLE as error:
        raise InvalidMask(f"the mask is not a readable PNG picture: {error}") from error


def encode_mask_png(pixels: np.ndarray) -> bytes:
    """The 1-bit PNG of a mask: white where ``pixels`` is ``True``, black elsewhere.

    The picture has the size of the array (one row per row), so what it does not say, where in the
    image the mask belongs, is kept beside it: the ``masks`` row has the box.
    """
    # A boolean array becomes a picture of mode "1", one bit per pixel. Pillow wants the pixels in
    # one block of memory; a slice of a larger mask may not be, so it is copied into one if needed.
    picture = Image.fromarray(np.ascontiguousarray(pixels, dtype=bool))
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return buffer.getvalue()


def png_size(data: bytes) -> tuple[int, int]:
    """``(width, height)`` of a PNG, read from its header without decoding the picture.

    Pillow reads the chunks before the pixel data, where the size is, and stops there. Raises
    ``InvalidMask`` if the bytes do not start like a readable PNG.
    """
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as picture:
            return picture.size
    except _UNREADABLE as error:
        raise InvalidMask(f"the mask is not a readable PNG picture: {error}") from error


class PngMaskCodec:
    """The mask codec that the use cases are handed: the three functions above, as methods."""

    def png_size(self, data: bytes) -> tuple[int, int]:
        """``(width, height)`` from the header (``png_size``)."""
        return png_size(data)

    def decode(self, data: bytes) -> np.ndarray:
        """The pixels of a PNG mask (``decode_mask_png``)."""
        return decode_mask_png(data)

    def encode(self, pixels: np.ndarray) -> bytes:
        """The 1-bit PNG of a mask (``encode_mask_png``)."""
        return encode_mask_png(pixels)

"""Tests for annotator.infrastructure.png_codec: masks as PNG pictures, in both directions.

The iPad uploads each drawing as a PNG, and the database keeps each mask as a 1-bit PNG. The codec
turns the one into True/False pixels (``decode_mask_png``), the pixels into the other
(``encode_mask_png``), and reads a PNG's size without decoding it (``png_size``). None of this
needs a database, so the tests build small arrays and pictures in memory.

They are v1's tests of ``annotator.masks`` with the same names and the same assertions, with two
changes:

* the ``decode_*`` tests are as they were, except that a bad picture raises the domain's
  ``InvalidMask`` (v1 had its own ``InvalidMaskError``);
* v1 wrote masks to files with ``save_mask`` and read them back with ``load_mask``. A mask is now a
  value in the database, so the two file tests become round trips through bytes: ``encode`` then
  ``decode``.

The tests of ``place_mask`` moved with it to the domain (``Mask.place``, in
``test_domain_masks.py``), and those about files on the disk (atomic writes, ``fsync``) have
nothing left to test: a mask is written by the database, inside its transaction.
"""

import io

import numpy as np
import pytest
from PIL import Image

from annotator.application.ports import MaskCodec
from annotator.domain.errors import InvalidMask
from annotator.infrastructure.png_codec import (
    PngMaskCodec,
    decode_mask_png,
    encode_mask_png,
    png_size,
)

from port_support import assert_has_every_method


def png_bytes(picture):
    """The bytes of a PNG file holding a PIL picture, like the ones the iPad uploads."""
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return buffer.getvalue()


def rgba_png(alpha, colour=(255, 255, 255)):
    """A PNG (mode RGBA) with the given alpha values and the same colour everywhere."""
    alpha = np.asarray(alpha, dtype=np.uint8)
    pixels = np.zeros(alpha.shape + (4,), dtype=np.uint8)
    pixels[..., :3] = colour
    pixels[..., 3] = alpha
    return png_bytes(Image.fromarray(pixels))                  # four channels: mode RGBA


def palette_png_with_a_transparent_colour(picture):
    """The bytes of a palette (mode P) PNG whose colour number 0 is transparent (a tRNS chunk)."""
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG", transparency=0)
    return buffer.getvalue()


# Things that are not a PNG, or not a whole one: refused by decode_mask_png and by png_size alike.
NOT_A_PNG = [
    b"",
    b"this is not a picture",
    png_bytes(Image.new("L", (4, 4)))[:30],                         # a PNG cut short
    png_bytes(Image.new("RGB", (4, 4))).replace(b"IHDR", b"IHDX"),   # a damaged header
]


# --------------------------------------------------------------------------- decoding the PNG


def test_decode_uses_the_alpha_channel_when_there_is_one():
    # White everywhere, so luminance would say "all True": only the alpha tells the strokes apart.
    mask = decode_mask_png(rgba_png([[0, 255, 255], [0, 0, 255]]))
    assert mask.dtype == bool
    assert mask.tolist() == [[False, True, True], [False, False, True]]


def test_decode_threshold_is_128_on_the_alpha():
    mask = decode_mask_png(rgba_png([[0, 127, 128, 255]]))
    assert mask.tolist() == [[False, False, True, True]]       # a value >= 128 counts as drawn


def test_decode_uses_luminance_when_there_is_no_alpha():
    grey = np.array([[0, 127, 128, 255]], dtype=np.uint8)
    assert decode_mask_png(png_bytes(Image.fromarray(grey))).tolist() == [
        [False, False, True, True]]
    # RGB: the grey level of a colour is its luminance, so pure red (76) is dark and white is not.
    rgb = np.array([[[255, 0, 0], [255, 255, 255], [0, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    assert decode_mask_png(png_bytes(Image.fromarray(rgb))).tolist() == [
        [False, True, False, True]]


def test_decode_reads_one_bit_pictures():
    bits = np.array([[True, False], [False, True]])
    assert decode_mask_png(png_bytes(Image.fromarray(bits))).tolist() == bits.tolist()


def test_decode_uses_the_alpha_of_grey_and_palette_pictures_too():
    # Grey with alpha (mode LA): white where alpha says so.
    grey_alpha = np.zeros((2, 3, 2), dtype=np.uint8)
    grey_alpha[..., 0] = 255
    grey_alpha[0, 1:, 1] = 255
    assert decode_mask_png(png_bytes(Image.fromarray(grey_alpha))).tolist() == [
        [False, True, True], [False, False, False]]

    # A palette picture whose first colour is transparent (a tRNS chunk): everything else is drawn.
    palette = Image.new("P", (3, 1))
    palette.putpalette([0, 0, 0, 255, 255, 255])
    palette.putdata([0, 1, 1])
    assert decode_mask_png(palette_png_with_a_transparent_colour(palette)).tolist() == [
        [False, True, True]]


@pytest.mark.parametrize("data", NOT_A_PNG)
def test_decode_rejects_what_is_not_a_png(data):
    with pytest.raises(InvalidMask):
        decode_mask_png(data)


def test_decode_rejects_other_picture_formats():
    # The mask is a PNG by contract; a JPEG would only be accepted by accident, so it is refused.
    jpeg = io.BytesIO()
    Image.new("L", (8, 8), 255).save(jpeg, format="JPEG")
    with pytest.raises(InvalidMask):
        decode_mask_png(jpeg.getvalue())


# --------------------------------------------------------------------------- encoding, and back


def test_encode_writes_a_one_bit_png_and_decode_reads_it_back():
    # v1: save_mask_writes_a_one_bit_png_and_load_mask_reads_it_back, with bytes for the file.
    mask = np.zeros((7, 13), dtype=bool)
    mask[1:4, 2:9] = True
    mask[6, 12] = True

    data = encode_mask_png(mask)

    with Image.open(io.BytesIO(data)) as stored:
        assert (stored.format, stored.mode, stored.size) == ("PNG", "1", (13, 7))
        assert np.asarray(stored.convert("L"))[2, 3] == 255      # a drawn pixel is white
        assert np.asarray(stored.convert("L"))[0, 0] == 0
    decoded = decode_mask_png(data)
    assert decoded.dtype == bool and np.array_equal(decoded, mask)


def test_a_mask_survives_being_encoded_and_decoded_at_any_size():
    # v1: a_mask_survives_being_saved_and_loaded_at_any_size.
    generator = np.random.default_rng(7)
    for height, width in [(1, 1), (1, 40), (33, 1), (50, 71)]:
        mask = generator.random((height, width)) < 0.5
        mask[0, 0] = True                                # never empty
        assert np.array_equal(decode_mask_png(encode_mask_png(mask)), mask)


def test_encode_takes_any_view_of_the_pixels():
    # A mask is often a slice of a larger array (Mask.place cuts it out of the covered part), and
    # a slice that skips columns is not one block of memory. The picture is the same.
    larger = np.random.default_rng(3).random((20, 30)) < 0.5
    view = larger[2:15, 1:29:3]
    assert np.array_equal(decode_mask_png(encode_mask_png(view)), view)


# --------------------------------------------------------------------------- the size, from the header


def test_png_size_reads_only_the_header():
    # The width and the height are written at the start of a PNG, before the pixels. png_size reads
    # them there and decodes nothing: a file cut off in the middle of its pixel data still has a
    # size, although it cannot be decoded. That is what lets the server refuse a drawing that is
    # too large before decoding it (a few kilobytes of PNG can decode into gigabytes).
    whole = png_bytes(Image.fromarray(np.ones((7, 13), dtype=bool)))
    cut = whole[:whole.index(b"IDAT") + 6]              # the pixel data has only just begun

    assert png_size(whole) == (13, 7)                   # (width, height)
    assert png_size(cut) == (13, 7)
    with pytest.raises(InvalidMask):
        decode_mask_png(cut)


@pytest.mark.parametrize("data", NOT_A_PNG)
def test_png_size_rejects_what_is_not_a_png(data):
    with pytest.raises(InvalidMask):
        png_size(data)


def test_the_codec_object_answers_with_the_three_functions():
    # PngMaskCodec is what the use cases are handed (the MaskCodec port); it adds nothing of its own.
    codec = PngMaskCodec()
    mask = np.eye(3, 5, dtype=bool)

    data = codec.encode(mask)

    assert data == encode_mask_png(mask)
    assert codec.png_size(data) == (5, 3)
    assert np.array_equal(codec.decode(data), mask)


def test_the_codec_class_has_every_method_of_the_mask_codec_port():
    # The use cases are written against the port, and nothing checks a Protocol while the program runs.
    assert_has_every_method(MaskCodec, PngMaskCodec)

"""Tests for annotator.masks: the Pencil's PNG, where it lands in the image, and how it is kept.

``decode_mask_png`` turns the PNG that the iPad uploads into True/False pixels, ``place_mask``
moves the drawing from display pixels to the pixels of the original image, and ``save_mask`` /
``load_mask`` write and read the 1-bit PNG that is kept for each annotation. None of this needs
a database or a project, so the tests only build small arrays and PNGs in memory (and one folder,
for the file tests). The exception is one test that saves an annotation of the tiny project, to
see that its mask goes onto the disk the way ``save_mask`` makes it go.

The two ``place_mask`` tests that the plan names, clipping to the image and upsampling by the
display scale, are in ``test_annotations.py`` next to the annotation tests. Here are the other
cases: edges, scales that are not whole numbers, and a comparison with a slow pixel-by-pixel
version of the same rule.
"""

import io
import math
import os
import random
import stat
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from annotator import images
from annotator.annotations import current_mask_path
from annotator.images import sync_images
from annotator.labels import create_label
from annotator.masks import InvalidMaskError, decode_mask_png, load_mask, place_mask, save_mask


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


@pytest.mark.parametrize("data", [
    b"",
    b"this is not a picture",
    png_bytes(Image.new("L", (4, 4)))[:30],                   # a PNG cut short
    png_bytes(Image.new("RGB", (4, 4))).replace(b"IHDR", b"IHDX"),   # a damaged header
])
def test_decode_rejects_what_is_not_a_png(data):
    with pytest.raises(InvalidMaskError):
        decode_mask_png(data)


def test_decode_rejects_other_picture_formats():
    # The mask is a PNG by contract; a JPEG would only be accepted by accident, so it is refused.
    jpeg = io.BytesIO()
    Image.new("L", (8, 8), 255).save(jpeg, format="JPEG")
    with pytest.raises(InvalidMaskError):
        decode_mask_png(jpeg.getvalue())


# --------------------------------------------------------------------------- placing the crop


def test_place_mask_trims_to_the_tight_bounds():
    crop = np.zeros((8, 10), dtype=bool)
    crop[2:5, 3:7] = True                       # a 3 x 4 block with empty margins around it
    mask, bbox = place_mask(crop, (100, 50), 1.0, (300, 200))
    assert bbox == (103, 52, 107, 55)           # offset + the block's place in the crop
    assert mask.shape == (3, 4) and mask.all()  # nothing but the block is kept


def test_place_mask_keeps_the_shape_of_the_drawing():
    crop = np.array([[1, 0, 0],
                     [1, 1, 0],
                     [1, 1, 1]], dtype=bool)    # a staircase
    mask, bbox = place_mask(crop, (10, 20), 1.0, (300, 200))
    assert bbox == (10, 20, 13, 23)
    assert mask.tolist() == crop.tolist()


def test_place_mask_clips_on_every_side():
    crop = np.ones((10, 10), dtype=bool)
    # Past the left and top edges (the offset is negative), and past the right and bottom ones.
    mask, bbox = place_mask(crop, (-4, -3), 1.0, (300, 200))
    assert bbox == (0, 0, 6, 7) and mask.shape == (7, 6)
    mask, bbox = place_mask(crop, (293, 196), 1.0, (300, 200))
    assert bbox == (293, 196, 300, 200) and mask.shape == (4, 7)


def test_place_mask_gives_nothing_when_there_is_no_pixel_to_keep():
    ones = np.ones((10, 10), dtype=bool)
    assert place_mask(np.zeros((10, 10), dtype=bool), (5, 5), 1.0, (300, 200)) is None   # blank
    assert place_mask(np.zeros((0, 0), dtype=bool), (5, 5), 1.0, (300, 200)) is None     # no pixels
    assert place_mask(ones, (300, 5), 1.0, (300, 200)) is None      # starts at the right edge
    assert place_mask(ones, (5, 200), 1.0, (300, 200)) is None      # starts at the bottom edge
    assert place_mask(ones, (-10, 5), 1.0, (300, 200)) is None      # ends at the left edge
    assert place_mask(ones, (5, -10), 1.0, (300, 200)) is None      # ends at the top edge
    assert place_mask(ones, (-500, 600), 1.0, (300, 200)) is None   # nowhere near the image


def test_place_mask_with_a_scale_that_is_not_a_whole_number_of_pixels():
    # At scale 0.75 the original is 4/3 times larger than the display: 3 display pixels
    # become 4. Each original pixel takes the display pixel its centre falls in, which
    # makes the middle display pixel the wider one, and the three of them cover x = 4..7.
    crop = np.array([[True, False, True]])
    mask, bbox = place_mask(crop, (3, 0), 0.75, (300, 200))
    assert bbox == (4, 0, 8, 1)
    assert mask.tolist() == [[True, False, False, True]]

    # And at a third, one display pixel becomes three original pixels.
    mask, bbox = place_mask(np.ones((2, 2), dtype=bool), (5, 7), 1 / 3, (300, 200))
    assert bbox == (15, 21, 21, 27)
    assert mask.shape == (6, 6) and mask.all()


def test_place_mask_returns_python_integers_and_its_own_array():
    crop = np.zeros((6, 6), dtype=bool)
    crop[1:3, 1:3] = True
    mask, bbox = place_mask(crop, (10, 10), 1.0, (300, 200))
    assert all(type(value) is int for value in bbox)    # numpy integers do not go into sqlite
    mask[:] = False                                      # changing the result ...
    assert crop.sum() == 4                               # ... leaves the crop that came in alone


def reference_placement(crop, offset, scale, size):
    """The original-size picture that the crop gives, worked out one pixel at a time.

    An original pixel (x, y) has its centre at ((x + 0.5) * scale, (y + 0.5) * scale) on the
    display, and takes the value of the display pixel that contains that point, if the crop
    covers it. That is nearest-neighbour upsampling; this version is slow, and obviously right.
    """
    width, height = size
    picture = np.zeros((height, width), dtype=bool)
    for y in range(height):
        for x in range(width):
            column = math.floor((x + 0.5) * scale) - offset[0]
            row = math.floor((y + 0.5) * scale) - offset[1]
            if 0 <= column < crop.shape[1] and 0 <= row < crop.shape[0]:
                picture[y, x] = crop[row, column]
    return picture


def test_place_mask_matches_a_pixel_by_pixel_version_of_the_rule():
    generator = random.Random(2026)
    size = (37, 29)
    for _ in range(300):
        crop_height, crop_width = generator.randint(1, 9), generator.randint(1, 11)
        crop = np.array([[generator.random() < 0.6 for _ in range(crop_width)]
                         for _ in range(crop_height)])
        offset = (generator.randint(-8, 30), generator.randint(-8, 22))
        scale = generator.choice([1.0, 0.5, 0.25, 0.75, 0.4, 2 / 3, 0.37])

        expected = reference_placement(crop, offset, scale, size)
        placed = place_mask(crop, offset, scale, size)
        if not expected.any():
            assert placed is None
            continue

        mask, (x0, y0, x1, y1) = placed
        picture = np.zeros_like(expected)
        picture[y0:y1, x0:x1] = mask
        assert np.array_equal(picture, expected)
        # The box is tight: the drawing touches all four of its sides.
        assert mask[0].any() and mask[-1].any() and mask[:, 0].any() and mask[:, -1].any()
        assert mask.shape == (y1 - y0, x1 - x0)


@pytest.mark.parametrize("crop, scale", [
    (np.ones(5, dtype=bool), 1.0),               # one-dimensional
    (np.ones((2, 2, 2), dtype=bool), 1.0),       # three-dimensional
    (np.ones((2, 2), dtype=bool), 0.0),          # a picture shrunk to nothing
    (np.ones((2, 2), dtype=bool), -0.5),
    (np.ones((2, 2), dtype=bool), float("nan")),
])
def test_place_mask_refuses_what_makes_no_sense(crop, scale):
    with pytest.raises(ValueError):
        place_mask(crop, (0, 0), scale, (300, 200))


# --------------------------------------------------------------------------- the file


def test_save_mask_writes_a_one_bit_png_and_load_mask_reads_it_back(tmp_path):
    mask = np.zeros((7, 13), dtype=bool)
    mask[1:4, 2:9] = True
    mask[6, 12] = True
    path = tmp_path / "instance_masks" / "1_v1.png"     # the folder does not exist yet

    save_mask(path, mask)

    with Image.open(path) as stored:
        assert (stored.format, stored.mode, stored.size) == ("PNG", "1", (13, 7))
        assert np.asarray(stored.convert("L"))[2, 3] == 255      # a drawn pixel is white
        assert np.asarray(stored.convert("L"))[0, 0] == 0
    loaded = load_mask(path)
    assert loaded.dtype == bool and np.array_equal(loaded, mask)


def test_a_mask_survives_being_saved_and_loaded_at_any_size(tmp_path):
    generator = np.random.default_rng(7)
    for height, width in [(1, 1), (1, 40), (33, 1), (50, 71)]:
        mask = generator.random((height, width)) < 0.5
        mask[0, 0] = True                                # never empty
        save_mask(tmp_path / f"{height}x{width}.png", mask)
        assert np.array_equal(load_mask(tmp_path / f"{height}x{width}.png"), mask)


def test_save_mask_leaves_no_temporary_file_and_no_half_written_file(tmp_path, monkeypatch):
    path = tmp_path / "masks" / "1_v1.png"
    save_mask(path, np.ones((4, 4), dtype=bool))
    assert [item.name for item in path.parent.iterdir()] == ["1_v1.png"]      # no leftovers

    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(images.os, "replace", fail)      # the last step: renaming into place
    other = tmp_path / "masks" / "2_v1.png"
    with pytest.raises(OSError, match="disk full"):
        save_mask(other, np.ones((4, 4), dtype=bool))
    assert [item.name for item in path.parent.iterdir()] == ["1_v1.png"]      # nor a new file


@pytest.fixture
def disk_writes(monkeypatch):
    """What reaches the disk, in order: ``("fsync", "file" | "folder", inode)`` for each
    ``os.fsync`` and ``("replace", name)`` for each ``os.replace``. Both still do their work."""
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(descriptor):
        status = os.fstat(descriptor)
        kind = "folder" if stat.S_ISDIR(status.st_mode) else "file"
        events.append(("fsync", kind, status.st_ino))
        return real_fsync(descriptor)

    def replace(source, target):
        events.append(("replace", Path(target).name))
        return real_replace(source, target)

    monkeypatch.setattr(images.os, "fsync", fsync)
    monkeypatch.setattr(images.os, "replace", replace)
    return events


def test_a_mask_is_on_the_disk_before_it_is_put_in_place_and_so_is_its_name(tmp_path, disk_writes):
    # A mask is the expert's work, and the database row that points to it is committed right after.
    # After a power cut the row must not point to an empty file or to no file: the file is forced
    # onto the disk before it is renamed into place, and the folder (which holds the name) after.
    path = tmp_path / "instance_masks" / "1_v1.png"

    save_mask(path, np.ones((4, 4), dtype=bool))

    assert [event[:2] for event in disk_writes] == [
        ("fsync", "file"), ("replace", "1_v1.png"), ("fsync", "folder")]
    assert disk_writes[0][2] == path.stat().st_ino           # the very file that is in place
    assert disk_writes[2][2] == path.parent.stat().st_ino    # and the folder that it is in
    assert np.array_equal(load_mask(path), np.ones((4, 4), dtype=bool))


def test_the_mask_of_a_saved_annotation_is_forced_onto_the_disk(tiny_project, conn, draw,
                                                                disk_writes):
    sync_images(conn, tiny_project)
    annotation = draw(conn, tiny_project, create_label(conn, "Cárie", "pai"), 50, 50, 90, 90)

    mask_file = current_mask_path(conn, tiny_project, annotation["annotation_id"])
    assert ("fsync", "file", mask_file.stat().st_ino) in disk_writes
    assert ("fsync", "folder", mask_file.parent.stat().st_ino) in disk_writes

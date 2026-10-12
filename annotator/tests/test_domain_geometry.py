"""Tests for annotator.domain.geometry: the box of an annotation, and the picture on the iPad.

``BBox`` is checked on its own: it is never empty, and it can write itself in the two layouts
the program needs (the API's ``[x0, y0, x1, y1]`` and COCO's ``[x, y, width, height]``).
``display_scale`` and ``display_size`` are v1's functions moved into the domain unchanged, so
their tests are v1's too (they came from ``test_images.py``): the limits of the iPad's canvas,
and the rounding that keeps a picture inside them.
"""

import dataclasses

import numpy as np
import pytest

from annotator.domain.geometry import (
    MAX_DISPLAY_PIXELS,
    MAX_DISPLAY_SIDE,
    BBox,
    display_scale,
    display_size,
)

# --------------------------------------------------------------------------- the box


def test_a_bbox_is_never_empty():
    # x1 and y1 are not part of the box, so a box with x1 == x0 has no column at all.
    assert BBox(0, 0, 1, 1).width == 1                        # the smallest box is one pixel
    for x0, y0, x1, y1 in [(5, 0, 5, 9), (5, 0, 4, 9),        # no width, then a negative one
                           (0, 5, 9, 5), (0, 5, 9, 4),        # no height, then a negative one
                           (3, 3, 3, 3)]:
        with pytest.raises(ValueError, match="empty"):
            BBox(x0, y0, x1, y1)


def test_as_coco_is_x_y_width_height():
    box = BBox(50, 50, 90, 90)
    assert box.as_coco() == [50, 50, 40, 40]
    assert box.as_list() == [50, 50, 90, 90]
    # A box that is not square: COCO puts the width before the height, as the API puts x before y.
    assert BBox(10, 20, 13, 27).as_coco() == [10, 20, 3, 7]


def test_a_bbox_knows_its_width_and_height():
    box = BBox(10, 20, 13, 27)
    assert (box.width, box.height) == (3, 7)


def test_a_bbox_is_a_value():
    box = BBox(1, 2, 3, 4)
    assert box == BBox(1, 2, 3, 4) and box != BBox(1, 2, 3, 5)
    assert {box: "ok"}[BBox(1, 2, 3, 4)] == "ok"              # equal boxes are the same key
    with pytest.raises(dataclasses.FrozenInstanceError):
        box.x0 = 0                                            # a box never changes after it is made


def test_a_bbox_holds_plain_whole_numbers():
    # Corners often come out of numpy arrays, and numpy integers do not go into the database.
    box = BBox(np.int64(3), np.int32(4), np.int64(8), np.int64(9))
    assert all(type(value) is int for value in box.as_list())
    assert box == BBox(3, 4, 8, 9)
    with pytest.raises(TypeError):
        BBox(0.5, 0, 3, 3)                                    # a pixel position is a whole number


# --------------------------------------------------------------------------- display size


def test_the_display_limits_are_the_canvas_limits_of_the_ipad():
    assert MAX_DISPLAY_SIDE == 4096
    assert MAX_DISPLAY_PIXELS == 16_000_000


def test_display_scale_caps():
    assert display_scale(300, 200) == 1.0
    assert display_scale(5000, 4000) == pytest.approx(0.8192)
    assert display_scale(5472, 3648) == pytest.approx(
        min(4096 / 5472, (16e6 / (5472 * 3648)) ** 0.5))


@pytest.mark.parametrize("width, height, scale", [
    (4096, 100, 1.0),                  # the long side is exactly at its limit
    (4097, 100, 4096 / 4097),          # one pixel over
    (100, 4097, 4096 / 4097),          # the limit is the same for the height
    (4000, 4000, 1.0),                 # exactly 16 million pixels
    (4001, 4001, 4000 / 4001),         # one pixel more on each side
    (3910, 4099, (16e6 / (3910 * 4099)) ** 0.5),   # nearly square: the pixel limit is stricter
])
def test_display_scale_at_the_limits(width, height, scale):
    assert display_scale(width, height) == pytest.approx(scale)
    assert isinstance(display_scale(width, height), float)


@pytest.mark.parametrize("size, expected", [
    ((300, 200), (300, 200)),          # small pictures keep their size
    ((4096, 100), (4096, 100)),        # the long side is exactly at its limit
    ((4000, 4000), (4000, 4000)),      # exactly 16 million pixels
    ((5000, 4000), (4096, 3276)),      # 4000 * 0.8192 = 3276.8 is rounded down
    ((5472, 3648), (4096, 2730)),      # a 20-megapixel camera picture
    ((4237, 100), (4096, 96)),         # in floating point 4237 * (4096 / 4237) is 4095.99999...
    ((3910, 4099), (3906, 4095)),      # rounding to the nearest would give 16,003,072 pixels
    ((1, 10000), (1, 4096)),           # an image is never less than one pixel wide or high
    ((10000, 1), (4096, 1)),
])
def test_display_size_is_rounded_down(size, expected):
    assert display_size(*size) == expected


def test_the_display_size_never_exceeds_the_limits():
    # Rounding to the nearest pixel would go over 16,000,000 pixels for some nearly square
    # sizes, so this looks at the sizes around the 4000 x 4000 square, where that happens.
    for width in range(3800, 4400, 13):
        for height in range(3800, 4400, 13):
            shown_width, shown_height = display_size(width, height)
            assert max(shown_width, shown_height) <= 4096, (width, height)
            assert shown_width * shown_height <= 16_000_000, (width, height)

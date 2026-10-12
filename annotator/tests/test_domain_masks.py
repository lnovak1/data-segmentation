"""Tests for annotator.domain.masks: where a drawing lands in the image, and the ``Mask`` it makes.

``Mask.place`` is v1's ``place_mask``: the Pencil's crop, drawn on the display, becomes a mask in
the pixels of the original image. These are v1's tests of it, from ``test_masks.py`` (the eight
``place_mask_*`` tests) and ``test_annotations.py`` (the two that the plan names, clipping to
the image and upsampling by the display scale), rewritten for the new object: the result is a
``Mask`` with ``.pixels`` and ``.bbox`` where v1 returned a tuple, and a drawing with no pixel
left raises ``EmptyMask`` where v1 returned ``None``.

None of this needs a database, a file or a PNG: the tests only build small arrays. (Reading a PNG
and writing one is the job of infrastructure's mask codec, which has its own tests.)
"""

import math
import random

import numpy as np
import pytest

from annotator.domain.errors import EmptyMask
from annotator.domain.geometry import BBox
from annotator.domain.masks import Mask


def rectangle(rows, columns):
    """A mask of ``rows`` x ``columns`` pixels that is set everywhere."""
    return np.ones((rows, columns), dtype=bool)


# --------------------------------------------------------------------------- placing the crop


def test_place_mask_trims_to_the_tight_bounds():
    crop = np.zeros((8, 10), dtype=bool)
    crop[2:5, 3:7] = True                           # a 3 x 4 block with empty margins around it
    mask = Mask.place(crop, (100, 50), 1.0, (300, 200))
    assert mask.bbox == BBox(103, 52, 107, 55)      # offset + the block's place in the crop
    assert mask.bbox.as_list() == [103, 52, 107, 55]
    assert mask.pixels.shape == (3, 4) and mask.pixels.all()   # nothing but the block is kept


def test_place_mask_keeps_the_shape_of_the_drawing():
    crop = np.array([[1, 0, 0],
                     [1, 1, 0],
                     [1, 1, 1]], dtype=bool)        # a staircase
    mask = Mask.place(crop, (10, 20), 1.0, (300, 200))
    assert mask.bbox == BBox(10, 20, 13, 23)
    assert mask.pixels.tolist() == crop.tolist()


def test_place_mask_clips_on_every_side():
    crop = np.ones((10, 10), dtype=bool)
    # Past the left and top edges (the offset is negative), and past the right and bottom ones.
    mask = Mask.place(crop, (-4, -3), 1.0, (300, 200))
    assert mask.bbox == BBox(0, 0, 6, 7) and mask.pixels.shape == (7, 6)
    mask = Mask.place(crop, (293, 196), 1.0, (300, 200))
    assert mask.bbox == BBox(293, 196, 300, 200) and mask.pixels.shape == (4, 7)


def test_place_mask_gives_nothing_when_there_is_no_pixel_to_keep():
    # v1 returned None here; the new Mask.place says so with EmptyMask, which the API turns into
    # the answer "empty_mask".
    ones = np.ones((10, 10), dtype=bool)
    for crop, offset in [
        (np.zeros((10, 10), dtype=bool), (5, 5)),   # blank
        (np.zeros((0, 0), dtype=bool), (5, 5)),     # no pixels
        (ones, (300, 5)),                           # starts at the right edge
        (ones, (5, 200)),                           # starts at the bottom edge
        (ones, (-10, 5)),                           # ends at the left edge
        (ones, (5, -10)),                           # ends at the top edge
        (ones, (-500, 600)),                        # nowhere near the image
    ]:
        with pytest.raises(EmptyMask):
            Mask.place(crop, offset, 1.0, (300, 200))


def test_place_mask_with_a_scale_that_is_not_a_whole_number_of_pixels():
    # At scale 0.75 the original is 4/3 times larger than the display: 3 display pixels
    # become 4. Each original pixel takes the display pixel its centre falls in, which
    # makes the middle display pixel the wider one, and the three of them cover x = 4..7.
    crop = np.array([[True, False, True]])
    mask = Mask.place(crop, (3, 0), 0.75, (300, 200))
    assert mask.bbox == BBox(4, 0, 8, 1)
    assert mask.pixels.tolist() == [[True, False, False, True]]

    # And at a third, one display pixel becomes three original pixels.
    mask = Mask.place(np.ones((2, 2), dtype=bool), (5, 7), 1 / 3, (300, 200))
    assert mask.bbox == BBox(15, 21, 21, 27)
    assert mask.pixels.shape == (6, 6) and mask.pixels.all()


def test_place_mask_returns_python_integers_and_its_own_array():
    crop = np.zeros((6, 6), dtype=bool)
    crop[1:3, 1:3] = True
    mask = Mask.place(crop, (10, 10), 1.0, (300, 200))
    # numpy integers do not go into the database
    assert all(type(value) is int for value in mask.bbox.as_list())
    mask.pixels[:] = False                      # changing the result ...
    assert crop.sum() == 4                      # ... leaves the crop that came in alone
    assert mask.pixels.flags.owndata            # and it is an array of its own, not a view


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
        if not expected.any():
            with pytest.raises(EmptyMask):
                Mask.place(crop, offset, scale, size)
            continue

        placed = Mask.place(crop, offset, scale, size)
        x0, y0, x1, y1 = placed.bbox.as_list()
        picture = np.zeros_like(expected)
        picture[y0:y1, x0:x1] = placed.pixels
        assert np.array_equal(picture, expected)
        assert np.array_equal(placed.to_full(size), expected)   # and so does to_full
        # The box is tight: the drawing touches all four of its sides.
        mask = placed.pixels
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
        Mask.place(crop, (0, 0), scale, (300, 200))


def test_place_mask_clips_to_image():
    # The plan's test: 10 x 10 pixels at (295, 5) stick out of a 300 x 200 image on the right.
    mask = Mask.place(rectangle(10, 10), (295, 5), 1.0, (300, 200))
    assert mask.bbox == BBox(295, 5, 300, 15)
    assert mask.pixels.shape == (10, 5) and mask.pixels.sum() == 50


def test_place_mask_upsamples_display_scale():
    # The plan's test: shown at half size, every display pixel is 2 x 2 pixels of the image.
    mask = Mask.place(rectangle(4, 4), (10, 10), 0.5, (300, 200))
    assert mask.bbox == BBox(20, 20, 28, 28)
    assert mask.pixels.shape == (8, 8) and mask.pixels.sum() == 64


# --------------------------------------------------------------------------- the mask itself


def test_to_full_puts_the_mask_back_in_its_place():
    staircase = np.array([[1, 0, 0],
                          [1, 1, 0],
                          [1, 1, 1]], dtype=bool)
    mask = Mask(staircase, BBox(10, 20, 13, 23))

    full = mask.to_full((30, 40))
    assert full.shape == (40, 30) and full.dtype == bool      # (height, width): rows first
    assert full.sum() == 6                                    # nothing but the drawing is set
    assert np.array_equal(full[20:23, 10:13], staircase)      # and it sits where the box says
    assert not full[:20].any() and not full[23:].any()
    assert not full[:, :10].any() and not full[:, 13:].any()
    # A box that reaches the last row and column fits exactly.
    assert Mask(rectangle(2, 2), BBox(28, 38, 30, 40)).to_full((30, 40))[38:, 28:].all()


def test_to_full_refuses_a_box_that_is_not_inside_the_image():
    mask = Mask(rectangle(3, 4), BBox(10, 20, 14, 23))
    with pytest.raises(ValueError, match="does not fit"):
        mask.to_full((12, 40))           # the image is narrower than the box's right edge
    with pytest.raises(ValueError, match="does not fit"):
        mask.to_full((30, 22))           # and shorter than its bottom edge
    with pytest.raises(ValueError, match="does not fit"):
        Mask(rectangle(2, 2), BBox(-1, 0, 1, 2)).to_full((30, 40))   # nor start before the image
    with pytest.raises(ValueError, match="does not fit"):
        Mask(rectangle(2, 2), BBox(0, -1, 2, 1)).to_full((30, 40))   # or above it


def test_a_mask_knows_its_area():
    staircase = np.array([[1, 0, 0],
                          [1, 1, 0],
                          [1, 1, 1]], dtype=bool)
    mask = Mask(staircase, BBox(10, 20, 13, 23))
    assert mask.area == 6 and type(mask.area) is int          # the pixels drawn, not the box's size
    assert Mask(rectangle(4, 5), BBox(0, 0, 5, 4)).area == 20


def test_a_mask_is_a_boolean_array_exactly_the_size_of_its_box():
    box = BBox(10, 20, 14, 23)                                # 4 wide, 3 high
    Mask(rectangle(3, 4), box)                                # rows first: this one is right
    with pytest.raises(ValueError, match="3 rows by 4 columns"):
        Mask(rectangle(4, 3), box)                            # width and height swapped
    with pytest.raises(ValueError, match="rows by"):
        Mask(np.ones(12, dtype=bool), box)                    # one dimension is not a grid
    with pytest.raises(ValueError, match="booleans"):
        Mask(np.ones((3, 4), dtype=np.uint8), box)            # 0 and 1 are not False and True
    with pytest.raises(ValueError, match="booleans"):
        Mask([[True] * 4] * 3, box)                           # a list of lists is not an array


def test_masks_are_compared_by_identity_not_by_their_pixels():
    # eq=False: == on arrays gives an array, not a True or False, which a dataclass cannot use.
    mask = Mask(rectangle(2, 2), BBox(0, 0, 2, 2))
    same_pixels = Mask(rectangle(2, 2), BBox(0, 0, 2, 2))
    assert mask == mask and mask != same_pixels

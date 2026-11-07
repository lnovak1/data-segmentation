"""Train-only augmentation (spec §5.7, D09)."""

import numpy as np

from segstudy.data.augment import augment
from segstudy.data.coco import IGNORE


def _sample(seed: int = 0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    lab = rng.choice(np.array([0, 1, IGNORE], np.uint8), (64, 64))
    return img, lab


def test_augment_keeps_label_values_shape_and_dtype():
    img, lab = _sample()
    for k in range(200):
        a, b = augment(np.random.default_rng(k), img, lab)
        assert a.shape == img.shape and b.shape == lab.shape and a.dtype == b.dtype == np.uint8
        assert set(np.unique(b)) <= {0, 1, IGNORE}


def test_augment_is_a_function_of_its_generator():
    img, lab = _sample()
    a1, b1 = augment(np.random.default_rng(5), img, lab)
    a2, b2 = augment(np.random.default_rng(5), img, lab)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
    a3, _ = augment(np.random.default_rng(6), img, lab)
    assert not np.array_equal(a1, a3)


def test_shrinking_pads_with_ignore():
    img, lab = np.full((64, 64, 3), 200, np.uint8), np.ones((64, 64), np.uint8)
    seen_pad = False
    for k in range(100):
        _, b = augment(np.random.default_rng(k), img, lab)
        seen_pad |= bool((b == IGNORE).any())
        assert set(np.unique(b)) <= {1, IGNORE}  # new pixels are ignore, never background
    assert seen_pad


def test_inputs_are_not_modified():
    img, lab = _sample(1)
    img0, lab0 = img.copy(), lab.copy()
    augment(np.random.default_rng(0), img, lab)
    assert np.array_equal(img, img0) and np.array_equal(lab, lab0)

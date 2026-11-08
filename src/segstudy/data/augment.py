"""Train-only augmentation (spec §5.7; D09). Validation and test images are never augmented.

Applied to one cached S×S image and its label, with draws in this fixed order from the sample's own
generator (so a sample's augmentation depends only on its key, D23):

1. horizontal flip with probability 0.5;
2. scale s ~ U[0.75, 1.25] of the canvas (image bilinear, label nearest), then a random S×S crop if the
   result is larger, or a random placement on an S×S canvas if smaller — new pixels are image 0 and label
   255 (ignore), never background;
3. brightness b ~ U[−0.2, 0.2] and contrast c ~ U[0.8, 1.2] on the image only:
   x ← clip((x − 127.5) · c + 127.5 + 255 · b, 0, 255).

These are the standard photometric and geometric jitters for natural images; the CariesXrays pilot's
rotation and gamma are not used.
"""

from __future__ import annotations

import cv2
import numpy as np

from segstudy.data.coco import IGNORE

SCALE_RANGE = (0.75, 1.25)
BRIGHTNESS, CONTRAST = 0.2, 0.2


def augment(rng: np.random.Generator, img: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(image, label)`` augmented with ``rng``; the inputs are not modified."""
    size = label.shape[0]
    if rng.random() < 0.5:
        img, label = img[:, ::-1], label[:, ::-1]
    n = max(1, round(size * rng.uniform(*SCALE_RANGE)))
    big = cv2.resize(np.ascontiguousarray(img), (n, n), interpolation=cv2.INTER_LINEAR)
    big_label = cv2.resize(np.ascontiguousarray(label), (n, n), interpolation=cv2.INTER_NEAREST)
    if n >= size:
        y0, x0 = (int(rng.integers(0, n - size + 1)) for _ in range(2))
        out, out_label = big[y0 : y0 + size, x0 : x0 + size], big_label[y0 : y0 + size, x0 : x0 + size]
    else:
        y0, x0 = (int(rng.integers(0, size - n + 1)) for _ in range(2))
        out = np.zeros((size, size, 3), np.uint8)
        out_label = np.full((size, size), IGNORE, np.uint8)
        out[y0 : y0 + n, x0 : x0 + n], out_label[y0 : y0 + n, x0 : x0 + n] = big, big_label
    b = rng.uniform(-BRIGHTNESS, BRIGHTNESS)
    c = rng.uniform(1 - CONTRAST, 1 + CONTRAST)
    adjusted = (out.astype(np.float32) - 127.5) * c + 127.5 + 255.0 * b
    return np.clip(adjusted, 0, 255).astype(np.uint8), np.ascontiguousarray(out_label)

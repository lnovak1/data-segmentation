"""Signals for finding near-duplicate images before folds are cut (spec §5.3, D08).

Two images are *linked* if either signal says they are the same picture or the same scene:

* **Perceptual hash (pHash).** The image is reduced to a 32×32 grey thumbnail (ITU-R 601 luma, Lanczos
  resampling), transformed with an orthonormal 2-D DCT-II, and the top-left 8×8 block of low frequencies is
  compared with its own median: 64 bits, most significant first in row-major order. Resizing, recompression
  and light cropping change few bits, so a Hamming distance ≤ ``phash_max_distance`` (8) marks a copy.
* **Encoder features.** The L2-normalised, globally pooled ``layer4`` features of the ImageNet ResNet18
  (:func:`segstudy.model.encoder_features`). A cosine ≥ ``feature_min_cosine`` (0.95) marks shots of the same
  scene that pHash misses, such as burst photos.

``phash_links`` and ``cosine_links`` compare every pair, in row chunks so memory stays bounded; they return
index pairs ``(i, j)`` (with ``i < j`` within one set), which the manifest turns into image-id links.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.fft import dctn

_HASH_SIDE, _LOW = 32, 8


def phash(rgb: np.ndarray) -> int:
    """64-bit perceptual hash of an H×W×3 uint8 image (see the module docstring for the exact recipe)."""
    grey = Image.fromarray(rgb).convert("L").resize((_HASH_SIDE, _HASH_SIDE), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(grey, np.float64), norm="ortho")[:_LOW, :_LOW]
    bits = (low > np.median(low)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _pairs(block: np.ndarray, row0: int, self_mode: bool, col0: int = 0) -> np.ndarray:
    i, j = np.nonzero(block)
    i, j = i + row0, j + col0
    if self_mode:
        keep = j > i
        i, j = i[keep], j[keep]
    return np.stack([i, j], axis=1).astype(np.int64)


def phash_links(a: np.ndarray, b: np.ndarray | None, max_distance: int, chunk: int = 2048) -> np.ndarray:
    """K×2 index pairs whose hashes differ in at most ``max_distance`` bits (``b=None``: pairs i < j within ``a``)."""
    a = np.asarray(a, np.uint64)
    other, self_mode = (a, True) if b is None else (np.asarray(b, np.uint64), False)
    out = [np.empty((0, 2), np.int64)]
    for s in range(0, len(a), chunk):
        col0 = s if self_mode else 0
        dist = np.bitwise_count(a[s : s + chunk, None] ^ other[None, col0:])
        out.append(_pairs(dist <= max_distance, s, self_mode, col0))
    return np.concatenate(out)


def cosine_links(fa: np.ndarray, fb: np.ndarray | None, min_cosine: float, chunk: int = 4096) -> np.ndarray:
    """K×2 index pairs of L2-normalised rows with cosine ≥ ``min_cosine`` (``fb=None``: pairs i < j within ``fa``)."""
    fa = np.asarray(fa, np.float32)
    other, self_mode = (fa, True) if fb is None else (np.asarray(fb, np.float32), False)
    out = [np.empty((0, 2), np.int64)]
    for s in range(0, len(fa), chunk):
        col0 = s if self_mode else 0
        sims = fa[s : s + chunk] @ other[col0:].T
        out.append(_pairs(sims >= min_cosine, s, self_mode, col0))
    return np.concatenate(out)

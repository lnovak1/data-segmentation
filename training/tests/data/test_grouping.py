"""Tests for proposing same-patient candidate pairs (dentseg.data.grouping)."""
import csv

import cv2
import numpy as np

from dentseg.data.grouping import build_candidates, compute_phashes, knn_pairs, orb_inliers, phash_pairs


def textured(seed: int) -> np.ndarray:
    """1280×640 canvas with 300 random filled rectangles and circles: plenty of ORB corners."""
    rng = np.random.default_rng(seed)
    img = np.full((640, 1280), 128, dtype=np.uint8)
    for _ in range(300):
        color = int(rng.integers(0, 256))
        x, y = int(rng.integers(0, 1280)), int(rng.integers(0, 640))
        if rng.random() < 0.5:
            w, h = int(rng.integers(10, 80)), int(rng.integers(10, 80))
            cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(5, 40)), color, -1)
    return img


def test_knn_pairs_unique_without_self():
    emb = np.eye(5, dtype=np.float32)
    emb[1] = emb[0]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    pairs = knn_pairs(emb, k=2)
    assert all(i < j for i, j, _ in pairs) and len({(i, j) for i, j, _ in pairs}) == len(pairs)
    assert (0, 1) in {(i, j) for i, j, _ in pairs}


def test_phash_identical_images_distance_zero(extracted):
    h = compute_phashes([extracted / "images/000001.png", extracted / "images/000006.png"])
    assert phash_pairs(h, max_distance=0) == [(0, 1, 0)]


def test_orb_inliers_shifted_copy_vs_unrelated():
    base = textured(1)
    shifted = np.clip(np.roll(base, 7, axis=1).astype(int) + 10, 0, 255).astype(np.uint8)
    assert orb_inliers(base, shifted) >= 50
    assert orb_inliers(base, textured(2)) < 15


def test_build_candidates_ranks_duplicate_first(extracted):
    csv_path = build_candidates(extracted, k=3, device="cpu", pretrained=False)
    first = next(csv.DictReader(csv_path.open()))
    assert (first["a"], first["b"]) == ("000001", "000006")

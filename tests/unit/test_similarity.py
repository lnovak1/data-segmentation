"""Near-duplicate signals (spec §5.3, D08): perceptual hash, encoder features, chunked link search."""

import jax
import numpy as np
import pytest
from fixtures.tiny_coco import make_tiny_coco

from segstudy.data.coco import load_rgb
from segstudy.data.similarity import cosine_links, flickr_links, phash, phash_links
from segstudy.model import encoder_features, init_variables


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_coco(tmp_path_factory.mktemp("coco"))


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def brute_force_pairs(h: np.ndarray, max_distance: int) -> list[tuple[int, int]]:
    return [
        (i, j) for i in range(len(h)) for j in range(i + 1, len(h)) if _hamming(int(h[i]), int(h[j])) <= max_distance
    ]


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_phash_is_a_64_bit_int_and_deterministic(tiny):
    img = load_rgb(tiny.path_of(tiny.train_ids[0]))
    h = phash(img)
    assert isinstance(h, int) and 0 <= h < 2**64 and h == phash(img.copy())


def test_resized_recompressed_copy_is_within_8_bits(tiny):
    for a, b in tiny.near_duplicates:
        assert _hamming(phash(load_rgb(tiny.path_of(a))), phash(load_rgb(tiny.path_of(b)))) <= 8


def test_unrelated_noise_images_are_far():
    rng = np.random.default_rng(0)
    x, y = (rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(2))
    assert _hamming(phash(x), phash(y)) > 20


def test_phash_links_chunked_equal_brute_force():
    h = np.random.default_rng(1).integers(0, 2**63, 300, dtype=np.uint64)
    h[7] = h[3]
    got = phash_links(h, None, 8, chunk=64)
    want = brute_force_pairs(h, 8)
    assert got.dtype == np.int64 and sorted(map(tuple, got.tolist())) == want and (3, 7) in want


def test_phash_links_across_two_sets():
    a = np.array([0, 2**40], dtype=np.uint64)
    b = np.array([1, 3, 2**40 + 1, 2**63 + 2**62 + 1], dtype=np.uint64)  # last: 3 bits from 0, 4 from 2**40
    assert sorted(map(tuple, phash_links(a, b, 1, chunk=1).tolist())) == [(0, 0), (1, 2)]


def test_cosine_links_self_and_cross():
    f = l2_normalise(np.random.default_rng(2).normal(size=(50, 512)).astype(np.float32))
    assert (0, 0) in set(map(tuple, cosine_links(f[:1], f, 0.95).tolist()))
    assert len(cosine_links(f, None, 0.95)) == 0  # random directions in 512-d are far from parallel
    g = f.copy()
    g[9] = f[4]
    assert sorted(map(tuple, cosine_links(g, None, 0.95, chunk=7).tolist())) == [(4, 9)]


def test_flickr_links_need_close_ids_and_similar_features():
    f = l2_normalise(np.random.default_rng(4).normal(size=(5, 64)).astype(np.float32))
    f[1] = f[4] = f[0]
    ids = np.array([100, 150, 10**7, 10**7 + 50, 10**9])
    # 0-1: uploaded together and alike; 2-3: uploaded together, unlike; 0-4: alike, uploaded far apart
    assert sorted(map(tuple, flickr_links(ids, f, None, None, max_gap=1000, min_cosine=0.85).tolist())) == [(0, 1)]


def test_flickr_links_across_two_sets_skip_unknown_ids():
    f = l2_normalise(np.ones((2, 8), np.float32))
    got = flickr_links(np.array([100, -1]), f, np.array([120, 5000]), f, max_gap=1000, min_cosine=0.85)
    assert sorted(map(tuple, got.tolist())) == [(0, 0)]  # -1: no Flickr id, never linked


def test_flickr_links_equal_brute_force():
    rng = np.random.default_rng(5)
    ids = rng.integers(0, 50_000, 300)
    f = l2_normalise(rng.normal(size=(300, 4)).astype(np.float32))  # 4-d: many pairs above any threshold
    want = [
        (i, j)
        for i in range(300)
        for j in range(i + 1, 300)
        if abs(int(ids[i]) - int(ids[j])) <= 400 and float(f[i] @ f[j]) >= 0.5
    ]
    got = flickr_links(ids, f, None, None, max_gap=400, min_cosine=0.5)
    assert got.dtype == np.int64 and sorted(map(tuple, got.tolist())) == want and len(want) > 10


def test_encoder_features_shape_and_norm():
    v = init_variables(jax.random.key(0), (256, 256))
    images = np.random.default_rng(3).integers(0, 256, (3, 256, 256, 3), dtype=np.uint8)
    out = encoder_features(v, images, batch_size=2)
    assert out.shape == (3, 512) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(out[:1], encoder_features(v, images[:1], batch_size=2), atol=1e-5)

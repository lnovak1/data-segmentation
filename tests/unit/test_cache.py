"""The preprocessed cache: resize/pad with ignore padding, bound to one manifest (spec §5.5 row 9, §5.7)."""

import dataclasses
import shutil

import numpy as np
import pytest
from PIL import Image

from segstudy.data.cache import Cache, CacheError, build_cache, resize_pad
from segstudy.data.coco import IGNORE, person_label
from segstudy.hashing import sha256_file


def test_resize_pad_shapes_and_ignore_padding():
    img, lab = resize_pad(np.full((60, 80, 3), 9, np.uint8), np.ones((60, 80), np.uint8), 64)
    assert img.shape == (64, 64, 3) and lab.shape == (64, 64) and img.dtype == lab.dtype == np.uint8
    assert (lab[48:] == IGNORE).all() and (lab[:48] == 1).all() and (img[48:] == 0).all() and (img[:48] == 9).all()


def test_resize_pad_enlarges_small_images_and_keeps_portrait_padding_right():
    img, lab = resize_pad(np.full((40, 30, 3), 5, np.uint8), np.zeros((40, 30), np.uint8), 64)
    assert (lab[:, :48] == 0).all() and (lab[:, 48:] == IGNORE).all() and (img[:, :48] == 5).all()


def test_cache_holds_resized_labels_in_manifest_order(tiny_cache, tiny_dataset):
    manifest, _, _, indexes, _ = tiny_dataset
    assert tiny_cache.order["pool"] == list(manifest.pool) and tiny_cache.order["test"] == list(manifest.test)
    assert tiny_cache.images["pool"].shape == (len(manifest.pool), 64, 64, 3)
    assert tiny_cache.labels["test"].shape == (len(manifest.test), 64, 64)
    image_id = manifest.pool[3]
    row = tiny_cache.rows("pool", [image_id])[0]
    want = resize_pad(
        np.zeros((*person_label(indexes["train2017"], image_id).shape, 3), np.uint8),
        person_label(indexes["train2017"], image_id),
        64,
    )[1]
    np.testing.assert_array_equal(tiny_cache.labels["pool"][row], want)


def test_rows_refuse_ids_of_another_split(tiny_cache, tiny_manifest):
    with pytest.raises(CacheError, match=tiny_manifest.test[0]):
        tiny_cache.rows("pool", [tiny_manifest.test[0]])


def test_build_cache_refuses_hash_mismatch(tiny_dataset, tmp_path):
    manifest, sha, _, indexes, images_dir = tiny_dataset
    victim = manifest.pool[0]
    bad = dataclasses.replace(manifest, sha256={**manifest.sha256, victim: "0" * 64})
    with pytest.raises(CacheError, match=victim):
        build_cache(bad, sha, indexes, images_dir, tmp_path / "c", 64)


def test_build_cache_refuses_size_mismatch(tiny_dataset, tmp_path):  # Review Focus 2
    manifest, sha, _, indexes, images_dir = tiny_dataset
    copy = tmp_path / "images"
    shutil.copytree(images_dir, copy)
    victim = manifest.pool[1]
    path = copy / "train2017" / f"{victim}.jpg"
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(path)
    fixed = dataclasses.replace(manifest, sha256={**manifest.sha256, victim: sha256_file(path)})
    with pytest.raises(CacheError, match=victim):
        build_cache(fixed, sha, indexes, copy, tmp_path / "c", 64)


def test_cache_refuses_other_manifest(tiny_cache):
    with pytest.raises(CacheError, match="manifest"):
        Cache.open(tiny_cache.path, "f" * 64)


def test_cache_json_records_array_hashes(tiny_cache):
    for name, digest in tiny_cache.meta["sha256"].items():
        assert sha256_file(tiny_cache.path / name) == digest
    assert set(tiny_cache.meta["sha256"]) == {
        "images_pool.npy",
        "labels_pool.npy",
        "images_test.npy",
        "labels_test.npy",
    }

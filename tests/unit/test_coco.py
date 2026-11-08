"""COCO 2017 as binary person segmentation (spec §5.1, D04)."""

import numpy as np
import pytest
from fixtures.tiny_coco import make_tiny_coco

from segstudy.data.coco import (
    IGNORE,
    CocoError,
    CocoIndex,
    download_images,
    fetch_annotations,
    flickr_photo_id,
    load_rgb,
    person_fraction,
    person_label,
)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_coco(tmp_path_factory.mktemp("coco"))


@pytest.fixture(scope="module")
def train_index(tiny):
    return CocoIndex.from_json(tiny.train_json, "train2017")


def test_index_reads_images_with_twelve_digit_ids(tiny, train_index):
    assert set(train_index.images) == set(tiny.train_ids)
    im = train_index.images[tiny.train_ids[0]]
    assert len(im.id) == 12 and im.split == "train2017" and im.file_name == f"{im.id}.jpg"
    assert im.coco_url.startswith("file://") and (im.width, im.height) == (80, 60)


def test_flickr_photo_id_is_the_number_before_the_secret():
    assert flickr_photo_id("http://farm4.staticflickr.com/3153/2970773875_164f0c0b83_z.jpg") == 2970773875
    assert flickr_photo_id("") is None and flickr_photo_id(None) is None
    assert flickr_photo_id("http://example.com/photo.jpg") is None


def test_index_reads_each_image_flickr_id(tiny, train_index):
    first = tiny.train_ids[0]
    assert train_index.images[first].flickr_id == int(first) * 10**8
    assert train_index.images[tiny.special_ids["no_annotations"]].flickr_id is None  # entry without flickr_url


def test_only_person_annotations_are_kept(tiny, train_index):
    assert all(a["category_id"] == 1 for i in tiny.train_ids for a in train_index.person_annotations(i))
    assert train_index.person_annotations(tiny.train_ids[0]) == []  # bicycle only


def test_person_label_values_and_crowd(tiny, train_index):
    crowd_id = tiny.special_ids["crowd"]
    lab = person_label(train_index, crowd_id)
    im = train_index.images[crowd_id]
    assert lab.dtype == np.uint8 and lab.shape == (im.height, im.width)
    assert set(np.unique(lab)) == {0, 1, IGNORE} and IGNORE == 255


def test_non_crowd_person_overrides_crowd(tiny, train_index):
    crowd_id = tiny.special_ids["crowd"]
    lab = person_label(train_index, crowd_id)
    # the first person box starts at (4, 6); the crowd rectangle covers (2..w/2, 2..h/2)
    assert lab[8, 6] == 1 and lab[3, 3] == IGNORE


def test_image_without_annotations_is_all_background(tiny, train_index):
    lab = person_label(train_index, tiny.special_ids["no_annotations"])
    assert not lab.any() and person_fraction(lab) == 0.0


def test_person_fraction_counts_only_person_pixels():
    lab = np.zeros((10, 10), np.uint8)
    lab[:2] = 1
    lab[2:5] = IGNORE
    assert person_fraction(lab) == pytest.approx(0.2)


def test_load_rgb_grayscale_cmyk_and_exif(tiny, train_index):
    for kind in ("grayscale", "cmyk", "exif6"):
        image_id = tiny.special_ids[kind]
        img = load_rgb(tiny.path_of(image_id))
        im = train_index.images[image_id]
        assert img.shape == (im.height, im.width, 3) and img.dtype == np.uint8, kind


def test_download_images_hashes_skips_and_refuses(tiny, train_index, tmp_path):
    images = [train_index.images[i] for i in tiny.train_ids[:5]]
    shas = download_images(images, tmp_path / "a", workers=2)
    assert set(shas) == {im.id for im in images} and all(len(s) == 64 for s in shas.values())
    assert (tmp_path / "a" / "train2017" / images[0].file_name).exists()
    assert download_images(images, tmp_path / "a", expected_sha256=shas) == shas  # present and verified: skipped
    with pytest.raises(CocoError, match=images[0].id):
        download_images(images[:1], tmp_path / "b", expected_sha256={images[0].id: "0" * 64})


def test_fetch_annotations_returns_zip_hash(tiny, tmp_path):
    folder, sha = fetch_annotations(tmp_path, url=tiny.annotations_url)
    assert (folder / "instances_train2017.json").exists() and (folder / "instances_val2017.json").exists()
    assert len(sha) == 64
    assert fetch_annotations(tmp_path, url="file:///does/not/exist.zip") == (folder, sha)  # reuses the zip


def _image_entry(tiny, train_index, k=0):
    return train_index.images[tiny.train_ids[k]]


def test_truncated_local_file_is_downloaded_again(tiny, train_index, tmp_path):  # review I3
    im = _image_entry(tiny, train_index)
    good = download_images([im], tmp_path)[im.id]
    target = tmp_path / im.split / im.file_name
    target.write_bytes(target.read_bytes()[: target.stat().st_size // 2])  # a connection that dropped mid-file
    assert download_images([im], tmp_path)[im.id] == good


def test_truncated_or_wrong_size_source_is_refused_naming_the_image(tiny, train_index, tmp_path):  # review I3
    import dataclasses

    im = _image_entry(tiny, train_index, 1)
    src = tmp_path / "src.jpg"
    data = tiny.path_of(im.id).read_bytes()
    src.write_bytes(data[: len(data) // 2])
    truncated = dataclasses.replace(im, coco_url=src.as_uri())
    with pytest.raises(CocoError, match=im.id):
        download_images([truncated], tmp_path / "a")
    wrong_size = dataclasses.replace(im, width=im.width + 7)
    with pytest.raises(CocoError, match=im.id):
        download_images([wrong_size], tmp_path / "b")

import json

import numpy as np
import pytest
from PIL import Image

from prep import PrepError, check_group_disjoint, crop_offsets, prepare_image, run_prep, transform_box

BOX = {"box_id": "000001_b00", "xmin": 1000, "ymin": 500, "xmax": 1100, "ymax": 600}


@pytest.fixture
def synthetic_src(tmp_path):
    """A Stage A-shaped folder: 3 grey 2440x1280 PNGs (one without boxes), boxes, groups and splits."""
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for image_id in ("000001", "000002", "000003"):
        Image.fromarray(rng.integers(0, 256, (1280, 2440), dtype=np.uint8)).save(src / "images" / f"{image_id}.png")
    boxes = {"000001": [BOX], "000002": [{**BOX, "box_id": "000002_b00"}], "000003": []}
    (src / "boxes.json").write_text(json.dumps(boxes))
    (src / "groups.json").write_text(json.dumps({"000001": "g1", "000002": "g2", "000003": "g3"}))
    (src / "splits.json").write_text(json.dumps({"train": ["000001"], "val": ["000002"], "test": ["000003"],
                                                 "test_expert_priority": ["000003"]}))
    return src


def corrupt_one_box_to_cross_the_edge(src):
    boxes = json.loads((src / "boxes.json").read_text())
    boxes["000001"][0]["xmin"] = 100
    (src / "boxes.json").write_text(json.dumps(boxes))


def test_offsets():
    assert crop_offsets(2440, 1280) == (260, 0) and crop_offsets(2648, 1304) == (364, 12) and crop_offsets(1932, 1280) == (6, 0)
    with pytest.raises(PrepError, match="1900x1280"):
        crop_offsets(1900, 1280)


def test_box_outward_rounding():
    b = transform_box({"box_id": "000415_b00", "xmin": 1753, "ymin": 508, "xmax": 1825, "ymax": 628}, 260, 0)
    assert (b["xmin"], b["ymin"], b["xmax"], b["ymax"]) == (895, 304, 939, 377) and b["box_id"] == "000415_b00"


def test_box_crossing_crop_edge_raises():
    with pytest.raises(PrepError, match="000001_b00"):
        transform_box({"box_id": "000001_b00", "xmin": 100, "ymin": 10, "xmax": 150, "ymax": 60}, 260, 0)


def test_prepare_image_shape_and_dtype():
    out = prepare_image(np.full((1280, 2440), 7, np.uint8))
    assert out.shape == (768, 1152) and out.dtype == np.uint8 and out.max() == 7


def test_group_leak_raises():
    with pytest.raises(PrepError, match="g1"):
        check_group_disjoint({"train": ["a"], "val": ["b"], "test": []}, {"a": "g1", "b": "g1"})


def test_run_prep_on_synthetic_src(synthetic_src, tmp_path):
    report = run_prep(synthetic_src, tmp_path / "out")
    assert np.load(tmp_path / "out/images_train.npy", mmap_mode="r").shape[1:] == (768, 1152)
    assert report["boxes_in"] == report["boxes_kept"] and "sha256" in report
    assert json.loads((tmp_path / "out/index.json").read_text()) == {"train": ["000001"], "val": ["000002"], "test": ["000003"]}


def test_report_records_the_set_aside_images(synthetic_src, tmp_path):
    (synthetic_src / "set_aside.json").write_text(json.dumps({"rule": {"min_inliers": 50}, "images": ["009999"]}))
    report = run_prep(synthetic_src, tmp_path / "out")
    assert report["set_aside"] == {"images": 1, "rule": {"min_inliers": 50}}
    assert len(report["sha256"]["inputs"]["set_aside.json"]) == 64


def test_failed_run_leaves_previous_output_untouched(synthetic_src, tmp_path):
    run_prep(synthetic_src, tmp_path / "out")
    before = (tmp_path / "out/prep_report.json").read_bytes()
    corrupt_one_box_to_cross_the_edge(synthetic_src)
    with pytest.raises(PrepError):
        run_prep(synthetic_src, tmp_path / "out")
    assert (tmp_path / "out/prep_report.json").read_bytes() == before and not list(tmp_path.glob("out.tmp*"))

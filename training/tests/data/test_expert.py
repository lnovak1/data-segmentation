"""Tests for reading the expert's masks from the annotator's COCO export (dentseg.data.expert)."""
import json

import numpy as np
import pytest
from pycocotools import mask as mask_utils

from dentseg.data.expert import UnmappedLabelError, load_expert
from dentseg.data.voc import Box

W, H = 40, 20
CATS = [{"id": 1, "name": "Cárie"}, {"id": 2, "name": "Restauração"}, {"id": 3, "name": "Dúvida"}]


def rect(x0, y0, x1, y1):
    m = np.zeros((H, W), np.uint8, order="F")
    m[y0:y1, x0:x1] = 1
    return m


def ann(ann_id, image_id, cat, m, unsure=False, source="box"):
    rle = mask_utils.encode(np.asfortranarray(m))
    rle["counts"] = rle["counts"].decode()
    ys, xs = np.nonzero(m)
    return {"id": ann_id, "image_id": image_id, "category_id": cat, "segmentation": rle,
            "area": int(m.sum()), "bbox": [int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)],
            "iscrowd": 0, "attributes": {"unsure": unsure, "source": source}}


def image(db_id, key, status="done", boxes=()):
    return {"id": db_id, "file_name": f"{key}.png", "width": W, "height": H, "image_key": key,
            "status": status, "reference_boxes": list(boxes)}


def write(tmp_path, images, annotations, categories=CATS):
    p = tmp_path / "export.json"
    p.write_text(json.dumps({"info": {"scope": "finished"}, "categories": categories,
                             "images": images, "annotations": annotations}), encoding="utf-8")
    return p


MAP = {"Cárie": "decay", "Restauração": "background", "Dúvida": "ignore"}


def test_mapping_to_decay_background_ignore(tmp_path):
    p = write(tmp_path, [image(1, "000001")],
              [ann(10, 1, 1, rect(0, 0, 5, 5)), ann(11, 1, 2, rect(10, 0, 15, 5)), ann(12, 1, 3, rect(20, 0, 25, 5))])
    m = load_expert(p, MAP).mask("000001")
    assert m.shape == (H, W) and m[2, 2] == 1 and m[2, 12] == 0 and m[2, 22] == 255 and m[15, 35] == 0


def test_smallest_annotation_wins_and_ties_go_to_lower_id(tmp_path):
    big, small = rect(0, 0, 20, 20), rect(5, 5, 10, 10)
    p = write(tmp_path, [image(1, "a"), image(2, "b")],
              [ann(1, 1, 1, big), ann(2, 1, 2, small),             # small background inside big decay
               ann(5, 2, 2, rect(0, 0, 4, 4)), ann(4, 2, 1, rect(0, 0, 4, 4))])  # equal areas: id 4 (decay) wins
    e = load_expert(p, MAP)
    assert e.mask("a")[7, 7] == 0 and e.mask("a")[1, 1] == 1
    assert e.mask("b")[1, 1] == 1


def test_unsure_pixels_stay_ignored(tmp_path):
    p = write(tmp_path, [image(1, "a")],
              [ann(1, 1, 1, rect(0, 0, 10, 10), unsure=True),           # only unsure → ignore
               ann(2, 1, 2, rect(20, 0, 30, 10)),                       # certain background, large
               ann(3, 1, 1, rect(22, 2, 24, 4), unsure=True)])          # smaller but unsure: never beats certain
    m = load_expert(p, MAP).mask("a")
    assert m[5, 5] == 255 and m[3, 23] == 0


def test_unmapped_label_raises_with_names(tmp_path):
    p = write(tmp_path, [image(1, "a")], [ann(1, 1, 1, rect(0, 0, 5, 5)), ann(2, 1, 2, rect(9, 0, 12, 5))])
    with pytest.raises(UnmappedLabelError, match="Restauração"):
        load_expert(p, {"Cárie": "decay"})


def test_invalid_map_value(tmp_path):
    p = write(tmp_path, [image(1, "a")], [])
    with pytest.raises(ValueError, match="lesion"):
        load_expert(p, {"Cárie": "lesion"})


def test_only_done_images_used(tmp_path):
    p = write(tmp_path, [image(1, "a"), image(2, "b", status="in_progress")],
              [ann(1, 2, 2, rect(0, 0, 5, 5))])
    e = load_expert(p, {"Cárie": "decay"})        # the unmapped label is only on a not-done image
    assert e.done_ids == ["a"]


def test_corrected_boxes(tmp_path):
    boxes = [{"box_id": "a_b00", "bbox": [0, 0, 5, 5], "wrong_box": True},
             {"box_id": "a_b01", "bbox": [10, 0, 5, 5], "wrong_box": False}]
    p = write(tmp_path, [image(1, "a", boxes=boxes)],
              [ann(7, 1, 1, rect(20, 2, 26, 9), source="expert_added"),
               ann(8, 1, 2, rect(30, 2, 34, 9), source="expert_added")])
    original = [Box("a_b00", 0, 0, 5, 5), Box("a_b01", 10, 0, 15, 5)]
    out = load_expert(p, MAP).corrected_boxes("a", original)
    assert Box("a_b01", 10, 0, 15, 5) in out and all(b.box_id != "a_b00" for b in out)
    assert Box("a_expert7", 20, 2, 26, 9) in out and len(out) == 2


def test_missing_path_is_empty():
    assert load_expert(None, {}).done_ids == []

import numpy as np
import pytest

from segstudy.legacy.lesion_metrics import LESION_COLUMNS, average_precision, components, lesion_summary, match


def test_diagonal_pixels_form_one_component():
    p = np.zeros((4, 4), np.uint8)
    p[0, 0] = p[1, 1] = 255
    assert components(p, 0.5) == [((0, 0, 2, 2), 1.0)]


def test_threshold_uses_ceil_of_255t():
    p = np.array([[127, 128]], np.uint8)  # ceil(0.5 * 255) = 128
    assert components(p, 0.5) == [((1, 0, 2, 1), pytest.approx(128 / 255))]


def test_each_gt_matched_once():
    tp, matched = match([((0, 0, 10, 10), 0.9), ((0, 0, 10, 10), 0.8)], [(0, 0, 10, 10)], 0.5)
    assert tp == [True, False] and matched == [True]


def test_ap_known_values():
    assert average_precision([0.9, 0.8], [True, False], 1) == pytest.approx(1.0)
    assert average_precision([0.9, 0.8], [False, True], 1) == pytest.approx(0.5)
    assert average_precision([], [], 3) == 0.0


def test_ap_ties_do_not_depend_on_order():
    # 8-bit peaks saturate at 255, so many components tie at score 1.0
    a = average_precision([1.0, 1.0, 1.0, 1.0], [False, False, True, True], 2)
    b = average_precision([1.0, 1.0, 1.0, 1.0], [True, True, False, False], 2)
    assert a == b == pytest.approx(0.5)
    # tie at 1.0 → one point (recall 0.5, precision 0.5); then (1.0, 2/3); interpolation lifts the first to 2/3
    assert average_precision([1.0, 1.0, 0.5], [True, False, True], 2) == pytest.approx(2 / 3)


def test_nested_gt_boxes_are_counted_separately():
    _, matched = match([((0, 0, 20, 20), 0.9)], [(0, 0, 20, 20), (5, 5, 10, 10)], 0.3)
    assert matched == [True, False]


def test_lesion_summary_counts_and_rows():
    prob = np.zeros((32, 32), np.uint8)
    prob[2:12, 2:12] = 230  # one confident lesion on the first box
    prob[20:22, 20:22] = 40  # a faint blob: only counted for AP (threshold 0.05)
    gts = [{"box_id": "a_b00", "xmin": 2, "ymin": 2, "xmax": 12, "ymax": 12},
           {"box_id": "a_b01", "xmin": 25, "ymin": 25, "xmax": 30, "ymax": 30}]
    summary, rows = lesion_summary([("a", prob, gts), ("b", np.zeros((32, 32), np.uint8), [])])
    s = summary["iou0.5"]
    assert (s["n_gt"], s["n_pred"], s["precision"], s["recall"]) == (2, 1, 1.0, 0.5)
    assert s["f1"] == pytest.approx(2 / 3) and s["ap"] == pytest.approx(0.5)
    assert [r["kind"] for r in rows] == ["gt", "gt", "pred"] and set(rows[0]) == set(LESION_COLUMNS)

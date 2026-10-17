"""Tests for pixel- and lesion-level metrics (dentseg.metrics)."""
import math

import numpy as np
import pytest

from dentseg.data.voc import Box
from dentseg.metrics import (PixelCounts, average_precision, box_iou, components, dice, iou, match_detections,
                             pixel_counts, precision, recall)


def test_pixel_counts_ignore_255():
    pred = np.array([[1, 1], [0, 0]], bool)
    target = np.array([[1, 255], [1, 0]], np.uint8)
    assert pixel_counts(pred, target) == PixelCounts(tp=1, fp=0, fn=1, tn=1)


def test_counts_add():
    assert PixelCounts(1, 2, 3, 4) + PixelCounts(1, 1, 1, 1) == PixelCounts(2, 3, 4, 5)


def test_empty_conventions():
    z = PixelCounts(0, 0, 0, 5)
    assert dice(z) == iou(z) == precision(z) == recall(z) == 1.0


def test_known_values():
    c = PixelCounts(tp=2, fp=1, fn=1, tn=0)
    assert dice(c) == pytest.approx(4 / 6) and iou(c) == pytest.approx(0.5)
    assert precision(c) == pytest.approx(2 / 3) and recall(c) == pytest.approx(2 / 3)


def test_components_two_blobs():
    prob = np.zeros((10, 20), np.float32)
    prob[1:3, 1:4] = 0.9
    prob[6:9, 10:15] = 0.6
    prob[7, 12] = 0.95
    comps = components(prob, 0.5)
    got = sorted((b.xmin, b.ymin, b.xmax, b.ymax, round(s, 2)) for b, s in comps)
    assert got == [(1, 1, 4, 3, 0.9), (10, 6, 15, 9, 0.95)]


def test_box_iou_known_value():
    assert box_iou(Box("a", 0, 0, 10, 10), Box("b", 5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_greedy_matching_prefers_higher_score():
    gt = [Box("g", 0, 0, 10, 10)]
    preds = [(Box("p0", 0, 0, 10, 10), 0.6), (Box("p1", 1, 1, 10, 10), 0.9)]
    flags, n_matched = match_detections(preds, gt, 0.5)
    assert flags == [False, True] and n_matched == 1


def test_ap_perfect_and_fp_first():
    assert average_precision([0.9, 0.8], [True, True], 2) == 1.0
    assert average_precision([0.9, 0.8], [False, True], 1) == pytest.approx(0.5)


def test_ap_nan_without_gt():
    assert math.isnan(average_precision([0.5], [False], 0))

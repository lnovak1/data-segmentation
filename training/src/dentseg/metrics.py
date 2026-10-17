"""Segmentation metrics at two levels: pixels and lesions.

**Pixel level.** Every metric is computed from four counts — true/false positives/negatives —
stored per image (:class:`PixelCounts`), so any aggregate can be recomputed later from the
saved CSVs: *micro* scores sum the counts over images first; *mean per image* averages the
per-image scores. Pixels labelled 255 (ignore: padding, unsure expert pixels) never count.

Conventions for empty cases (an image with no lesion and no prediction is a perfect answer):
Dice = IoU = 1 when tp+fp+fn = 0; precision = 1 when nothing is predicted; recall = 1 when
there is nothing to find.

**Lesion level.** The predicted probability map is thresholded and split into 8-connected
components; each component becomes a box scored by its maximum probability. Predictions are
matched greedily to ground-truth boxes by descending score at an IoU threshold (each ground
truth matched at most once), and summarised with the PASCAL VOC all-points interpolated
average precision (Everingham et al., IJCV 2010). This connects the segmentation output to the
detection setting of the CariesXrays paper.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from dentseg.data.voc import Box

IGNORE = 255


@dataclass(frozen=True)
class PixelCounts:
    """Confusion counts of one image (or a sum of images)."""

    tp: int
    fp: int
    fn: int
    tn: int

    def __add__(self, other: "PixelCounts") -> "PixelCounts":
        return PixelCounts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn)


def pixel_counts(pred: np.ndarray, target: np.ndarray) -> PixelCounts:
    """Counts of a boolean prediction against a 0/1/255 target; 255 pixels are skipped."""
    valid = target != IGNORE
    p, t = pred & valid, (target == 1) & valid
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    tn = int(np.count_nonzero(valid)) - tp - fp - fn
    return PixelCounts(tp, fp, fn, tn)


def dice(c: PixelCounts) -> float:
    """2·tp / (2·tp + fp + fn); 1.0 when there is nothing to find and nothing predicted."""
    d = 2 * c.tp + c.fp + c.fn
    return 1.0 if d == 0 else 2 * c.tp / d


def iou(c: PixelCounts) -> float:
    """tp / (tp + fp + fn); 1.0 when empty."""
    d = c.tp + c.fp + c.fn
    return 1.0 if d == 0 else c.tp / d


def precision(c: PixelCounts) -> float:
    """tp / (tp + fp); 1.0 when nothing is predicted."""
    d = c.tp + c.fp
    return 1.0 if d == 0 else c.tp / d


def recall(c: PixelCounts) -> float:
    """tp / (tp + fn); 1.0 when there is nothing to find."""
    d = c.tp + c.fn
    return 1.0 if d == 0 else c.tp / d


def components(prob: np.ndarray, threshold: float = 0.5) -> list[tuple[Box, float]]:
    """8-connected components of ``prob >= threshold`` as tight boxes scored by their max probability."""
    labels, n = ndimage.label(prob >= threshold, structure=np.ones((3, 3), int))
    out = []
    for k, sl in enumerate(ndimage.find_objects(labels)):
        if sl is None:
            continue
        ys, xs = sl
        score = float(prob[sl][labels[sl] == k + 1].max())
        out.append((Box(f"pred{k}", xs.start, ys.start, xs.stop, ys.stop), score))
    return out


def box_iou(a: Box, b: Box) -> float:
    """Intersection over union of two exclusive-max boxes."""
    iw = max(0, min(a.xmax, b.xmax) - max(a.xmin, b.xmin))
    ih = max(0, min(a.ymax, b.ymax) - max(a.ymin, b.ymin))
    inter = iw * ih
    union = (a.xmax - a.xmin) * (a.ymax - a.ymin) + (b.xmax - b.xmin) * (b.ymax - b.ymin) - inter
    return inter / union if union > 0 else 0.0


def greedy_match(preds: list[tuple[Box, float]], gts: list[Box], iou_threshold: float) -> tuple[list[bool], list[bool]]:
    """Greedy matching by descending score; returns (per-prediction TP flags, per-GT matched flags)."""
    flags = [False] * len(preds)
    taken = [False] * len(gts)
    for idx in sorted(range(len(preds)), key=lambda i: -preds[i][1]):
        box = preds[idx][0]
        best, best_iou = -1, iou_threshold
        for g, gt in enumerate(gts):
            if not taken[g]:
                v = box_iou(box, gt)
                if v >= best_iou:
                    best, best_iou = g, v
        if best >= 0:
            taken[best] = True
            flags[idx] = True
    return flags, taken


def match_detections(preds: list[tuple[Box, float]], gts: list[Box], iou_threshold: float) -> tuple[list[bool], int]:
    """Greedy matching by descending score; returns per-prediction TP flags (input order) and #matched GTs."""
    flags, taken = greedy_match(preds, gts, iou_threshold)
    return flags, sum(taken)


def average_precision(scores: list[float], tp_flags: list[bool], n_gt: int) -> float:
    """VOC all-points interpolated AP over pooled detections; ``nan`` when there is no ground truth."""
    if n_gt == 0:
        return math.nan
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    tp = np.asarray(tp_flags, dtype=float)[order]
    if tp.size == 0:
        return 0.0
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

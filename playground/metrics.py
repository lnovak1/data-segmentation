"""Segmentation metrics at two levels, pixels and lesions (spec §7).

**Pixel level.** Every metric comes from four counts per image — true/false positives/negatives at the
threshold — so any aggregate can be recomputed from the saved per-image CSV: *micro* scores sum the
counts over images first; *mean* scores average the per-image scores. Conventions for empty cases (an
image with no lesion and no prediction is a perfect answer): Dice = IoU = 1 when tp + fp + fn = 0;
precision = 1 when nothing is predicted; recall = 1 when there is nothing to find.

**Lesion level.** The stored 8-bit probability map is thresholded (a pixel counts when
``prob_u8 >= ceil(threshold · 255)``, so scores can be recomputed exactly from the saved PNGs) and split
into 8-connected components; each becomes a box scored by its peak probability. Predictions are matched
greedily by descending score, each to the best *still-unmatched* ground-truth box at or above the IoU
threshold, so a nested ground-truth box can still be found by a second prediction. Precision, recall
and F1 use the components at 0.5 (the operating point); average precision uses components extracted at
0.05, ranked by peak probability, with the PASCAL VOC all-points interpolation (Everingham et al., IJCV
2010), so its precision–recall curve is not cut off at the recall reached at 0.5. This is a
segmentation-derived detection score, not directly comparable with the CariesXrays paper's box-detector mAP.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

Box = tuple[int, int, int, int]  # (x0, y0, x1, y1), exclusive max
IOU_THRESHOLDS = (0.3, 0.5)
OPERATING_THRESHOLD, AP_THRESHOLD = 0.5, 0.05
LESION_COLUMNS = ["image_id", "kind", "box_id", "x0", "y0", "x1", "y1", "score", "hit_iou0.3", "hit_iou0.5"]


def pixel_counts(logits: jax.Array, masks: jax.Array, threshold: float) -> jax.Array:
    """B×4 int32 ``[tp, fp, fn, tn]`` per image; a pixel is positive when sigmoid(logit) ≥ ``threshold``."""
    pred = logits >= math.log(threshold / (1.0 - threshold))
    truth = masks > 0.5
    axes = tuple(range(1, logits.ndim))
    tp = jnp.sum(pred & truth, axis=axes)
    fp = jnp.sum(pred & ~truth, axis=axes)
    fn = jnp.sum(~pred & truth, axis=axes)
    tn = jnp.sum(~pred & ~truth, axis=axes)
    return jnp.stack([tp, fp, fn, tn], axis=-1).astype(jnp.int32)


def _ratio(num: float, den: float) -> float:
    return 1.0 if den == 0 else num / den


def _scores(tp: float, fp: float, fn: float) -> dict[str, float]:
    return {"dice": _ratio(2 * tp, 2 * tp + fp + fn), "iou": _ratio(tp, tp + fp + fn),
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn)}


def summarize_pixels(counts: np.ndarray) -> dict[str, dict[str, float]]:
    """``{"micro": scores, "mean": scores}`` from N×4 ``[tp, fp, fn, tn]`` counts."""
    counts = np.asarray(counts, dtype=np.int64)
    tp, fp, fn, _ = counts.sum(axis=0)
    per_image = [_scores(*row[:3]) for row in counts]
    return {"micro": _scores(tp, fp, fn),
            "mean": {k: float(np.mean([s[k] for s in per_image])) for k in ("dice", "iou", "precision", "recall")}}


def components(prob_u8: np.ndarray, threshold: float) -> list[tuple[Box, float]]:
    """8-connected components of ``prob_u8 >= ceil(threshold·255)`` as (box, peak probability)."""
    labels, n = ndimage.label(prob_u8 >= math.ceil(threshold * 255), structure=np.ones((3, 3), int))
    out = []
    for k, slices in enumerate(ndimage.find_objects(labels), start=1):
        ys, xs = slices
        peak = int(prob_u8[slices][labels[slices] == k].max())
        out.append(((xs.start, ys.start, xs.stop, ys.stop), peak / 255.0))
    return out


def _iou(a: Box, b: Box) -> float:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds: list[tuple[Box, float]], gts: list[Box], iou_thr: float) -> tuple[list[bool], list[bool]]:
    """Greedy matching by descending score: (TP flag per prediction in that order, matched flag per GT)."""
    matched = [False] * len(gts)
    tp = []
    for box, _ in sorted(preds, key=lambda p: -p[1]):
        best, best_iou = None, iou_thr
        for g, gt in enumerate(gts):
            if not matched[g] and (iou := _iou(box, gt)) >= best_iou:
                best, best_iou = g, iou
        if best is not None:
            matched[best] = True
        tp.append(best is not None)
    return tp, matched


def average_precision(scores: list[float], tp: list[bool], n_gt: int) -> float:
    """PASCAL VOC all-points interpolated AP; 0.0 when there are no predictions or no ground truth.

    Tied scores form one operating point (the curve is read only after the last prediction of each
    distinct score, as scikit-learn does), so AP does not depend on the order of tied predictions —
    which matters here because 8-bit peak scores saturate at 255.
    """
    if not scores or n_gt == 0:
        return 0.0
    s = np.asarray(scores, float)
    order = np.argsort(-s, kind="stable")
    s, hits = s[order], np.asarray(tp, float)[order]
    last_of_score = np.r_[np.nonzero(s[1:] != s[:-1])[0], len(s) - 1]
    ctp, cfp = np.cumsum(hits)[last_of_score], np.cumsum(1.0 - hits)[last_of_score]
    recall = np.concatenate([[0.0], ctp / n_gt, [1.0]])
    precision = np.concatenate([[0.0], ctp / (ctp + cfp), [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.nonzero(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[steps + 1] - recall[steps]) * precision[steps + 1]))


def lesion_summary(images: list[tuple[str, np.ndarray, list[dict]]]) -> tuple[dict, list[dict]]:
    """Per IoU threshold: precision, recall, F1 (components at 0.5) and AP (components at 0.05); plus CSV rows.

    ``images``: ``(image_id, prob_u8 H×W, ground-truth boxes as dicts with box_id, xmin, ymin, xmax, ymax)``.
    """
    rows: list[dict] = []
    totals = {t: {"tp": 0, "n_pred": 0, "matched": 0, "ap_scores": [], "ap_tp": []} for t in IOU_THRESHOLDS}
    n_gt = 0
    for image_id, prob, gt_dicts in images:
        gts = [(b["xmin"], b["ymin"], b["xmax"], b["ymax"]) for b in gt_dicts]
        n_gt += len(gts)
        ops = sorted(components(prob, OPERATING_THRESHOLD), key=lambda p: -p[1])
        aps = components(prob, AP_THRESHOLD)
        hits_pred, hits_gt = {}, {}
        for t in IOU_THRESHOLDS:
            tp, matched = match(ops, gts, t)
            hits_pred[t], hits_gt[t] = tp, matched
            totals[t]["tp"] += sum(tp)
            totals[t]["n_pred"] += len(ops)
            totals[t]["matched"] += sum(matched)
            ap_tp, _ = match(aps, gts, t)
            totals[t]["ap_scores"] += sorted((s for _, s in aps), reverse=True)
            totals[t]["ap_tp"] += ap_tp
        for g, b in enumerate(gt_dicts):
            rows.append({"image_id": image_id, "kind": "gt", "box_id": b["box_id"], "x0": b["xmin"], "y0": b["ymin"],
                         "x1": b["xmax"], "y1": b["ymax"], "score": "",
                         **{f"hit_iou{t}": hits_gt[t][g] for t in IOU_THRESHOLDS}})
        for p, (box, score) in enumerate(ops):
            rows.append({"image_id": image_id, "kind": "pred", "box_id": "", "x0": box[0], "y0": box[1],
                         "x1": box[2], "y1": box[3], "score": round(score, 6),
                         **{f"hit_iou{t}": hits_pred[t][p] for t in IOU_THRESHOLDS}})
    summary = {}
    for t, tot in totals.items():
        precision = _ratio(tot["tp"], tot["n_pred"])
        recall = _ratio(tot["matched"], n_gt)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        summary[f"iou{t}"] = {"n_gt": n_gt, "n_pred": tot["n_pred"], "precision": precision, "recall": recall,
                              "f1": f1, "ap": average_precision(tot["ap_scores"], tot["ap_tp"], n_gt)}
    return summary, rows

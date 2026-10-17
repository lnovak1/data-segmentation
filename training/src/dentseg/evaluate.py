"""Evaluate a trained run on a split and store everything needed to recompute any metric.

Three levels of evaluation (spec 2026-10-11 §4):

1. **Expert-mask segmentation** — on the images the expert finished in the annotator's COCO
   export (label set ``expert``). The primary segmentation result.
2. **Box-mask segmentation** — on every image, against the filled ground-truth boxes (label
   set ``box``), consistent with the training targets.
3. **Lesion-level detection** — predicted probability map → 8-connected components → boxes,
   matched to the ground-truth boxes at IoU 0.3 and 0.5, against the original boxes
   (``box_original``) and the expert-corrected boxes (``box_expert``). Precision, recall and F1
   use the components of the 0.5-thresholded mask (the operating point). **Average precision**
   uses components extracted at a low threshold (0.05), ranked by their peak probability, so
   the precision–recall curve is not truncated at the recall reached at 0.5. This is a
   segmentation-derived detection score; it is not directly comparable to the box-detector
   mAP reported in the CariesXrays paper, and the article says so.

Predictions are made on the whole cached image (≈1536 px), then **upsampled bilinearly to
the original resolution** before thresholding at 0.5, so scores are computed in the same
pixel space as the original labels.

Written to the run folder (``<split>`` is ``test`` or ``val``):

* ``<split>_per_image.csv`` — per image × label set: counts, Dice, IoU, precision, recall and
  detection counts; every aggregate can be recomputed from it;
* ``<split>_lesions.csv`` — one row per ground-truth box and per predicted component;
* ``confusion.npz`` (test) / ``confusion_val.npz`` — ``[[tn, fp], [fn, tp]]`` per label set;
* ``<split>_summary.json``;
* ``predictions/<id>.png`` (test) / ``predictions_val/`` — 8-bit probability maps at cache
  resolution, so new thresholds and metrics can be computed without the model.

**Test-set discipline.** ``split="test"`` raises ``PermissionError`` unless
``allow_test=True``; only the sweep's final stage passes it, once per final run. A run that
already has ``test_summary.json`` is never evaluated on test again (``FileExistsError``).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from dentseg.data.dataset import CariesEvalDataset
from dentseg.data.expert import load_expert
from dentseg.data.extract import load_boxes
from dentseg.data.splits import load_splits
from dentseg.metrics import (PixelCounts, average_precision, components, dice, greedy_match, iou, pixel_counts,
                             precision, recall)
from dentseg.model import build_model
from dentseg.runlog import append_csv
from dentseg.train import resolve_device

PER_IMAGE_COLUMNS = ["image_id", "label_set", "tp", "fp", "fn", "tn", "dice", "iou", "precision", "recall",
                     "n_gt_pixels", "n_pred_pixels", "det_gt_set", "det_tp_iou30", "det_fp_iou30", "det_fn_iou30",
                     "det_tp_iou50", "det_fp_iou50", "det_fn_iou50"]
LESION_COLUMNS = ["image_id", "gt_set", "kind", "x0", "y0", "x1", "y1", "area", "score", "matched_iou30",
                  "matched_iou50"]
TEST_INDEX_COLUMNS = ["run_dir", "stage", "optimizer", "lr", "weight_decay", "seed", "split", "box_dice_micro",
                      "expert_dice_micro", "expert_n_images", "ap_iou30_box", "ap_iou50_box", "evaluated_at"]
THRESHOLD = 0.5
AP_THRESHOLD = 0.05
IOUS = {"iou30": 0.3, "iou50": 0.5}


def image_detections(prob: np.ndarray, gts: list) -> dict:
    """Per IoU level: TP/FP/FN and match flags at the 0.5 operating point, plus AP inputs at 0.05."""
    comps, comps_ap = components(prob, THRESHOLD), components(prob, AP_THRESHOLD)
    out = {}
    for key, thr in IOUS.items():
        flags, gt_flags = greedy_match(comps, gts, thr)
        ap_flags, _ = greedy_match(comps_ap, gts, thr)
        out[key] = {"tp": sum(flags), "fp": len(flags) - sum(flags), "fn": len(gts) - sum(gt_flags),
                    "pred_flags": flags, "gt_flags": gt_flags, "ap_scores": [sc for _, sc in comps_ap],
                    "ap_flags": ap_flags, "n_gt": len(gts), "components": comps}
    return out


@torch.no_grad()
def predict_probabilities(model: torch.nn.Module, cache_dir: Path, image_ids: Sequence[str],
                          device: torch.device) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(image_id, probability map)`` at cache resolution, padding removed (float32)."""
    model.eval()
    ds = CariesEvalDataset(cache_dir, image_ids)
    for k in range(len(ds)):
        item = ds[k]
        logits = model(item["image"].unsqueeze(0).to(device))
        h, w = item["size"]
        yield item["image_id"], torch.sigmoid(logits)[0, 0, :h, :w].float().cpu().numpy()


def upsample_to(prob: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Bilinear (``align_corners=False``) resize of a probability map to ``(width, height)``."""
    t = torch.from_numpy(prob)[None, None]
    return F.interpolate(t, size=(size_wh[1], size_wh[0]), mode="bilinear", align_corners=False)[0, 0].numpy()


def _scores(c: PixelCounts) -> dict:
    return {"dice": dice(c), "iou": iou(c), "precision": precision(c), "recall": recall(c)}


def evaluate_run(run_dir: Path, split: str = "test", allow_test: bool = False) -> dict:
    """Evaluate ``run_dir/best.pt`` on ``split``; write the files listed in the module docstring."""
    if split == "test" and not allow_test:
        raise PermissionError("the test split is evaluated only in the final stage (allow_test=True)")
    run_dir = Path(run_dir)
    if split == "test" and (run_dir / "test_summary.json").exists():
        raise FileExistsError(f"{run_dir} was already evaluated on the test split")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    env = json.loads((run_dir / "env.json").read_text())
    root = Path(cfg["data"]["root"])
    cache = root / cfg["data"]["cache"]
    ids = load_splits(root)[split]
    meta = json.loads((cache / "meta.json").read_text())
    boxes = load_boxes(root)
    expert = load_expert(cfg.get("eval", {}).get("expert_coco"), cfg.get("eval", {}).get("expert_label_map") or {})
    done = set(expert.done_ids)

    device = resolve_device(cfg["train"].get("device", "auto"))
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True)["state_dict"])

    suffix = "" if split == "test" else f"_{split}"
    pred_dir = run_dir / f"predictions{suffix}"
    pred_dir.mkdir(exist_ok=True)
    per_image_path, lesions_path = run_dir / f"{split}_per_image.csv", run_dir / f"{split}_lesions.csv"
    for p in (per_image_path, lesions_path):
        p.unlink(missing_ok=True)

    totals = {"box": PixelCounts(0, 0, 0, 0), "expert": PixelCounts(0, 0, 0, 0)}
    per_image_scores: dict[str, list[dict]] = {"box": [], "expert": []}
    det: dict[str, dict[str, dict]] = {g: {k: {"scores": [], "flags": [], "n_gt": 0, "tp": 0, "n_pred": 0}
                                           for k in IOUS}
                                       for g in ("box_original", "box_expert")}

    for image_id, prob in predict_probabilities(model, cache, ids, device):
        Image.fromarray(np.round(prob * 255).astype(np.uint8), "L").save(pred_dir / f"{image_id}.png")
        full = upsample_to(prob, tuple(meta[image_id]["orig"]))
        pred = full >= THRESHOLD
        with Image.open(root / "masks_box" / f"{image_id}.png") as m:
            label_sets = {"box": (np.array(m), "box_original", boxes[image_id])}
        if image_id in done:
            label_sets["expert"] = (expert.mask(image_id), "box_expert",
                                    expert.corrected_boxes(image_id, boxes[image_id]))
        for label_set, (target, gt_set, gts) in label_sets.items():
            c = pixel_counts(pred, target)
            totals[label_set] = totals[label_set] + c
            per_image_scores[label_set].append(_scores(c))
            row = {"image_id": image_id, "label_set": label_set, "tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn,
                   **_scores(c), "n_gt_pixels": int((target == 1).sum()), "n_pred_pixels": int(pred.sum()),
                   "det_gt_set": gt_set}
            dets = image_detections(full, gts)
            comps = dets["iou30"]["components"]
            for key, d in dets.items():
                row[f"det_tp_{key}"], row[f"det_fp_{key}"], row[f"det_fn_{key}"] = d["tp"], d["fp"], d["fn"]
                det[gt_set][key]["tp"] += d["tp"]
                det[gt_set][key]["n_pred"] += d["tp"] + d["fp"]
                det[gt_set][key]["scores"] += d["ap_scores"]
                det[gt_set][key]["flags"] += d["ap_flags"]
                det[gt_set][key]["n_gt"] += d["n_gt"]
            append_csv(per_image_path, PER_IMAGE_COLUMNS, row)
            for g_idx, b in enumerate(gts):
                append_csv(lesions_path, LESION_COLUMNS, {
                    "image_id": image_id, "gt_set": gt_set, "kind": "gt", "x0": b.xmin, "y0": b.ymin, "x1": b.xmax,
                    "y1": b.ymax, "area": (b.xmax - b.xmin) * (b.ymax - b.ymin), "score": "",
                    "matched_iou30": dets["iou30"]["gt_flags"][g_idx], "matched_iou50": dets["iou50"]["gt_flags"][g_idx]})
            for p_idx, (b, sc) in enumerate(comps):
                append_csv(lesions_path, LESION_COLUMNS, {
                    "image_id": image_id, "gt_set": gt_set, "kind": "pred", "x0": b.xmin, "y0": b.ymin,
                    "x1": b.xmax, "y1": b.ymax, "area": (b.xmax - b.xmin) * (b.ymax - b.ymin), "score": sc,
                    "matched_iou30": dets["iou30"]["pred_flags"][p_idx],
                    "matched_iou50": dets["iou50"]["pred_flags"][p_idx]})

    summary: dict = {}
    for label_set in ("box", "expert"):
        rows = per_image_scores[label_set]
        summary[label_set] = {
            "micro": _scores(totals[label_set]),
            "mean_per_image": {k: float(np.mean([r[k] for r in rows])) if rows else float("nan")
                               for k in ("dice", "iou", "precision", "recall")},
            "n_images": len(rows)}
    summary["detection"] = {}
    for gt_set, by_iou in det.items():
        summary["detection"][gt_set] = {}
        for key, d in by_iou.items():
            tp = d["tp"]
            prec = tp / d["n_pred"] if d["n_pred"] else 1.0
            rec = tp / d["n_gt"] if d["n_gt"] else 1.0
            summary["detection"][gt_set][key] = {
                "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                "ap": average_precision(d["scores"], d["flags"], d["n_gt"])}
    optim = cfg["optim"]
    append_csv(Path(cfg["output"]["results_dir"]) / f"{split}_index.csv", TEST_INDEX_COLUMNS, {
        "run_dir": str(run_dir), "stage": env.get("stage", ""), "optimizer": optim.get("arm", optim["name"]),
        "lr": optim["lr"], "weight_decay": optim["weight_decay"], "seed": cfg["train"]["seed"], "split": split,
        "box_dice_micro": summary["box"]["micro"]["dice"],
        "expert_dice_micro": summary["expert"]["micro"]["dice"] if summary["expert"]["n_images"] else "",
        "expert_n_images": summary["expert"]["n_images"],
        "ap_iou30_box": summary["detection"]["box_original"]["iou30"]["ap"],
        "ap_iou50_box": summary["detection"]["box_original"]["iou50"]["ap"],
        "evaluated_at": dt.datetime.now(dt.timezone.utc).isoformat()})
    np.savez(run_dir / f"confusion{suffix}.npz",
             **{k: np.array([[c.tn, c.fp], [c.fn, c.tp]]) for k, c in totals.items()})
    (run_dir / f"{split}_summary.json").write_text(json.dumps(summary, indent=1))

    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--final", action="store_true", help="required to evaluate on the test split")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate_run(args.run, args.split, allow_test=args.final), indent=1))


if __name__ == "__main__":
    main()

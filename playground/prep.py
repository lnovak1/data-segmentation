"""Stage B: crop, scale and pack CariesXrays for the JAX trainer (spec §3).

Reads dentseg's Stage A output (``images/<id>.png``, ``boxes.json``, ``groups.json``, ``splits.json``) and
writes, per split, one uint8 array of 768×1152 images plus the scaled boxes:

* every image is centre-cropped to 1920×1280 at offsets ``((W−1920)//2, (H−1280)//2)`` and resized ×0.6
  to 1152×768 with Pillow's ``BOX`` filter (area averaging);
* every box is shifted by the same offsets and scaled by 3/5 with exact integers, rounding **outward**
  (floor the min corner, ceil the max corner), so a lesion's box never shrinks;
* masks are not stored: the trainer draws them from the boxes.

Everything is checked before anything is published: an image smaller than the crop, a box that crosses
the crop edge or vanishes, or splits that share a patient group stop the run with the offending ids. The
output is built in ``<out>.tmp`` and swapped in only on success, so a failed run leaves the previous
output untouched. ``prep_report.json`` records the transform, every count the findings note checks, and
the SHA-256 of every input and output file.

Usage, from playground/:  .venv/Scripts/python.exe prep.py [--src ../data/cariesxrays] [--out ../data/cariesxrays_jax]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

CROP_W, CROP_H = 1920, 1280
OUT_W, OUT_H = 1152, 768
SCALE_NUM, SCALE_DEN = 3, 5  # 0.6, exactly
SPLITS = ("train", "val", "test")


class PrepError(Exception):
    """The input cannot be prepared; the message names the offending ids."""


def crop_offsets(w: int, h: int) -> tuple[int, int]:
    """Top-left corner ``(cx, cy)`` of the centred 1920×1280 crop of a ``w``×``h`` image."""
    if w < CROP_W or h < CROP_H:
        raise PrepError(f"image {w}x{h} is smaller than the {CROP_W}x{CROP_H} crop")
    return (w - CROP_W) // 2, (h - CROP_H) // 2


def _scale_down(v: int) -> int:
    return (SCALE_NUM * v) // SCALE_DEN


def _scale_up(v: int) -> int:
    return -((-SCALE_NUM * v) // SCALE_DEN)


def transform_box(box: dict, cx: int, cy: int) -> dict:
    """``box`` (full-resolution, exclusive max) → the same box at 1152×768, rounded outward."""
    x0, y0, x1, y1 = box["xmin"] - cx, box["ymin"] - cy, box["xmax"] - cx, box["ymax"] - cy
    if x0 < 0 or y0 < 0 or x1 > CROP_W or y1 > CROP_H:
        raise PrepError(f"box {box['box_id']} {(box['xmin'], box['ymin'], box['xmax'], box['ymax'])} "
                        f"crosses the crop edge (offsets {cx}, {cy})")
    out = {"box_id": box["box_id"], "xmin": _scale_down(x0), "ymin": _scale_down(y0),
           "xmax": _scale_up(x1), "ymax": _scale_up(y1)}
    if out["xmax"] <= out["xmin"] or out["ymax"] <= out["ymin"]:
        raise PrepError(f"box {box['box_id']} vanishes after scaling: {out}")
    return out


def prepare_image(gray: np.ndarray) -> np.ndarray:
    """uint8 H×W → the centred 1920×1280 crop resized to 768×1152 (area averaging)."""
    h, w = gray.shape
    cx, cy = crop_offsets(w, h)
    crop = Image.fromarray(gray[cy:cy + CROP_H, cx:cx + CROP_W])
    return np.asarray(crop.resize((OUT_W, OUT_H), Image.Resampling.BOX), dtype=np.uint8)


def check_group_disjoint(splits: dict, groups: dict) -> None:
    """Raise unless every image is in exactly one split and no patient group spans two splits."""
    seen: dict[str, str] = {}
    group_splits: dict[str, set[str]] = {}
    for split in SPLITS:
        for image_id in splits.get(split, []):
            if image_id in seen:
                raise PrepError(f"image {image_id} is in both {seen[image_id]} and {split}")
            if image_id not in groups:
                raise PrepError(f"image {image_id} has no patient group in groups.json")
            seen[image_id] = split
            group_splits.setdefault(groups[image_id], set()).add(split)
    leaks = sorted(g for g, s in group_splits.items() if len(s) > 1)
    if leaks:
        raise PrepError(f"patient groups in more than one split: {', '.join(leaks)}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pct(values: list[int], q: float) -> int:
    v = sorted(values)
    return v[min(len(v) - 1, int(q / 100 * len(v)))]


def _nested(boxes: list[dict]) -> list[str]:
    """Box ids whose every pixel is also covered by another box (the union mask cannot separate them)."""
    if len(boxes) < 2:
        return []
    cover = np.zeros((OUT_H, OUT_W), np.uint8)
    for b in boxes:
        cover[b["ymin"]:b["ymax"], b["xmin"]:b["xmax"]] += 1
    return [b["box_id"] for b in boxes if (cover[b["ymin"]:b["ymax"], b["xmin"]:b["xmax"]] > 1).all()]


def _build(src: Path, tmp: Path) -> dict:
    boxes_in = json.loads((src / "boxes.json").read_text())
    groups = json.loads((src / "groups.json").read_text())
    splits_all = json.loads((src / "splits.json").read_text())
    splits = {s: list(splits_all[s]) for s in SPLITS}  # other keys (e.g. test_expert_priority) are not ours
    check_group_disjoint(splits, groups)
    set_aside_path = src / "set_aside.json"  # images kept out of every split (tools/set_aside_similar.py)
    set_aside = json.loads(set_aside_path.read_text()) if set_aside_path.exists() else None

    tmp.mkdir(parents=True)
    boxes_out: dict[str, list[dict]] = {}
    image_sha: dict[str, str] = {}
    sides: list[int] = []
    nested: list[str] = []
    for split in SPLITS:
        ids = splits[split]
        arr = np.lib.format.open_memmap(tmp / f"images_{split}.npy", mode="w+", dtype=np.uint8,
                                        shape=(len(ids), OUT_H, OUT_W))
        try:
            for row, image_id in enumerate(ids):
                path = src / "images" / f"{image_id}.png"
                if not path.exists():
                    raise PrepError(f"image {image_id} listed in splits.json has no {path.name}")
                with Image.open(path) as im:
                    gray = np.asarray(im.convert("L"))
                h, w = gray.shape
                cx, cy = crop_offsets(w, h)
                arr[row] = prepare_image(gray)
                scaled = [transform_box(b, cx, cy) for b in boxes_in.get(image_id, [])]
                boxes_out[image_id] = scaled
                sides += [min(b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]) for b in scaled]
                nested += _nested(scaled)
                image_sha[image_id] = _sha256(path)
            arr.flush()
        finally:
            # Release the memmap even on error: Windows keeps open files locked, which would block
            # both the cleanup of <out>.tmp and the final swap.
            del arr

    (tmp / "index.json").write_text(json.dumps(splits, indent=1) + "\n")
    (tmp / "boxes.json").write_text(json.dumps(boxes_out, indent=1, sort_keys=True) + "\n")
    (tmp / "input_images_sha256.json").write_text(json.dumps(image_sha, indent=1, sort_keys=True) + "\n")
    n_in = sum(len(boxes_in.get(i, [])) for s in SPLITS for i in splits[s])
    report = {
        "transform": {"crop": [CROP_W, CROP_H], "crop_offsets": "((W-1920)//2, (H-1280)//2)", "scale": "3/5",
                      "output": [OUT_W, OUT_H], "resample": "PIL BOX", "box_rounding": "outward"},
        "images_per_split": {s: len(splits[s]) for s in SPLITS},
        "boxes_in": n_in,
        "boxes_kept": sum(len(b) for b in boxes_out.values()),
        "shorter_side_px": ({"min": min(sides), "p1": _pct(sides, 1), "p5": _pct(sides, 5), "median": _pct(sides, 50)}
                            if sides else None),
        "nested_boxes": nested,
        "set_aside": ({"images": len(set_aside["images"]), "rule": set_aside["rule"]} if set_aside else None),
        "sha256": {
            "inputs": {name: _sha256(src / name) for name in ("boxes.json", "groups.json", "splits.json")}
                      | ({"set_aside.json": _sha256(src / "set_aside.json")} if set_aside else {})
                      | {"input_images_sha256.json": _sha256(tmp / "input_images_sha256.json")},
            "outputs": {p.name: _sha256(p) for p in sorted(tmp.iterdir())},
        },
    }
    (tmp / "prep_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def run_prep(src: Path, out: Path) -> dict:
    """Prepare ``src`` into ``out`` atomically and return the report (see the module docstring)."""
    src, out = Path(src), Path(out)
    tmp, old = out.with_name(out.name + ".tmp"), out.with_name(out.name + ".old")
    for stale in (tmp, old):
        if stale.exists():
            shutil.rmtree(stale)
    try:
        report = _build(src, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if out.exists():
        os.replace(out, old)
    os.replace(tmp, out)
    shutil.rmtree(old, ignore_errors=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("../data/cariesxrays"))
    parser.add_argument("--out", type=Path, default=Path("../data/cariesxrays_jax"))
    args = parser.parse_args()
    report = run_prep(args.src, args.out)
    print(json.dumps({k: v for k, v in report.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    main()

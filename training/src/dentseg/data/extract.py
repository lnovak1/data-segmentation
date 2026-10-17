"""Extract CariesXrays into lossless grayscale PNGs, a boxes file, box-masks and a report.

Output layout (``data/cariesxrays/``)::

    images/<id>.png        8-bit grayscale, lossless (the JPEGs are RGB with |R−G|,|G−B| ≤ 2)
    masks_box/<id>.png     0 = background, 1 = inside any (clipped) box
    boxes.json             {image_id: [{"box_id", "xmin", "ymin", "xmax", "ymax"}, ...]}
    prep_report.json       counts of everything that was clipped, dropped or inconsistent

Why each rule exists:

* **The decoded image size is authoritative.** Boxes are clipped to the real image, never to
  the XML's ``<size>`` (see :mod:`dentseg.data.voc` for the 1,637 mismatching files).
* **Boxes partly outside the image are clipped; boxes left with zero area are dropped.**
  Both are counted, so the article can report exactly how the labels were cleaned.
* **Images without boxes are kept** with an all-zero mask: they are valid negatives.
* **Re-running is idempotent.** Existing PNGs are not rewritten unless ``force=True`` and
  ``boxes.json`` is serialised deterministically (sorted keys), so a second run produces
  byte-identical files. That keeps file timestamps meaningful and makes re-runs cheap.

The work is split across worker processes; each opens the zip archives itself, because an
open ``ZipFile`` cannot be shared between processes.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from dentseg.data.voc import IMAGE_MEMBER, XML_MEMBER, Box, clip_box, iter_archive_members, parse_voc_xml


def rasterize_boxes(boxes: Sequence[Box], width: int, height: int) -> np.ndarray:
    """Return a uint8 ``height × width`` mask with 1 inside every box and 0 elsewhere."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for b in boxes:
        mask[b.ymin:b.ymax, b.xmin:b.xmax] = 1
    return mask


def _process_chunk(src_dir: str, out_dir: str, ids: list[str], force: bool) -> list[dict]:
    """Worker: decode, clip and write one chunk of images; return one record per image."""
    src, out = Path(src_dir), Path(out_dir)
    records = []
    with zipfile.ZipFile(src / "JPEGImages.zip") as jz, zipfile.ZipFile(src / "Annotations.zip") as az:
        for image_id in ids:
            png = out / "images" / f"{image_id}.png"
            mask_png = out / "masks_box" / f"{image_id}.png"
            if png.exists() and not force:
                with Image.open(png) as im:
                    width, height = im.size
            else:
                with Image.open(io.BytesIO(jz.read(f"JPEGImages/{image_id}.jpg"))) as im:
                    gray = im.convert("L")
                width, height = gray.size
                gray.save(png, optimize=False)
            rec = parse_voc_xml(az.read(f"Annotations/{image_id}.xml"), image_id)
            kept, clipped, dropped = [], 0, 0
            for box in rec.boxes:
                c = clip_box(box, width, height)
                if c is None:
                    dropped += 1
                    continue
                clipped += c != box
                kept.append(c)
            if force or not mask_png.exists():
                Image.fromarray(rasterize_boxes(kept, width, height), "L").save(mask_png)
            records.append({
                "image_id": image_id,
                "boxes": [{"box_id": b.box_id, "xmin": b.xmin, "ymin": b.ymin,
                           "xmax": b.xmax, "ymax": b.ymax} for b in kept],
                "clipped": clipped,
                "dropped": dropped,
                "xml_size": (rec.xml_width, rec.xml_height),
                "size": (width, height),
            })
    return records


def extract_dataset(src_dir: Path, out_dir: Path, force: bool = False,
                    workers: int = os.cpu_count()) -> dict:
    """Extract the archives in ``src_dir`` into ``out_dir`` and return the preparation report."""
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks_box").mkdir(parents=True, exist_ok=True)
    image_ids = {i for i, _ in iter_archive_members(src_dir / "JPEGImages.zip", IMAGE_MEMBER)}
    xml_ids = {i for i, _ in iter_archive_members(src_dir / "Annotations.zip", XML_MEMBER)}
    ids = sorted(image_ids & xml_ids)

    workers = max(1, min(workers or 1, len(ids) or 1))
    chunks = [ids[k::workers] for k in range(workers)]
    if workers == 1:
        results = [_process_chunk(str(src_dir), str(out_dir), chunks[0], force)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_process_chunk, [str(src_dir)] * workers, [str(out_dir)] * workers,
                                    chunks, [force] * workers))
    records = sorted((r for chunk in results for r in chunk), key=lambda r: r["image_id"])

    boxes = {r["image_id"]: r["boxes"] for r in records}
    (out_dir / "boxes.json").write_text(json.dumps(boxes, indent=1, sort_keys=True) + "\n")

    mismatches = Counter(f"{r['xml_size'][0]}x{r['xml_size'][1]}->{r['size'][0]}x{r['size'][1]}"
                         for r in records if tuple(r["xml_size"]) != tuple(r["size"]))
    report = {
        "n_images": len(records),
        "n_boxes": sum(len(r["boxes"]) for r in records),
        "n_images_without_boxes": sum(not r["boxes"] for r in records),
        "boxes_clipped": sum(r["clipped"] for r in records),
        "boxes_dropped": sum(r["dropped"] for r in records),
        "ids_without_annotation": sorted(image_ids - xml_ids),
        "ids_without_image": sorted(xml_ids - image_ids),
        "xml_size_mismatches": {"count": sum(mismatches.values()), "by_pair": dict(sorted(mismatches.items()))},
    }
    report_path = out_dir / "prep_report.json"
    previous = json.loads(report_path.read_text()) if report_path.exists() else {}
    previous.update(report)  # keep sections added by later steps (grouping, splits)
    report_path.write_text(json.dumps(previous, indent=1, sort_keys=True) + "\n")
    return report


def load_boxes(data_dir: Path) -> dict[str, list[Box]]:
    """Read ``boxes.json`` back into :class:`Box` objects."""
    raw = json.loads((Path(data_dir) / "boxes.json").read_text())
    return {image_id: [Box(**b) for b in items] for image_id, items in raw.items()}

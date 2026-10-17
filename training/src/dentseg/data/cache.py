"""A resized copy of the dataset, made once, so training never decodes 2648-px images per step.

Why 1,536 px on the long side: the originals are about 2648×1280 and a median lesion box is
about 64×75 px. At 1,536 px (≈1536×742) a median lesion is still ≈37×43 px — comfortably
above the UNet's 32-px output stride — while a full image fits in one evaluation pass.

Layout (``data/cariesxrays/cache_<long_side>/``)::

    images/<id>.png     grayscale, resized with Lanczos (sharp, little ringing)
    masks_box/<id>.png  0/1, resized with nearest neighbour (stays binary)
    boxes.json          boxes scaled to cache pixels: floor for minimums, ceil for maximums,
                        so a scaled box always covers every mask pixel of its lesion
    meta.json           {id: {"orig": [w, h], "cache": [w, h], "scale": s}}

The build is idempotent: existing cached PNGs are not rewritten.
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def cache_size_for(width: int, height: int, long_side: int) -> tuple[int, int]:
    """Size ``(w, h)`` after scaling so that ``max(w, h) == long_side``."""
    s = long_side / max(width, height)
    return round(width * s), round(height * s)


def _cache_chunk(data_dir: str, cache_dir: str, ids: list[str], long_side: int) -> dict[str, dict]:
    data, cache = Path(data_dir), Path(cache_dir)
    meta = {}
    for image_id in ids:
        img_out = cache / "images" / f"{image_id}.png"
        mask_out = cache / "masks_box" / f"{image_id}.png"
        with Image.open(data / "images" / f"{image_id}.png") as im:
            w, h = im.size
            size = cache_size_for(w, h, long_side)
            if not img_out.exists():
                im.resize(size, Image.Resampling.LANCZOS).save(img_out)
        if not mask_out.exists():
            with Image.open(data / "masks_box" / f"{image_id}.png") as m:
                m.resize(size, Image.Resampling.NEAREST).save(mask_out)
        meta[image_id] = {"orig": [w, h], "cache": list(size), "scale": long_side / max(w, h)}
    return meta


def build_cache(data_dir: Path, long_side: int = 1536, workers: int = os.cpu_count()) -> Path:
    """Build (or complete) ``cache_<long_side>/`` from ``images/``, ``masks_box/`` and ``boxes.json``."""
    data_dir = Path(data_dir)
    cache = data_dir / f"cache_{long_side}"
    (cache / "images").mkdir(parents=True, exist_ok=True)
    (cache / "masks_box").mkdir(parents=True, exist_ok=True)
    boxes = json.loads((data_dir / "boxes.json").read_text())
    ids = sorted(boxes)
    workers = max(1, min(workers or 1, len(ids) or 1))
    chunks = [ids[k::workers] for k in range(workers)]
    if workers == 1:
        parts = [_cache_chunk(str(data_dir), str(cache), chunks[0], long_side)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_cache_chunk, [str(data_dir)] * workers, [str(cache)] * workers, chunks,
                                  [long_side] * workers))
    meta = {k: v for part in parts for k, v in part.items()}

    scaled = {}
    for image_id, items in boxes.items():
        s = meta[image_id]["scale"]
        cw, ch = meta[image_id]["cache"]
        scaled[image_id] = [{
            "box_id": b["box_id"],
            "xmin": max(0, math.floor(b["xmin"] * s)), "ymin": max(0, math.floor(b["ymin"] * s)),
            "xmax": min(cw, math.ceil(b["xmax"] * s)), "ymax": min(ch, math.ceil(b["ymax"] * s)),
        } for b in items]
    (cache / "boxes.json").write_text(json.dumps(scaled, indent=1, sort_keys=True) + "\n")
    (cache / "meta.json").write_text(json.dumps(dict(sorted(meta.items())), indent=1) + "\n")
    return cache

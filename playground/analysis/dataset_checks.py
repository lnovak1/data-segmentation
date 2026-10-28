"""Dataset facts behind docs/findings/2026-10-27-dataset-and-source-facts.md.

Reads the real image sizes from the JPEG headers (the XML <size> is not trusted) and the boxes from
the Pascal VOC XMLs, then prints: image sizes, lesion box sizes, how close boxes get to the edges,
what centred crops to a common width would cut, and the accounting of the chosen transform
(centre crop 1920x1280, scale 0.6 to 1152x768, boxes rounded outward so a lesion never shrinks).

Usage, from playground/:  .venv/Scripts/python.exe -I analysis/dataset_checks.py dataset
"""
import math
import struct
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

CROP_W, CROP_H, SCALE = 1920, 1280, 0.6
OUT_W, OUT_H = 1152, 768
SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def jpeg_size(path: Path) -> tuple[int, int]:
    """(width, height) from the first start-of-frame marker, without decoding the image."""
    with path.open("rb") as f:
        if f.read(2) != b"\xff\xd8":
            raise ValueError(f"{path}: not a JPEG")
        while True:
            b = f.read(1)
            while b == b"\xff":
                b = f.read(1)
            if b[0] in SOF_MARKERS:
                _, height, width = struct.unpack(">BHH", f.read(7)[2:7])
                return width, height
            (length,) = struct.unpack(">H", f.read(2))
            f.seek(length - 2, 1)
            if f.read(1) != b"\xff":
                raise ValueError(f"{path}: corrupt marker stream")


def load(dataset: Path) -> list[tuple[str, int, int, list[tuple[int, int, int, int]]]]:
    """[(image_id, width, height, boxes)], boxes as (xmin, ymin, xmax, ymax) with exclusive max."""
    records = []
    for xml in sorted((dataset / "Annotations").glob("*.xml")):
        w, h = jpeg_size(dataset / "JPEGImages" / f"{xml.stem}.jpg")
        boxes = [tuple(round(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
                 for b in ET.parse(xml).getroot().iter("bndbox")]
        records.append((xml.stem, w, h, boxes))
    return records


def pct(values: list[int], q: float) -> int:
    v = sorted(values)
    return v[min(len(v) - 1, int(q / 100 * len(v)))]


def main(dataset: Path) -> None:
    records = load(dataset)
    real = [(i, w, h, [b for b in bs if b[2] > b[0] and b[3] > b[1]]) for i, w, h, bs in records]
    n_raw = sum(len(bs) for *_, bs in records)
    n_real = sum(len(bs) for *_, bs in real)
    print(f"images {len(records)}, boxes {n_raw}, zero-area boxes {n_raw - n_real}, "
          f"images without boxes {sum(not bs for *_, bs in records)}")
    for i, _, _, bs in records:
        for k, b in enumerate(bs):
            if not (b[2] > b[0] and b[3] > b[1]):
                print(f"  zero-area: {i} b{k:02d} {b}")

    print("\n== real sizes (JPEG headers)")
    for (w, h), n in Counter((w, h) for _, w, h, _ in records).most_common():
        print(f"{n:5d}  {w}x{h}  w%32={w % 32}")

    print("\n== box sizes at full resolution (px)")
    ws = [b[2] - b[0] for *_, bs in real for b in bs]
    hs = [b[3] - b[1] for *_, bs in real for b in bs]
    for q in (1, 5, 50, 95):
        print(f"p{q:<3d} w={pct(ws, q):4d}  h={pct(hs, q):4d}  shorter side={pct([min(a, b) for a, b in zip(ws, hs)], q):4d}")
    print(f"max  w={max(ws):4d}  h={max(hs):4d}")

    print("\n== closest box to each edge, per size group (px)")
    groups: dict[tuple[int, int], list] = {}
    for _, w, h, bs in real:
        groups.setdefault((w, h), []).extend(bs)
    for (w, h), bs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"{w}x{h}: left={min(b[0] for b in bs)} right={min(w - b[2] for b in bs)} "
              f"top={min(b[1] for b in bs)} bottom={min(h - b[3] for b in bs)}")

    print("\n== centred crop to a common width x 1280")
    for tw in (2304, 2048, 1920, 1792):
        cut, margin = 0, math.inf
        for _, w, h, bs in real:
            x0 = max(0, (w - tw) // 2)
            x1 = x0 + min(w, tw)
            for b in bs:
                cut += b[0] < x0 or b[2] > x1
                margin = min(margin, b[0] - x0, x1 - b[2])
        narrower = sum(w < tw for _, w, _, _ in real)
        print(f"{tw}: boxes cut={cut}  closest box to the new edge={margin}px  images narrower={narrower}")

    print(f"\n== chosen transform: centre crop {CROP_W}x{CROP_H}, scale {SCALE} to {OUT_W}x{OUT_H}")
    kept, sides, nested = 0, [], []
    for i, w, h, bs in real:
        cx, cy = (w - CROP_W) // 2, (h - CROP_H) // 2
        scaled = []
        for b in bs:
            x0, y0, x1, y1 = b[0] - cx, b[1] - cy, b[2] - cx, b[3] - cy
            if x0 < 0 or y0 < 0 or x1 > CROP_W or y1 > CROP_H:
                print(f"  crosses the crop edge: {i} {b}")
                continue
            s = (math.floor(x0 * SCALE), math.floor(y0 * SCALE), math.ceil(x1 * SCALE), math.ceil(y1 * SCALE))
            if s[0] < 0 or s[1] < 0 or s[2] > OUT_W or s[3] > OUT_H or s[2] <= s[0] or s[3] <= s[1]:
                print(f"  lost by scaling: {i} {b} -> {s}")
                continue
            scaled.append(s)
            sides.append(min(s[2] - s[0], s[3] - s[1]))
        kept += len(scaled)
        if len(scaled) > 1:  # boxes whose every pixel is also covered by another box
            cover = np.zeros((OUT_H, OUT_W), np.uint8)
            for x0, y0, x1, y1 in scaled:
                cover[y0:y1, x0:x1] += 1
            nested += [(i, k) for k, (x0, y0, x1, y1) in enumerate(scaled) if (cover[y0:y1, x0:x1] > 1).all()]
    print(f"boxes kept {kept} of {n_real} real ({n_raw} in the XMLs)")
    print(f"shorter side after scaling: min={min(sides)} p1={pct(sides, 1)} p5={pct(sides, 5)} median={pct(sides, 50)} px")
    print(f"boxes fully covered by other boxes (not separable in the union mask): {len(nested)} {nested}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

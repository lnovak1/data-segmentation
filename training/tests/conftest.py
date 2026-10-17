"""Shared pytest fixtures: small synthetic stand-ins for the CariesXrays archives.

Real data is never needed by the unit tests. ``synthetic_archives`` builds two zip files
with the same member layout as ``base2/`` and a handful of deliberately awkward cases.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

W, H = 200, 100

# id -> (xml width override or None, list of (xmin, ymin, xmax, ymax))
_SYNTHETIC = {
    "000001": (None, [(20, 20, 50, 50), (120, 30, 160, 70)]),
    "000002": (260, [(60, 10, 90, 40)]),
    "000003": (None, [(170, 40, 230, 80)]),
    "000004": (None, []),
    "000005": (None, [(50, 10, 50, 30), (100, 20, 130, 60)]),
    "000006": (None, [(20, 20, 50, 50)]),
}


def _pixels(image_id: str) -> np.ndarray:
    """Seeded gray texture with a dark rectangle at each (valid, in-bounds part of a) box."""
    seed_id = "000001" if image_id == "000006" else image_id  # 000006 is a pixel copy of 000001
    rng = np.random.default_rng(int(seed_id))
    img = rng.integers(90, 200, size=(H, W), dtype=np.uint8)
    for xmin, ymin, xmax, ymax in _SYNTHETIC[seed_id][1]:
        img[max(0, ymin):min(H, ymax), max(0, xmin):min(W, xmax)] = 30
    return img


def _xml(image_id: str) -> bytes:
    width, boxes = _SYNTHETIC[image_id]
    objects = "".join(
        f"<object><name>Decay</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin>"
        f"<xmax>{c}</xmax><ymax>{d}</ymax></bndbox></object>" for a, b, c, d in boxes)
    return (f"<annotation><filename>{image_id}.jpg</filename><size><width>{width or W}</width>"
            f"<height>{H}</height><depth>3</depth></size><segmented>0</segmented>{objects}"
            f"</annotation>").encode()


@pytest.fixture
def synthetic_archives(tmp_path: Path) -> Path:
    """A folder with ``JPEGImages.zip`` and ``Annotations.zip`` shaped like ``base2/``."""
    root = tmp_path / "base2"
    root.mkdir()
    with zipfile.ZipFile(root / "JPEGImages.zip", "w") as jz, \
            zipfile.ZipFile(root / "Annotations.zip", "w") as az:
        for image_id in _SYNTHETIC:
            gray = _pixels(image_id)
            buf = io.BytesIO()
            Image.fromarray(np.stack([gray] * 3, axis=-1), "RGB").save(buf, "JPEG", quality=95)
            jz.writestr(f"JPEGImages/{image_id}.jpg", buf.getvalue())
            az.writestr(f"Annotations/{image_id}.xml", _xml(image_id))
        jz.writestr("JPEGImages/../evil.jpg", b"not an image")
        jz.writestr("JPEGImages/readme.txt", b"ignore me")
        jz.writestr("__MACOSX/JPEGImages/._000001.jpg", b"resource fork")
    return root

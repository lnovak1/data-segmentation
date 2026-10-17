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


@pytest.fixture
def extracted(synthetic_archives: Path, tmp_path: Path) -> Path:
    """``extract_dataset`` run on the synthetic archives; returns the output data folder."""
    from dentseg.data.extract import extract_dataset

    out = tmp_path / "extracted"
    extract_dataset(synthetic_archives, out, workers=1)
    return out


@pytest.fixture
def synthetic_dataset(extracted: Path) -> Path:
    """A complete data folder: extracted images, one group per image, splits and a 128-px cache.

    Splits: 2 test, 1 val, 3 train (``make_splits(n_test=2, n_val=1, n_priority=1)``).
    """
    import json

    from dentseg.data.cache import build_cache
    from dentseg.data.splits import make_splits

    boxes = json.loads((extracted / "boxes.json").read_text())
    groups = {i: f"g{k:05d}" for k, i in enumerate(sorted(boxes))}
    (extracted / "groups.json").write_text(json.dumps(groups))
    splits = make_splits(groups, {i: len(b) for i, b in boxes.items()}, n_test=2, n_val=1, n_priority=1)
    (extracted / "splits.json").write_text(json.dumps(splits))
    build_cache(extracted, long_side=128, workers=1)
    return extracted


# Shapes of the official Celo2 MLP weights (amoudgl/celo2 theta.state, "ff_mod_stack/~").
CELO2_SHAPES = {
    **{f"w0__{i}": (1, 8) for i in (0, 1, 2, 4, 6, 8)},
    **{f"w0__{i}": (3, 8) for i in (3, 5, 7, 9, 10, 11, 12, 13)},
    "b0": (8,), "w1": (8, 8), "b1": (8,), "w2": (8, 3), "b2": (3,),
}


@pytest.fixture
def fake_theta() -> dict:
    """Seeded random tensors with the official Celo2 weight shapes, so tests stay offline."""
    import torch

    g = torch.Generator().manual_seed(1234)
    return {k: torch.randn(s, generator=g) * 0.3 for k, s in CELO2_SHAPES.items()}


REPO_ROOT = Path(__file__).resolve().parents[2]


def _train_synthetic(data_root: Path, tmp_path: Path, extra=()) -> Path:
    from dentseg.config import load_config
    from dentseg.train import train

    cfg = load_config(REPO_ROOT / "training/configs/base.yaml", REPO_ROOT / "training/configs/optim/adamw.yaml", [
        f"data.root={data_root}", "data.cache=cache_128", "data.crop=32", "train.epochs=1", "train.batch_size=2",
        "train.num_workers=0", "train.device=cpu", "model.encoder_weights=null",
        f"output.runs_dir={tmp_path / 'runs'}", f"output.results_dir={tmp_path / 'results'}", *extra])
    run_dir = tmp_path / "runs" / "smoke" / "adamw" / "run"
    train(cfg, run_dir, "smoke")
    return run_dir


@pytest.fixture
def trained_run(synthetic_dataset: Path, tmp_path: Path) -> Path:
    """A finished 1-epoch AdamW run (with ``best.pt``) on the synthetic dataset."""
    return _train_synthetic(synthetic_dataset, tmp_path)


def write_coco_export(path: Path, data_root: Path, done_keys: list[str]) -> Path:
    """A minimal annotator COCO export: one 'Cárie' rectangle per done image, at full resolution."""
    import json

    import numpy as np
    from PIL import Image
    from pycocotools import mask as mask_utils

    images, anns = [], []
    for k, key in enumerate(done_keys):
        with Image.open(data_root / "images" / f"{key}.png") as im:
            w, h = im.size
        m = np.zeros((h, w), np.uint8, order="F")
        m[20:50, 20:50] = 1
        rle = mask_utils.encode(np.asfortranarray(m))
        rle["counts"] = rle["counts"].decode()
        images.append({"id": k + 1, "file_name": f"{key}.png", "width": w, "height": h, "image_key": key,
                       "status": "done", "reference_boxes": []})
        anns.append({"id": 100 + k, "image_id": k + 1, "category_id": 1, "segmentation": rle, "area": 900,
                     "bbox": [20, 20, 30, 30], "iscrowd": 0, "attributes": {"unsure": False, "source": "box"}})
    path.write_text(json.dumps({"info": {"scope": "finished"}, "categories": [{"id": 1, "name": "Cárie"}],
                                "images": images, "annotations": anns}), encoding="utf-8")
    return path


@pytest.fixture
def trained_run_with_expert(synthetic_dataset: Path, tmp_path: Path) -> Path:
    """Like ``trained_run`` but its config names a COCO export with one done *test* image."""
    import json

    test_ids = json.loads((synthetic_dataset / "splits.json").read_text())["test"]
    coco = write_coco_export(tmp_path / "export.json", synthetic_dataset, test_ids[:1])
    return _train_synthetic(synthetic_dataset, tmp_path, [f"eval.expert_coco={coco}",
                                                          'eval.expert_label_map={"Cárie": "decay"}'])

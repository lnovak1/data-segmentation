"""A tiny synthetic COCO 2017 in the real file layout, for tests that must not touch the network.

``make_tiny_coco(dest)`` writes small JPEGs to ``dest/server/<split>/`` (served through ``file://`` URLs, so
``download_images`` runs offline) and ``dest/server/annotations_trainval2017.zip`` holding
``annotations/instances_{train,val}2017.json``. The images cover every case the pipeline must handle:
three sizes, person polygons, crowd RLEs, a non-person category, images without people, an image without
any annotation, grayscale, CMYK and EXIF-rotated JPEGs, and near-duplicate pairs (a resized, re-encoded
copy, within train and across train/val).
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

SIZES = ((80, 60), (60, 80), (96, 64))  # (width, height)
PERSON, BICYCLE = 1, 2


@dataclass
class TinyCoco:
    root: Path
    server: Path
    annotations_zip: Path
    train_json: Path
    val_json: Path
    train_ids: list[str]
    val_ids: list[str]
    near_duplicates: list[tuple[str, str]]
    special_ids: dict[str, str]
    split_of: dict[str, str] = field(default_factory=dict)
    # (train id, val id) photos "uploaded together": Flickr ids 3 apart; every other image is 1e8 ids from the next
    bursts: list[tuple[str, str]] = field(default_factory=list)
    # (train B, train A, val T): ids 1.5 million apart in a row, so B reaches T only through A (2 million max gap)
    chain: tuple[str, str, str] = ("", "", "")

    @property
    def annotations_url(self) -> str:
        return self.annotations_zip.as_uri()

    def path_of(self, image_id: str) -> Path:
        return self.server / self.split_of[image_id] / f"{image_id}.jpg"


def _image(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """Smooth random structure (so near-copies keep their perceptual hash) plus mild noise."""
    coarse = rng.integers(0, 256, (4, 4, 3)).astype(np.uint8)
    base = np.asarray(Image.fromarray(coarse).resize((w, h), Image.Resampling.BICUBIC), np.float32)
    return np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)


def _box_polygon(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


def _crowd_rle(w: int, h: int, x0: int, y0: int, x1: int, y1: int) -> dict:
    """Uncompressed (column-major) RLE of a rectangle, as COCO stores crowd regions."""
    m = np.zeros((h, w), np.uint8)
    m[y0:y1, x0:x1] = 1
    flat = m.flatten(order="F")
    counts, current, run = [], 0, 0
    for v in flat:
        if v == current:
            run += 1
        else:
            counts.append(run)
            current, run = v, 1
    counts.append(run)
    return {"counts": [int(c) for c in counts], "size": [h, w]}


def make_tiny_coco(dest: Path, n_train: int = 60, n_val: int = 12, seed: int = 0) -> TinyCoco:
    dest = Path(dest)
    server = dest / "server"
    rng = np.random.default_rng(seed)
    docs = {
        s: {
            "images": [],
            "annotations": [],
            "categories": [{"id": PERSON, "name": "person"}, {"id": BICYCLE, "name": "bicycle"}],
        }
        for s in ("train2017", "val2017")
    }
    split_of: dict[str, str] = {}
    ann_id = 1
    pixels: dict[str, np.ndarray] = {}

    def add(
        split: str,
        num: int,
        arr: np.ndarray,
        *,
        persons: int,
        crowd: bool,
        other: bool,
        mode: str = "RGB",
        exif6: bool = False,
        quality: int = 92,
    ) -> str:
        nonlocal ann_id
        image_id = f"{num:012d}"
        h, w = arr.shape[:2]
        path = server / split / f"{image_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        im = Image.fromarray(arr)
        im = im.convert(mode) if mode != "RGB" else im
        if exif6:
            exif = Image.Exif()
            exif[0x0112] = 6  # "rotate 90° clockwise to display": must be ignored, annotations use stored pixels
            im.save(path, quality=quality, exif=exif)
        else:
            im.save(path, quality=quality)
        docs[split]["images"].append(
            {
                "id": num,
                "file_name": f"{image_id}.jpg",
                "coco_url": path.as_uri(),
                "flickr_url": f"http://farm1.staticflickr.com/1/{num * 10**8}_0123abcd_z.jpg",
                "height": h,
                "width": w,
            }
        )
        for k in range(persons):
            x0, y0 = 4 + 10 * k, 6 + 5 * k
            x1, y1 = min(w - 1, x0 + w // 3), min(h - 1, y0 + h // 2)
            docs[split]["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": num,
                    "category_id": PERSON,
                    "iscrowd": 0,
                    "segmentation": _box_polygon(x0, y0, x1, y1),
                    "area": float((x1 - x0) * (y1 - y0)),
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                }
            )
            ann_id += 1
        if crowd:  # overlaps the first person box, so "person overrides crowd" can be tested
            x0, y0, x1, y1 = 2, 2, w // 2, h // 2
            docs[split]["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": num,
                    "category_id": PERSON,
                    "iscrowd": 1,
                    "segmentation": _crowd_rle(w, h, x0, y0, x1, y1),
                    "area": float((x1 - x0) * (y1 - y0)),
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                }
            )
            ann_id += 1
        if other:
            docs[split]["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": num,
                    "category_id": BICYCLE,
                    "iscrowd": 0,
                    "segmentation": _box_polygon(w - 20, h - 20, w - 4, h - 4),
                    "area": 256.0,
                    "bbox": [w - 20, h - 20, 16, 16],
                }
            )
            ann_id += 1
        split_of[image_id] = split
        pixels[image_id] = arr
        return image_id

    special: dict[str, str] = {}
    train_ids, val_ids = [], []
    for i in range(n_train):
        w, h = SIZES[i % 3]
        persons = 0 if i % 3 == 0 else 1 + i % 2
        kwargs = {"persons": persons, "crowd": i in (4, 5), "other": i % 4 == 0}
        if i == 1:
            kwargs |= {"mode": "L"}
        if i == 2:
            kwargs |= {"mode": "CMYK"}
        if i == 7:
            kwargs |= {"exif6": True}
        if i == 3:
            kwargs = {"persons": 0, "crowd": False, "other": False}
        train_ids.append(add("train2017", i + 1, _image(rng, w, h), **kwargs))
    special |= {"grayscale": train_ids[1], "cmyk": train_ids[2], "exif6": train_ids[7], "crowd": train_ids[4]}
    for i in range(n_val):
        w, h = SIZES[i % 3]
        val_ids.append(add("val2017", 100001 + i, _image(rng, w, h), persons=i % 2, crowd=False, other=False))

    def copy_of(src: str, split: str, num: int) -> str:
        small = np.asarray(
            Image.fromarray(pixels[src]).resize(
                (int(pixels[src].shape[1] * 0.8), int(pixels[src].shape[0] * 0.8)), Image.Resampling.BILINEAR
            )
        )
        return add(split, num, small, persons=1, crowd=False, other=False, quality=60)

    dup_train = copy_of(train_ids[10], "train2017", n_train + 1)
    train_ids.append(dup_train)
    dup_val = copy_of(train_ids[11], "val2017", 100001 + n_val)
    val_ids.append(dup_val)
    # one image without any annotation at all (COCO has ~1% of these)
    no_ann = f"{n_train + 2:012d}"
    w, h = SIZES[0]
    path = server / "train2017" / f"{no_ann}.jpg"
    Image.fromarray(_image(rng, w, h)).save(path)
    docs["train2017"]["images"].append(
        {"id": n_train + 2, "file_name": f"{no_ann}.jpg", "coco_url": path.as_uri(), "height": h, "width": w}
    )
    split_of[no_ann] = "train2017"
    train_ids.append(no_ann)
    special["no_annotations"] = no_ann

    bursts = list(zip(train_ids[:5], val_ids[:5], strict=True))
    entry = {im["id"]: im for im in docs["val2017"]["images"]}
    for t, v in bursts:
        entry[int(v)]["flickr_url"] = f"http://farm1.staticflickr.com/1/{int(t) * 10**8 + 3}_0123abcd_z.jpg"
    chain = (train_ids[6], train_ids[5], val_ids[5])
    train_entry = {im["id"]: im for im in docs["train2017"]["images"]}
    a_id = int(chain[1]) * 10**8
    train_entry[int(chain[0])]["flickr_url"] = f"http://farm1.staticflickr.com/1/{a_id - 1_500_000}_0123abcd_z.jpg"
    entry[int(chain[2])]["flickr_url"] = f"http://farm1.staticflickr.com/1/{a_id + 1_500_000}_0123abcd_z.jpg"

    ann_dir = dest / "build" / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    for split in docs:
        (ann_dir / f"instances_{split}.json").write_text(json.dumps(docs[split]))
    zip_path = server / "annotations_trainval2017.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for split in docs:
            z.write(ann_dir / f"instances_{split}.json", f"annotations/instances_{split}.json")
    return TinyCoco(
        root=dest,
        server=server,
        annotations_zip=zip_path,
        train_json=ann_dir / "instances_train2017.json",
        val_json=ann_dir / "instances_val2017.json",
        train_ids=train_ids,
        val_ids=val_ids,
        near_duplicates=[(train_ids[10], dup_train), (train_ids[11], dup_val)],
        special_ids=special,
        split_of=split_of,
        bursts=bursts,
        chain=chain,
    )


def build_tiny_manifest(tiny: TinyCoco, images_dir: Path, pool_size: int = 48, n_folds: int = 5, seed: int = 0):
    """A valid manifest over ``tiny`` (downloading its images into ``images_dir``), built with the same pieces
    the real build uses: person-area bins, the seeded pool, near-duplicate groups and drops, grouped folds."""
    from segstudy.data.coco import CocoIndex, download_images, person_fraction, person_label
    from segstudy.data.manifest import (
        Manifest,
        groups_from_links,
        make_folds,
        person_bins,
        sample_pool,
        validate_manifest,
    )
    from segstudy.hashing import sha256_file

    train = CocoIndex.from_json(tiny.train_json, "train2017")
    val = CocoIndex.from_json(tiny.val_json, "val2017")
    shas = download_images([*train.images.values(), *val.images.values()], images_dir, workers=4)
    fractions = {i: person_fraction(person_label(train, i)) for i in train.images}
    bins, m = person_bins(fractions)
    pool = sample_pool(bins, pool_size, seed)
    test_dups = {a: b for a, b in tiny.near_duplicates if a in train.images and b in val.images and a in pool}
    pool = [i for i in pool if i not in test_dups]
    links = [(a, b) for a, b in tiny.near_duplicates if a in pool and b in pool]
    groups = groups_from_links(pool, links)
    folds = make_folds(pool, bins, groups, n_folds, seed)
    members: dict[str, list[str]] = {}
    for i, g in groups.items():
        members.setdefault(g, []).append(i)
    manifest = Manifest(
        version=1,
        created="2026-11-07T00:00:00Z",
        git_commit="0" * 40,
        params={"pool_size": pool_size, "pool_seed": seed, "n_folds": n_folds, "median_person_fraction": m},
        annotations_sha256=sha256_file(tiny.annotations_zip),
        test=tuple(sorted(val.images)),
        pool=tuple(pool),
        dropped_test_duplicates=test_dups,
        groups={g: tuple(sorted(v)) for g, v in members.items() if len(v) > 1},
        folds=tuple(tuple(f) for f in folds),
        counts={"pool": len(pool), "test": len(val.images)},
        sha256={i: shas[i] for i in (*pool, *val.images)},
    )
    validate_manifest(manifest, links)
    return manifest, {"train2017": train, "val2017": val}

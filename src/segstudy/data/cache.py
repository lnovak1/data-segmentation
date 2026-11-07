"""The preprocessed cache: every manifest image resized, padded and labelled once (spec §5.7; D09).

**Preprocessing.** The long side is resized to ``size`` (512) — Pillow ``BOX`` (area averaging) when
shrinking, bilinear in the rare case of enlarging — and the label with nearest neighbour; then image and
label are padded at the bottom and right to ``size × size``. Padding is 0 in the image and **255 (ignore)**
in the label, so it never counts as background. One shape for every image means one compilation for
training and one for evaluation.

**Bound to one manifest** (spec §5.5, row 9). :func:`build_cache` checks every image's SHA-256 against the
manifest and its pixel size against the annotation's ``height``/``width`` before writing anything, and
records the manifest's SHA-256 in ``cache.json``; :meth:`Cache.open` refuses a cache built from another
manifest.

Arrays are uint8 ``.npy`` files read as memory maps: ``images_<split>.npy`` N×S×S×3 and
``labels_<split>.npy`` N×S×S, for ``split`` ``pool`` and ``test``, rows in manifest order.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from segstudy.data.coco import IGNORE, CocoIndex, load_rgb, person_label
from segstudy.data.manifest import Manifest
from segstudy.hashing import sha256_file

SPLITS = ("pool", "test")


class CacheError(Exception):
    """The cache cannot be built from these files, or belongs to another manifest."""


def resize_pad(rgb: np.ndarray, label: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Long side → ``size`` (BOX shrink / bilinear grow; label nearest), padded bottom/right: image 0, label 255."""
    h, w = label.shape
    scale = size / max(h, w)
    nw, nh = max(1, min(size, round(w * scale))), max(1, min(size, round(h * scale)))
    resample = Image.Resampling.BOX if scale < 1 else Image.Resampling.BILINEAR
    small = np.asarray(Image.fromarray(rgb).resize((nw, nh), resample))
    small_label = np.asarray(Image.fromarray(label).resize((nw, nh), Image.Resampling.NEAREST))
    img = np.zeros((size, size, 3), np.uint8)
    lab = np.full((size, size), IGNORE, np.uint8)
    img[:nh, :nw] = small
    lab[:nh, :nw] = small_label
    return img, lab


def _index_of(image_id: str, indexes: Mapping[str, CocoIndex]) -> CocoIndex:
    for index in indexes.values():
        if image_id in index.images:
            return index
    raise CacheError(f"image {image_id}: in no COCO index")


def build_cache(
    m: Manifest,
    manifest_sha: str,
    indexes: Mapping[str, CocoIndex],
    images_dir: Path,
    out_dir: Path,
    size: int,
    workers: int = 8,
) -> Path:
    """Write the cache of manifest ``m`` into ``out_dir`` and return it; ``cache.json`` is written last."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cache.json").unlink(missing_ok=True)  # a half-built cache must never look finished
    order = {"pool": list(m.pool), "test": list(m.test)}

    def check(image_id: str) -> None:
        index = _index_of(image_id, indexes)
        im = index.images[image_id]
        path = Path(images_dir) / im.split / im.file_name
        if not path.exists():
            raise CacheError(f"image {image_id}: missing file {path}")
        sha = sha256_file(path)
        if sha != m.sha256[image_id]:
            raise CacheError(f"image {image_id}: sha256 {sha} != manifest {m.sha256[image_id]}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check, [i for ids in order.values() for i in ids]))

    hashes: dict[str, str] = {}
    for split in SPLITS:
        ids = order[split]
        names = (f"images_{split}.npy", f"labels_{split}.npy")
        tmp = [out_dir / (n + ".tmp") for n in names]
        images = np.lib.format.open_memmap(tmp[0], "w+", np.uint8, (len(ids), size, size, 3))
        labels = np.lib.format.open_memmap(tmp[1], "w+", np.uint8, (len(ids), size, size))

        def fill(row: int, image_id: str, images: np.ndarray = images, labels: np.ndarray = labels) -> None:
            index = _index_of(image_id, indexes)
            im = index.images[image_id]
            rgb = load_rgb(Path(images_dir) / im.split / im.file_name)
            if rgb.shape[:2] != (im.height, im.width):
                raise CacheError(
                    f"image {image_id}: file is {rgb.shape[1]}×{rgb.shape[0]}, annotation says {im.width}×{im.height}"
                )
            images[row], labels[row] = resize_pad(rgb, person_label(index, image_id), size)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fill, range(len(ids)), ids))
        images.flush()
        labels.flush()
        del images, labels
        for t, n in zip(tmp, names, strict=True):
            os.replace(t, out_dir / n)
            hashes[n] = sha256_file(out_dir / n)

    meta = {"manifest_sha256": manifest_sha, "size": size, "order": order, "sha256": hashes}
    (out_dir / "cache.json.tmp").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    os.replace(out_dir / "cache.json.tmp", out_dir / "cache.json")
    return out_dir


class Cache:
    """A finished cache, memory-mapped read-only."""

    def __init__(self, path: Path, meta: dict[str, Any]) -> None:
        self.path = Path(path)
        self.meta = meta
        self.size: int = meta["size"]
        self.order: dict[str, list[str]] = meta["order"]
        self.images = {s: np.load(self.path / f"images_{s}.npy", mmap_mode="r") for s in SPLITS}
        self.labels = {s: np.load(self.path / f"labels_{s}.npy", mmap_mode="r") for s in SPLITS}
        self._row = {s: {image_id: r for r, image_id in enumerate(self.order[s])} for s in SPLITS}

    @classmethod
    def open(cls, cache_dir: Path, manifest_sha: str) -> Cache:
        """Open ``cache_dir``; refuse it unless it was built from the manifest with SHA-256 ``manifest_sha``."""
        meta_path = Path(cache_dir) / "cache.json"
        if not meta_path.exists():
            raise CacheError(f"{cache_dir}: no cache.json (not built, or the build did not finish)")
        meta = json.loads(meta_path.read_text())
        if meta["manifest_sha256"] != manifest_sha:
            raise CacheError(
                f"{cache_dir}: built from manifest {meta['manifest_sha256']}, not {manifest_sha}; "
                "run the prepare stage for this manifest"
            )
        return cls(Path(cache_dir), meta)

    def rows(self, split: str, ids: Sequence[str]) -> np.ndarray:
        """Row positions of ``ids`` in ``split``'s arrays; :class:`CacheError` names any id not in that split."""
        lookup = self._row[split]
        missing = [i for i in ids if i not in lookup]
        if missing:
            raise CacheError(f"not in the cache's {split} split: {', '.join(missing[:10])}")
        return np.array([lookup[i] for i in ids], np.int64)

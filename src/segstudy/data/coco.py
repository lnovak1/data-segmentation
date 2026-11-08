"""COCO 2017 cast as binary person segmentation (spec §5.1; decisions D03, D04).

**Target.** For each image, the union of its ``person`` instance masks with ``iscrowd = 0`` is the
foreground (label 1); every other pixel is background (0).

**Ignore (255).** Person regions with ``iscrowd = 1`` are coarse outlines of a group; scoring a careful
prediction against them would punish it, so they count in neither loss nor metrics. A pixel inside both a
crowd region and a non-crowd person mask is labelled person: the instance outline is the precise one.

**Negatives.** COCO annotates every instance of its 80 categories, so an image without a person annotation
(including the ~1% with no annotation at all) contains no person and stays in as a negative.

**Pixels.** Annotations refer to the image as stored, so images are loaded without applying any EXIF
orientation; grayscale and CMYK files are converted to RGB.

Images are fetched one by one from each entry's ``coco_url`` (only the ~25k the manifest uses), checked by
SHA-256, and written atomically.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import urllib.request
import warnings
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from segstudy.hashing import sha256_file

IGNORE = 255
PERSON_CATEGORY_ID = 1
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANNOTATIONS_ZIP = "annotations_trainval2017.zip"


class CocoError(Exception):
    """A COCO file is missing, unreadable or not the one the manifest pinned."""


_FLICKR_PHOTO = re.compile(r"/(\d+)_[0-9a-f]+(?:_[a-z])?\.jpg$")


def flickr_photo_id(url: str | None) -> int | None:
    """The Flickr photo id in a static-farm URL (``…/<server>/<photo id>_<secret>_z.jpg``), or ``None``.

    Flickr numbers photos in upload order, so the id is the photo's place in the upload stream (D35)."""
    m = _FLICKR_PHOTO.search(url or "")
    return int(m.group(1)) if m else None


@dataclass(frozen=True)
class CocoImage:
    """One image entry; ``id`` is COCO's integer id as 12 zero-padded digits (its file name stem);
    ``flickr_id`` is its Flickr photo id (``None`` if the entry has no ``flickr_url``)."""

    id: str
    file_name: str
    coco_url: str
    height: int
    width: int
    split: str
    flickr_id: int | None = None


class CocoIndex:
    """The images of one split and their person annotations."""

    def __init__(self, split: str, images: dict[str, CocoImage], persons: dict[str, list[dict]]) -> None:
        self.split = split
        self.images = images
        self._persons = persons

    @classmethod
    def from_json(cls, path: Path, split: str) -> CocoIndex:
        doc = json.loads(Path(path).read_text())
        images = {
            f"{im['id']:012d}": CocoImage(
                f"{im['id']:012d}",
                im["file_name"],
                im["coco_url"],
                im["height"],
                im["width"],
                split,
                flickr_photo_id(im.get("flickr_url")),
            )
            for im in doc["images"]
        }
        persons: dict[str, list[dict]] = {}
        for ann in doc["annotations"]:
            if ann["category_id"] == PERSON_CATEGORY_ID:
                persons.setdefault(f"{ann['image_id']:012d}", []).append(ann)
        return cls(split, images, persons)

    def person_annotations(self, image_id: str) -> list[dict]:
        """The image's person annotations (crowd and non-crowd); ``[]`` if it has none."""
        return self._persons.get(image_id, [])


def _decode(segmentation: list | dict, height: int, width: int) -> np.ndarray:
    """An annotation's mask as H×W bool, from polygons, uncompressed RLE or compressed RLE."""
    if isinstance(segmentation, list):
        rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation["counts"], list):
        rle = mask_utils.frPyObjects(segmentation, height, width)
    else:
        rle = segmentation
    with warnings.catch_warnings():
        # pycocotools' C extension trips NumPy 2's __array__(copy=...) deprecation; the decoded mask is unaffected.
        warnings.filterwarnings("ignore", message=r"__array__ implementation doesn't accept a copy keyword")
        return mask_utils.decode(rle).astype(bool)


def person_label(index: CocoIndex, image_id: str) -> np.ndarray:
    """uint8 H×W: 255 on crowd person regions, then 1 on non-crowd persons (overriding crowd), else 0 (D04)."""
    im = index.images[image_id]
    label = np.zeros((im.height, im.width), np.uint8)
    anns = index.person_annotations(image_id)
    for ann in anns:
        if ann["iscrowd"]:
            label[_decode(ann["segmentation"], im.height, im.width)] = IGNORE
    for ann in anns:
        if not ann["iscrowd"]:
            label[_decode(ann["segmentation"], im.height, im.width)] = 1
    return label


def person_fraction(label: np.ndarray) -> float:
    """Fraction of the image's pixels that are (non-crowd) person — the pool's stratification variable (D06)."""
    return float((label == 1).mean())


def load_rgb(path: Path) -> np.ndarray:
    """H×W×3 uint8 in the stored pixel grid: no EXIF rotation; grayscale and CMYK converted to RGB."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _download(url: str, target: Path, retries: int) -> None:
    """Fetch ``url`` to ``target`` atomically (temp file, then rename), retrying with back-off."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:
                expected = resp.headers.get("Content-Length")
                shutil.copyfileobj(resp, f)
            got = tmp.stat().st_size
            if expected is not None and got != int(expected):
                raise OSError(f"short read: {got} of {expected} bytes")  # a dropped connection: retried
            os.replace(tmp, target)
            return
        except OSError as e:  # URLError and socket errors are OSErrors
            if attempt == retries:
                tmp.unlink(missing_ok=True)
                raise CocoError(f"{url}: download failed after {retries + 1} attempts ({e})") from e
            time.sleep(0.5 * 2**attempt)


def _check_image(path: Path, im: CocoImage) -> str | None:
    """Why the file is not a whole image of the annotated size, or ``None``."""
    try:
        with Image.open(path) as x:
            x.load()  # decodes every byte: a truncated JPEG raises here
            size = x.size
    except (OSError, SyntaxError, ValueError) as e:
        return f"cannot be decoded ({e})"
    if size != (im.width, im.height):
        return f"is {size[0]}×{size[1]}, the annotation says {im.width}×{im.height}"
    return None


def fetch_annotations(dest: Path, url: str = ANNOTATIONS_URL) -> tuple[Path, str]:
    """``(folder with instances_{train,val}2017.json, SHA-256 of the zip)``; an existing zip is reused."""
    dest = Path(dest)
    zip_path = dest / ANNOTATIONS_ZIP
    if not zip_path.exists():
        _download(url, zip_path, retries=3)
    folder = dest / "annotations"
    wanted = [folder / f"instances_{s}.json" for s in ("train2017", "val2017")]
    if not all(p.exists() for p in wanted):
        with zipfile.ZipFile(zip_path) as z:
            for p in wanted:
                z.extract(f"annotations/{p.name}", dest)
    return folder, sha256_file(zip_path)


def download_images(
    images: Sequence[CocoImage],
    out_dir: Path,
    *,
    expected_sha256: Mapping[str, str] | None = None,
    workers: int = 16,
    retries: int = 3,
) -> dict[str, str]:
    """Download (or reuse) each image to ``out_dir/<split>/<file_name>``; return ``{id: SHA-256}``.

    A file already present with the expected hash is skipped; one with another hash is fetched again; a
    fresh download that still does not match raises :class:`CocoError` naming the id. Without an expected
    hash (while the manifest is built) a file must decode completely and have the annotated size: a truncated
    or wrong file is fetched again, and a source that is itself bad raises :class:`CocoError` naming the id.
    """
    out_dir = Path(out_dir)

    def one(im: CocoImage) -> tuple[str, str]:
        target = out_dir / im.split / im.file_name
        want = None if expected_sha256 is None else expected_sha256.get(im.id)
        if target.exists():
            sha = sha256_file(target)
            if (want is None and _check_image(target, im) is None) or sha == want:
                return im.id, sha
        _download(im.coco_url, target, retries)
        sha = sha256_file(target)
        if want is not None and sha != want:
            raise CocoError(f"image {im.id}: sha256 {sha} != manifest {want} ({im.coco_url})")
        if want is None:  # no hash to trust yet (the manifest is being built): the image itself must be whole
            problem = _check_image(target, im)
            if problem is not None:
                target.unlink(missing_ok=True)
                raise CocoError(f"image {im.id}: {problem} ({im.coco_url})")
        return im.id, sha

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, images))

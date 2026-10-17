"""Pascal VOC parsing and safe iteration over the CariesXrays zip archives.

CariesXrays (Chen et al., AAAI 2024) ships two archives: ``JPEGImages.zip`` with 6,000
panoramic X-rays and ``Annotations.zip`` with one Pascal VOC XML file per image, each
listing bounding boxes of the single class ``Decay``. There are no masks.

Two safety rules shape this module:

* **Only well-formed member names are read.** A member is used only if its whole name
  matches ``^JPEGImages/(\\d{6})\\.jpg$`` or ``^Annotations/(\\d{6})\\.xml$``. Path-traversal
  names (``../evil.jpg``), macOS resource forks (``__MACOSX/...``) and stray files are
  ignored, so nothing outside the expected layout can ever be opened or written.
* **The XML ``<size>`` is not trusted.** During planning we found 1,637 XMLs claiming a
  width of 2648 px for images that are really 2440, 2324 or 2444 px wide, while their
  boxes are already in the real image's coordinates. ``VocRecord`` therefore keeps the
  XML size only for reporting; callers clip boxes against the *decoded* image size.

Coordinates are rounded to the nearest integer (``round(float(text))``) because a few
files carry fractional values. ``xmax`` and ``ymax`` are treated as exclusive bounds, so a
box covers ``[ymin:ymax, xmin:xmax]`` in NumPy slicing.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

IMAGE_MEMBER = re.compile(r"^JPEGImages/(\d{6})\.jpg$")
XML_MEMBER = re.compile(r"^Annotations/(\d{6})\.xml$")


@dataclass(frozen=True)
class Box:
    """An axis-aligned lesion box in image pixels, with exclusive ``xmax``/``ymax``.

    ``box_id`` is ``f"{image_id}_b{k:02d}"`` where ``k`` is the box's order in the XML,
    so ids stay stable across re-runs and can be referenced by the annotator.
    """

    box_id: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int


@dataclass(frozen=True)
class VocRecord:
    """One parsed annotation file: the XML's claimed size and its raw (unclipped) boxes."""

    image_id: str
    xml_width: int
    xml_height: int
    boxes: tuple[Box, ...]


def iter_archive_members(zip_path: Path, pattern: re.Pattern) -> Iterator[tuple[str, str]]:
    """Yield ``(image_id, member_name)`` for every member whose full name matches ``pattern``.

    Members that do not match (unsafe or unexpected names) are skipped silently.
    """
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            match = pattern.fullmatch(name)
            if match:
                yield match.group(1), name


def _int(node: ET.Element, tag: str) -> int:
    text = node.findtext(tag)
    if text is None:
        raise ValueError(f"missing <{tag}>")
    return round(float(text))


def parse_voc_xml(xml_bytes: bytes, image_id: str) -> VocRecord:
    """Parse one VOC XML document into a :class:`VocRecord`, boxes in file order."""
    root = ET.fromstring(xml_bytes)
    size = root.find("size")
    width = _int(size, "width") if size is not None else 0
    height = _int(size, "height") if size is not None else 0
    boxes = []
    for k, obj in enumerate(root.iter("object")):
        bnd = obj.find("bndbox")
        if bnd is None:
            raise ValueError(f"{image_id}: object {k} has no <bndbox>")
        boxes.append(Box(f"{image_id}_b{k:02d}", _int(bnd, "xmin"), _int(bnd, "ymin"),
                         _int(bnd, "xmax"), _int(bnd, "ymax")))
    return VocRecord(image_id, width, height, tuple(boxes))


def clip_box(box: Box, width: int, height: int) -> Box | None:
    """Clip ``box`` to ``[0, width] × [0, height]``; return ``None`` if no area is left."""
    xmin, xmax = max(0, box.xmin), min(width, box.xmax)
    ymin, ymax = max(0, box.ymin), min(height, box.ymax)
    if xmax <= xmin or ymax <= ymin:
        return None
    return Box(box.box_id, xmin, ymin, xmax, ymax)

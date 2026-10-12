"""A tiny made-up dataset for the tests and for trying the annotator in a browser.

The annotator needs images (and, optionally, reference boxes and a priority queue) before
there is anything to look at. The real data, ``data/cariesxrays/``, is thousands of large
X-rays and is not on every machine, so ``make_dev_files`` writes a miniature of it in one
call::

    <dest>/images/img_a.png    300 x 200, grey
    <dest>/images/img_b.png    300 x 200, grey
    <dest>/images/img_c.jpg    300 x 200, colour (RGB)
    <dest>/boxes.json          three boxes: two on img_a, none on img_b, one on img_c
    <dest>/splits.json         the priority queue: img_c first, then img_a, then img_b

The two JSON files have exactly the format of the real ones (the "shared files" described in
the training study's design), so a project made from this folder behaves like a project made
from the real data. The tests build their projects from it (see ``tests/conftest.py``), and a
dev script can build one to open in the browser, so what the tests check and what a person
sees on screen are the same pictures.

The numbers are fixed on purpose. Other tests refer to "the box (50, 50, 100, 100) on img_a"
or "img_c is first in the queue", so changing a value here breaks them, and
``tests/test_devdata.py`` spells every one of them out.

Each picture is a smooth gradient with a faint diagonal hatching, and a dark rectangle (a
pretend lesion) in the middle of every box. The gradient runs in a different direction in each
image, and the lesions are not symmetric, so a flipped or shifted picture is easy to spot by
eye. ``splits.json`` has no ``val`` group, although the real queue order names one; code that
reads it must cope with a group that is listed in the order but missing from the file.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 300, 200

# Boxes as (xmin, ymin, xmax, ymax) in pixels, where xmax and ymax are exclusive: a box covers
# image[ymin:ymax, xmin:xmax]. That is how data/cariesxrays/boxes.json stores them.
_BOXES = {
    "img_a": [(50, 50, 100, 100), (150, 50, 200, 100)],
    "img_b": [],
    "img_c": [(10, 10, 40, 40)],
}

_SPLITS = {
    "test_expert_priority": ["img_c"],
    "test": ["img_c", "img_a"],
    "train": ["img_b"],
}


def make_dev_files(dest: Path, *, with_boxes: bool = True) -> Path:
    """Write the tiny dataset into ``dest`` (created if needed) and return ``dest``.

    The three images are always written. With ``with_boxes=True`` (the default) the folder
    also gets ``boxes.json`` and ``splits.json``; with ``False`` it holds only the images,
    which is what a project without boxes and without a queue file is made from.

    Calling it again on the same folder simply rewrites the files.
    """
    dest = Path(dest)
    images_dir = dest / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    Image.fromarray(_to_uint8(_picture("img_a"))).save(images_dir / "img_a.png")
    Image.fromarray(_to_uint8(_picture("img_b"))).save(images_dir / "img_b.png")

    # A warm tint: red a little brighter than the grey, blue a little darker. The tint is added
    # (not multiplied) so the picture's brightness stays about the same as the grey ones.
    grey = _picture("img_c")
    warm = np.stack([grey + 25, grey, grey - 35], axis=-1)
    Image.fromarray(_to_uint8(warm)).save(images_dir / "img_c.jpg", quality=95)

    if with_boxes:
        _write_json(dest / "boxes.json", _boxes_json())
        _write_json(dest / "splits.json", _SPLITS)
    return dest


def _picture(image_id: str) -> np.ndarray:
    """Return the grey values of one picture as a float array of shape (HEIGHT, WIDTH).

    The background climbs from 100 (dark) to 210 (light) in a direction that depends on the
    image: left to right for img_a, top to bottom for img_b and corner to corner for img_c.
    A hatching of thin diagonal stripes adds 0 or 6 so the picture has some fine detail to
    look at when zoomed in. Finally the middle of each box (the box shrunk by a fifth on every
    side) is darkened to 35 % of its brightness: the pretend lesion.

    The background never goes below 100 and a lesion never goes above about 80, so "darker
    than 90" picks out exactly the lesions.
    """
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH]  # rows[r, c] == r and cols[r, c] == c
    if image_id == "img_a":
        ramp = cols / (WIDTH - 1)
    elif image_id == "img_b":
        ramp = rows / (HEIGHT - 1)
    else:
        ramp = (rows + cols) / (HEIGHT + WIDTH - 2)

    picture = 100 + 110 * ramp + 6 * (((rows + cols) // 5) % 2)

    for xmin, ymin, xmax, ymax in _BOXES[image_id]:
        inset_x, inset_y = (xmax - xmin) // 5, (ymax - ymin) // 5
        picture[ymin + inset_y:ymax - inset_y, xmin + inset_x:xmax - inset_x] *= 0.35
    return picture


def _to_uint8(values: np.ndarray) -> np.ndarray:
    """Round to whole numbers and clamp to the 0..255 range an 8-bit image can hold."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _boxes_json() -> dict:
    """The boxes in the shared file format: ``{image_id: [{box_id, xmin, ymin, xmax, ymax}]}``.

    Box ids are ``<image_id>_b00``, ``<image_id>_b01``, ... in the order they are listed, the
    same rule the real data uses. An image without boxes is present, with an empty list.
    """
    return {
        image_id: [
            {"box_id": f"{image_id}_b{k:02d}",
             "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax}
            for k, (xmin, ymin, xmax, ymax) in enumerate(boxes)
        ]
        for image_id, boxes in _BOXES.items()
    }


def _write_json(path: Path, data: dict) -> None:
    """Write ``data`` as readable JSON (one space of indentation, as the real files use)."""
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

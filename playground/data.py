"""Loaders over ``prep.py``'s output: seeded training crops and fixed-shape evaluation batches (spec §3, Stage C).

**Training.** Each epoch draws one ``crop``×``crop`` window per training image, in a shuffled order, and
drops the last partial batch. With probability ``lesion_prob`` the window is centred on a random lesion
box of the image plus a uniform jitter of ±crop/4 per axis; otherwise (and always for images without a
lesion) it is placed uniformly. It is then augmented the way dentseg does: horizontal flip (p = 0.5),
rotation ±7° and scale 0.9–1.1 (image bilinear, mask nearest-neighbour, border 0), brightness and contrast
factors in [0.8, 1.2] and gamma in [0.8, 1.25] on the image only. Every random choice comes from
``Generator(PCG64([seed, epoch]))``, so both optimizer arms see identical batches for a given seed, and
a resumed run continues the same stream from the next epoch. A daemon thread prefetches 4 batches.

**Evaluation.** Whole images, ``batch_size`` at a time. The last batch is padded by repeating its final
image so every batch has the same shape (one JIT compilation); the fourth element of each batch says
how many items are real.

**Encoding.** uint8 → ÷255 → repeated to 3 channels → ImageNet mean/std, NHWC float32. Masks are drawn
from the boxes as float32 {0, 1} with a trailing channel axis.
"""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), np.float32)
PREFETCH = 4


def load_split(data_dir: Path, split: str) -> tuple[np.ndarray, list[str], dict[str, list[dict]]]:
    """Memory-mapped ``images_<split>.npy``, its ids in row order, and their boxes."""
    data_dir = Path(data_dir)
    images = np.load(data_dir / f"images_{split}.npy", mmap_mode="r")
    ids = json.loads((data_dir / "index.json").read_text())[split]
    all_boxes = json.loads((data_dir / "boxes.json").read_text())
    if len(ids) != images.shape[0]:
        raise ValueError(f"{split}: {len(ids)} ids but {images.shape[0]} images")
    return images, ids, {i: all_boxes[i] for i in ids}


def encode(gray: np.ndarray) -> np.ndarray:
    """uint8 …×H×W → float32 …×H×W×3, ImageNet-normalised."""
    x = np.asarray(gray, np.float32)[..., None] / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def draw_mask(boxes: list[dict], y0: int, x0: int, h: int, w: int) -> np.ndarray:
    """uint8 {0, 1} mask of the ``h``×``w`` window at ``(y0, x0)``: 1 inside any box (exclusive max)."""
    mask = np.zeros((h, w), np.uint8)
    for b in boxes:
        ys, ye = max(b["ymin"] - y0, 0), min(b["ymax"] - y0, h)
        xs, xe = max(b["xmin"] - x0, 0), min(b["xmax"] - x0, w)
        if ye > ys and xe > xs:
            mask[ys:ye, xs:xe] = 1
    return mask


def sample_crop(rng: np.random.Generator, boxes: list[dict], img_h: int, img_w: int, crop: int,
                lesion_prob: float) -> tuple[int, int]:
    """Top-left ``(y0, x0)`` of a training window (see the module docstring)."""
    if boxes and rng.random() < lesion_prob:
        b = boxes[int(rng.integers(len(boxes)))]
        jitter = crop // 4
        y0 = (b["ymin"] + b["ymax"]) // 2 - crop // 2 + int(rng.integers(-jitter, jitter + 1))
        x0 = (b["xmin"] + b["xmax"]) // 2 - crop // 2 + int(rng.integers(-jitter, jitter + 1))
    else:
        y0 = int(rng.integers(0, img_h - crop + 1))
        x0 = int(rng.integers(0, img_w - crop + 1))
    return min(max(y0, 0), img_h - crop), min(max(x0, 0), img_w - crop)


def augment(rng: np.random.Generator, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dentseg's augmentations on a uint8 window and its {0, 1} mask (see the module docstring)."""
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-7, 7)), float(rng.uniform(0.9, 1.1)))
    img = cv2.warpAffine(np.ascontiguousarray(img), m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), m, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    x = img.astype(np.float32) * float(rng.uniform(0.8, 1.2))
    mean = x.mean()
    x = (x - mean) * float(rng.uniform(0.8, 1.2)) + mean
    x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** float(rng.uniform(0.8, 1.25))
    return np.clip(np.rint(x), 0, 255).astype(np.uint8), mask


class TrainLoader:
    """Seeded, augmented training batches; ``epoch(e)`` yields ``(images B×c×c×3, masks B×c×c×1)``."""

    def __init__(self, images: np.ndarray, ids: list[str], boxes: dict[str, list[dict]], *, crop: int,
                 lesion_prob: float, batch_size: int, seed: int) -> None:
        self.images, self.ids, self.boxes = images, ids, boxes
        self.crop, self.lesion_prob, self.batch_size, self.seed = crop, lesion_prob, batch_size, seed
        self.steps_per_epoch = len(ids) // batch_size

    def _batches(self, e: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rng = np.random.Generator(np.random.PCG64([self.seed, e]))
        order = rng.permutation(len(self.ids))
        _, h, w = self.images.shape
        for s in range(self.steps_per_epoch):
            imgs, masks = [], []
            for idx in order[s * self.batch_size:(s + 1) * self.batch_size]:
                boxes = self.boxes[self.ids[idx]]
                y0, x0 = sample_crop(rng, boxes, h, w, self.crop, self.lesion_prob)
                img = np.asarray(self.images[idx, y0:y0 + self.crop, x0:x0 + self.crop])
                img, mask = augment(rng, img, draw_mask(boxes, y0, x0, self.crop, self.crop))
                imgs.append(img)
                masks.append(mask)
            yield encode(np.stack(imgs)), np.stack(masks).astype(np.float32)[..., None]

    def epoch(self, e: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """The batches of epoch ``e``, produced by a prefetching daemon thread."""
        q: queue.Queue = queue.Queue(maxsize=PREFETCH)
        stop = threading.Event()
        done = object()

        def produce() -> None:
            try:
                for batch in self._batches(e):
                    while not stop.is_set():
                        try:
                            q.put(batch, timeout=0.1)
                            break
                        except queue.Full:
                            pass
                    if stop.is_set():
                        return
                q.put(done)
            except BaseException as exc:  # surface loader errors in the training loop
                q.put(exc)

        threading.Thread(target=produce, daemon=True).start()
        try:
            while (item := q.get()) is not done:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()


def iter_eval(images: np.ndarray, ids: list[str], boxes: dict[str, list[dict]],
              batch_size: int) -> Iterator[tuple[list[str], np.ndarray, np.ndarray, int]]:
    """``(real ids, images B×H×W×3, masks B×H×W×1, n_real)``; the last batch is padded to ``batch_size``."""
    n, h, w = images.shape
    for start in range(0, n, batch_size):
        rows = list(range(start, min(start + batch_size, n)))
        real = len(rows)
        rows += [rows[-1]] * (batch_size - real)
        batch_ids = [ids[r] for r in rows]
        imgs = encode(np.stack([np.asarray(images[r]) for r in rows]))
        masks = np.stack([draw_mask(boxes[i], 0, 0, h, w) for i in batch_ids]).astype(np.float32)[..., None]
        yield batch_ids[:real], imgs, masks, real

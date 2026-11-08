"""Batches for training and evaluation (spec §5.5 rows 6–7, §5.7; D23).

**Training.** A :class:`TrainLoader` is built from the run's *train ids only* — it cannot serve a validation
image because it never sees one. An epoch is one pass over those ids in a shuffled order, the last partial
batch dropped. Every draw is keyed, not streamed: the order of epoch e comes from
``PCG64([seed, fold, e])`` and the augmentation of the i-th sample of that epoch from
``PCG64([seed, fold, e, i])``. Any step's batch can therefore be rebuilt exactly (``batch_at``), so a run
resumes at any step with the same data it would have seen, and both arms of a fold see identical batches.

**Evaluation.** :func:`iter_eval` walks ids in the given order without augmentation; the last batch is
padded to full size with empty images labelled 255, so one compiled shape serves every batch and padding
never counts.

Inputs are normalised with the encoder's ImageNet constants (:func:`segstudy.model.normalize_u8`).
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator, Sequence

import numpy as np

from segstudy.data.augment import augment
from segstudy.data.cache import Cache
from segstudy.data.coco import IGNORE
from segstudy.model import normalize_u8

PREFETCH = 4


def encode(img_u8: np.ndarray) -> np.ndarray:
    """uint8 (…, 3) → float32 network input (ImageNet mean/std)."""
    return normalize_u8(img_u8)


class TrainLoader:
    """Augmented training batches over ``ids`` (pool ids of one run's train side)."""

    def __init__(self, cache: Cache, ids: Sequence[str], *, batch_size: int, seed: int, fold: int) -> None:
        self.cache, self.ids = cache, list(ids)
        self.batch_size, self.seed, self.fold = batch_size, seed, fold
        self.steps_per_epoch = len(self.ids) // batch_size
        if self.steps_per_epoch == 0:
            raise ValueError(f"{len(self.ids)} training images is fewer than one batch of {batch_size}")
        self._rows = cache.rows("pool", self.ids)
        self._order_epoch, self._order = -1, np.empty(0, np.int64)

    def _epoch_order(self, epoch: int) -> np.ndarray:
        if epoch != self._order_epoch:
            self._order = np.random.Generator(np.random.PCG64([self.seed, self.fold, epoch])).permutation(len(self.ids))
            self._order_epoch = epoch
        return self._order

    def batch_at(self, step: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """``(images B×S×S×3 float32, labels B×S×S×1 uint8, ids)`` of optimizer step ``step`` (0-based)."""
        epoch, position = divmod(step, self.steps_per_epoch)
        order = self._epoch_order(epoch)
        images, labels, ids = [], [], []
        for j in range(self.batch_size):
            i = position * self.batch_size + j
            k = int(order[i])
            row = self._rows[k]
            rng = np.random.Generator(np.random.PCG64([self.seed, self.fold, epoch, i]))
            img, lab = augment(rng, self.cache.images["pool"][row], self.cache.labels["pool"][row])
            images.append(img)
            labels.append(lab)
            ids.append(self.ids[k])
        return encode(np.stack(images)), np.stack(labels)[..., None], ids

    def iterate(self, start_step: int, stop_step: int) -> Iterator[tuple[int, np.ndarray, np.ndarray, list[str]]]:
        """``(step, images, labels, ids)`` for steps ``start_step … stop_step − 1``, prefetched in a thread."""
        q: queue.Queue = queue.Queue(maxsize=PREFETCH)
        stop = threading.Event()

        def produce() -> None:
            try:
                for step in range(start_step, stop_step):
                    item = (step, *self.batch_at(step))
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
                q.put(None)
            except BaseException as e:  # surface loader errors in the training thread
                q.put(e)

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            thread.join(timeout=5)


def iter_eval(
    cache: Cache, split: str, ids: Sequence[str], batch_size: int
) -> Iterator[tuple[list[str], np.ndarray, np.ndarray, int]]:
    """``(ids, images B×S×S×3, labels B×S×S×1, real)`` over ``ids`` in order; the last batch padded (255)."""
    rows = cache.rows(split, ids)
    for s in range(0, len(ids), batch_size):
        chunk = rows[s : s + batch_size]
        images, labels = np.asarray(cache.images[split][chunk]), np.asarray(cache.labels[split][chunk])
        real = len(chunk)
        if real < batch_size:
            pad = batch_size - real
            images = np.concatenate([images, np.zeros((pad, *images.shape[1:]), np.uint8)])
            labels = np.concatenate([labels, np.full((pad, *labels.shape[1:]), IGNORE, np.uint8)])
        yield list(ids[s : s + batch_size]), encode(images), labels[..., None], real

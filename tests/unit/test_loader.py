"""Train and evaluation loaders (spec §5.5 rows 6–7, D23)."""

import numpy as np
import pytest

from segstudy.data.coco import IGNORE
from segstudy.data.loader import TrainLoader, encode, iter_eval
from segstudy.model import IMAGENET_MEAN, IMAGENET_STD


def test_encode_uses_imagenet_constants():
    x = encode(np.full((1, 2, 2, 3), 255, np.uint8))
    np.testing.assert_allclose(x[0, 0, 0], (1 - IMAGENET_MEAN) / IMAGENET_STD, rtol=1e-6)
    assert x.dtype == np.float32


def test_train_loader_yields_only_train_ids_over_full_epoch(tiny_cache, tiny_manifest):  # leak path 6
    train, val = tiny_manifest.fold_ids(0)
    loader = TrainLoader(tiny_cache, train, batch_size=2, seed=0, fold=0)
    seen = []
    for _, images, labels, ids in loader.iterate(0, loader.steps_per_epoch):
        assert images.shape == (2, 64, 64, 3) and images.dtype == np.float32
        assert labels.shape == (2, 64, 64, 1) and labels.dtype == np.uint8
        seen += ids
    assert set(seen) <= set(train) and set(seen).isdisjoint(val)
    assert len(seen) == len(set(seen)) == 2 * loader.steps_per_epoch  # each train image at most once per epoch


def test_batch_at_is_deterministic_and_resumable(tiny_cache, tiny_manifest):
    train, _ = tiny_manifest.fold_ids(1)
    a = TrainLoader(tiny_cache, train, batch_size=2, seed=0, fold=1)
    b = TrainLoader(tiny_cache, train, batch_size=2, seed=0, fold=1)
    for step in (0, 5, 17, a.steps_per_epoch + 3):
        xa, ya, ia = a.batch_at(step)
        xb, yb, ib = b.batch_at(step)
        assert np.array_equal(xa, xb) and np.array_equal(ya, yb) and ia == ib
    got = [(s, ids) for s, _, _, ids in a.iterate(5, 8)]
    assert [s for s, _ in got] == [5, 6, 7] and got[0][1] == a.batch_at(5)[2]
    other_fold = TrainLoader(tiny_cache, train, batch_size=2, seed=0, fold=2)
    assert not np.array_equal(a.batch_at(0)[0], other_fold.batch_at(0)[0])
    assert a.batch_at(0)[2] != a.batch_at(a.steps_per_epoch)[2]  # a new epoch, a new order


def test_iterate_can_stop_early(tiny_cache, tiny_manifest):
    train, _ = tiny_manifest.fold_ids(0)
    it = TrainLoader(tiny_cache, train, batch_size=2, seed=0, fold=0).iterate(0, 1000)
    assert next(it)[0] == 0
    it.close()  # the prefetch thread must not hang the test session


def test_train_loader_refuses_fewer_ids_than_a_batch(tiny_cache, tiny_manifest):
    with pytest.raises(ValueError, match="batch"):
        TrainLoader(tiny_cache, list(tiny_manifest.pool[:1]), batch_size=2, seed=0, fold=0)


def test_eval_inputs_identical_across_passes_and_last_batch_padded(tiny_cache, tiny_manifest):  # leak path 7
    _, val = tiny_manifest.fold_ids(0)
    one, two = (list(iter_eval(tiny_cache, "pool", val, 4)) for _ in range(2))
    assert all(
        x[0] == y[0] and np.array_equal(x[1], y[1]) and np.array_equal(x[2], y[2])
        for x, y in zip(one, two, strict=True)
    )
    assert [i for ids, *_ in one for i in ids] == list(val)
    _, images, labels, real = one[-1]
    assert images.shape[0] == labels.shape[0] == 4 and real == len(val) - 4 * (len(one) - 1)
    assert (labels[real:] == IGNORE).all()

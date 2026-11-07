import numpy as np

from segstudy.legacy.caries_data import TrainLoader, augment, draw_mask, encode, iter_eval, sample_crop


def test_encode_constants():
    out = encode(np.array([[0, 255]], np.uint8))
    np.testing.assert_allclose(out[0, 0], [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225], rtol=1e-6)
    np.testing.assert_allclose(out[0, 1], [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225], rtol=1e-6)
    assert out.shape == (1, 2, 3) and out.dtype == np.float32


def test_draw_mask_clips_to_the_window():
    m = draw_mask([{"box_id": "x_b00", "xmin": 5, "ymin": 5, "xmax": 15, "ymax": 15}], 10, 10, 8, 8)
    assert m.dtype == np.uint8 and m.sum() == 25 and m[:5, :5].all()


def test_lesion_crop_contains_box_centre():
    rng = np.random.default_rng(0)
    box = {"xmin": 1000, "ymin": 600, "xmax": 1040, "ymax": 640}
    for _ in range(200):
        y0, x0 = sample_crop(rng, [box], 768, 1152, 512, 1.0)
        assert 0 <= x0 <= 640 and 0 <= y0 <= 256 and x0 <= 1020 < x0 + 512 and y0 <= 620 < y0 + 512


def test_no_lesion_falls_back_to_uniform_crop():
    y0, x0 = sample_crop(np.random.default_rng(0), [], 768, 1152, 512, 1.0)
    assert 0 <= y0 <= 256 and 0 <= x0 <= 640


def test_augment_keeps_mask_binary():
    rng = np.random.default_rng(1)
    m = np.zeros((512, 512), np.uint8)
    m[100:200, 100:300] = 1
    for _ in range(20):
        img, mask = augment(rng, np.full((512, 512), 128, np.uint8), m)
        assert set(np.unique(mask)) <= {0, 1} and img.dtype == np.uint8 and img.shape == (512, 512)


def test_same_seed_same_batches_different_epoch_differs(tiny_split):
    a = TrainLoader(*tiny_split, crop=64, lesion_prob=0.5, batch_size=2, seed=0)
    b = TrainLoader(*tiny_split, crop=64, lesion_prob=0.5, batch_size=2, seed=0)
    pairs = list(zip(a.epoch(1), b.epoch(1)))
    assert len(pairs) == a.steps_per_epoch == 2
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in pairs)
    assert not np.array_equal(next(a.epoch(1))[0], next(a.epoch(2))[0])
    images, masks = pairs[0][0]
    assert images.shape == (2, 64, 64, 3) and masks.shape == (2, 64, 64, 1) and images.dtype == masks.dtype == np.float32


def test_eval_pads_last_batch(tiny_split):
    batches = list(iter_eval(*tiny_split, batch_size=4))
    assert [b[3] for b in batches] == [4, 1] and batches[1][1].shape == (4, 96, 128, 3)
    assert batches[1][0] == ["000005"] and batches[1][2].shape == (4, 96, 128, 1)
    assert batches[0][2][0].sum() == 20 * 24  # first image's 20x24 box

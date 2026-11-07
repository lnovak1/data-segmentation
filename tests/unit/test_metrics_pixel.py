import jax.numpy as jnp
import numpy as np
import pytest

from segstudy.metrics import pixel_counts, summarize_pixels


def test_counts_and_conventions():
    c = np.array([[5, 0, 0, 59], [0, 0, 0, 64], [0, 0, 4, 60]])  # perfect, empty-empty, missed lesion
    s = summarize_pixels(c)
    assert s["micro"]["dice"] == pytest.approx(10 / 14) and s["micro"]["iou"] == pytest.approx(5 / 9)
    assert s["mean"]["dice"] == pytest.approx((1 + 1 + 0) / 3) and s["mean"]["precision"] == pytest.approx(1.0)
    assert s["mean"]["recall"] == pytest.approx((1 + 1 + 0) / 3)


def test_pixel_counts_threshold():
    m = jnp.zeros((1, 2, 2, 1)).at[0, 0, 0].set(1.0)
    assert pixel_counts(jnp.array([[[[2.0], [-2.0]], [[0.1], [-3.0]]]]), m, 0.5).tolist() == [[1, 1, 0, 2]]


def test_pixel_counts_skip_ignore():
    import jax.numpy as jnp

    c = pixel_counts(jnp.array([[[[3.0], [3.0], [-3.0]]]]), jnp.array([[[[1], [255], [0]]]], jnp.uint8), 0.5)
    assert c.tolist() == [[1, 0, 0, 1]]

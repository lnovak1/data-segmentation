import jax.numpy as jnp
import pytest

from segstudy.losses import dice_bce


def test_perfect_logits_give_near_zero_loss():
    m = jnp.zeros((2, 8, 8, 1)).at[:, 2:5, 2:5].set(1.0)
    assert float(dice_bce(jnp.where(m > 0, 50.0, -50.0), m, 1.0, 1.0)) < 1e-3


def test_all_empty_batch_has_zero_dice_term():
    loss = dice_bce(jnp.full((1, 8, 8, 1), -50.0), jnp.zeros((1, 8, 8, 1)), 0.0, 1.0)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_wrong_prediction_costs_more_than_right():
    m = jnp.zeros((1, 8, 8, 1)).at[:, 2:5, 2:5].set(1.0)
    right = dice_bce(jnp.where(m > 0, 3.0, -3.0), m, 1.0, 1.0)
    wrong = dice_bce(jnp.where(m > 0, -3.0, 3.0), m, 1.0, 1.0)
    assert float(wrong) > float(right) > 0


def test_ignored_pixels_do_not_change_loss():
    logits = jnp.array([[[[2.0], [-1.0], [5.0]]]])
    labels = jnp.array([[[[1], [0], [255]]]], jnp.uint8)
    moved = logits.at[0, 0, 2, 0].set(-9.0)  # only the ignored pixel's logit changes
    assert float(dice_bce(logits, labels, 1.0, 1.0)) == pytest.approx(float(dice_bce(moved, labels, 1.0, 1.0)))


def test_ignore_equals_dropping_the_pixel():
    logits = jnp.array([[[[2.0], [-1.0], [5.0]]]])
    with_ignore = dice_bce(logits, jnp.array([[[[1], [0], [255]]]], jnp.uint8), 1.0, 1.0)
    dropped = dice_bce(logits[:, :, :2], jnp.array([[[[1], [0]]]], jnp.float32), 1.0, 1.0)
    assert float(with_ignore) == pytest.approx(float(dropped), rel=1e-6)


def test_all_ignored_batch_is_finite_and_zero():
    loss = dice_bce(jnp.zeros((1, 4, 4, 1)), jnp.full((1, 4, 4, 1), 255, jnp.uint8), 1.0, 1.0)
    assert bool(jnp.isfinite(loss)) and float(loss) == pytest.approx(0.0, abs=1e-6)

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

"""The weights of the amplitude network: initialisation, checking and averaging of checkpoints."""

import jax
import numpy as np
import pytest
from celo2_optax import Celo2Transformation

from quantamp.checkpoint import average_thetas, check_theta, expected_shapes, init_theta

THETA = init_theta(seed=0)
OTHER = init_theta(seed=1)


def leaves(theta):
    return theta["ff_mod_stack"]["~"]


def test_init_theta_is_the_network_and_depends_on_the_seed():
    assert sum(int(np.prod(s)) for s in expected_shapes().values()) == 279
    assert {k: tuple(v.shape) for k, v in leaves(THETA).items()} == expected_shapes()
    assert any(not np.array_equal(leaves(THETA)[k], leaves(OTHER)[k]) for k in expected_shapes())


def test_average_is_the_mean_of_each_tensor():
    mean = average_thetas([THETA, OTHER])
    for name in expected_shapes():
        np.testing.assert_allclose(leaves(mean)[name], (leaves(THETA)[name] + leaves(OTHER)[name]) / 2, atol=1e-7)


def test_average_refuses_an_empty_list_and_non_finite_values():
    """Review Focus 5."""
    with pytest.raises(ValueError, match="no checkpoints"):
        average_thetas([])
    broken = jax.tree.map(lambda x: x, THETA)
    broken["ff_mod_stack"]["~"]["q_theta"] = leaves(THETA)["q_theta"].at[0].set(np.nan)
    with pytest.raises(ValueError, match=r"q_theta.*not finite"):
        average_thetas([THETA, broken])


def test_check_refuses_another_network():
    """Review Focus 5: Celo2's own weights (347 values, w1 and b1) are not this network's."""
    wrong = Celo2Transformation().init_meta_params(jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="q_theta"):
        check_theta(wrong, "wrong.pickle")


def test_check_refuses_a_wrong_shape():
    wrong = jax.tree.map(lambda x: x, THETA)
    wrong["ff_mod_stack"]["~"]["q_theta"] = np.zeros(8, np.float32)  # Quant-ELO-Celo2's angles are [3, 8]
    with pytest.raises(ValueError, match="q_theta has shape"):
        check_theta(wrong, "wrong.pickle")

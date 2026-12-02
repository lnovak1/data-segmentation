"""ELO-Celo2's update network with the amplitude layer: the copied forward pass is the reference, and the
variant keeps the reference's guarantees (finite, unit-RMS updates) with 279 values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from celo2_optax import Celo2Transformation

from quantamp.transformation import AmpCelo2Transformation, scale_by_amp_celo2

# One kernel of every kind the U-Net has, as in the study's tests, plus a scalar and a vector (Review Focus 4).
TREE = {"conv": (3, 3, 4, 8), "shortcut": (1, 1, 8, 8), "head": (3, 3, 8, 1), "stem": (7, 7, 3, 8)}
SMALL = {"scalar": (), "vector": (8,)}
ELO = {"orthogonalize": True, "bias_correction": True}  # the configuration ELO-Celo2 runs with

RNG = np.random.default_rng(20261201)


def tensors(shapes, scale=1.0):
    return {name: jnp.asarray(scale * RNG.normal(size=shape), jnp.float32) for name, shape in shapes.items()}


PARAMS = tensors(TREE)
GRADS = [tensors(TREE) for _ in range(3)]
ZERO_GRADS = {name: jnp.zeros(shape, jnp.float32) for name, shape in TREE.items()}

KEY = jax.random.PRNGKey(0)
THETA_REF = Celo2Transformation().init_meta_params(KEY)
THETA_A = AmpCelo2Transformation().init_meta_params(KEY)


def stack(theta):
    return theta["ff_mod_stack"]["~"]


def updates(transformation, params, grads) -> list[dict[str, np.ndarray]]:
    """The update of every tensor after each gradient in ``grads``, starting from a fresh state."""
    state = transformation.init(params)
    out = []
    for g in grads:
        step, state = transformation.update(g, state, params)
        out.append({name: np.asarray(u) for name, u in step.items()})
    return out


@pytest.mark.parametrize(
    "config",
    [{}, ELO, {"orthogonalize": True}, {"bias_correction": True}, {"orthogonalize": False, "mlp_activation": "tanh"}],
)
def test_classical_mode_reproduces_the_reference_bit_for_bit(config):
    """Guards the copied forward pass: with the classical layer it must BE the reference."""
    want = updates(Celo2Transformation(theta=THETA_REF, **config), PARAMS, GRADS)
    got = updates(AmpCelo2Transformation(theta=THETA_REF, hidden="classical", **config), PARAMS, GRADS)
    for w, g in zip(want, got, strict=True):
        for name in TREE:
            np.testing.assert_array_equal(g[name], w[name])


def test_amplitude_theta_has_279_values_and_the_named_tensors():
    leaves = stack(THETA_A)
    assert sum(v.size for v in leaves.values()) == 279 == 248 + 4 + 27
    assert leaves["q_theta"].shape == (4,) and not {"w1", "b1"} & set(leaves)
    assert {"w2", "b2", "b0"} <= set(leaves)
    assert float(jnp.abs(leaves["q_theta"]).max()) <= np.pi


def test_update_is_finite_and_unit_rms_on_every_kind_of_tensor():
    """Review Focus 4: 4-D kernels, a scalar and a vector."""
    params = {**PARAMS, **tensors(SMALL)}
    grads = [{**g, **tensors(SMALL)} for g in GRADS]
    for step in updates(AmpCelo2Transformation(theta=THETA_A, **ELO), params, grads):
        for name, u in step.items():
            assert np.all(np.isfinite(u)), name
        for name in TREE:
            np.testing.assert_allclose(np.sqrt((step[name] ** 2).mean(axis=(-2, -1))), 1.0, rtol=1e-3)


def test_zero_gradients_give_a_finite_update():
    (step,) = updates(AmpCelo2Transformation(theta=THETA_A, **ELO), PARAMS, [ZERO_GRADS])
    assert all(np.all(np.isfinite(u)) for u in step.values())


def test_amplitude_and_classical_modes_give_different_updates():
    (amplitude,) = updates(AmpCelo2Transformation(theta=THETA_A, **ELO), PARAMS, GRADS[:1])
    (classical,) = updates(AmpCelo2Transformation(theta=THETA_REF, hidden="classical", **ELO), PARAMS, GRADS[:1])
    assert max(float(np.abs(amplitude[name] - classical[name]).max()) for name in TREE) > 1e-3


def test_other_layer_sizes_are_refused():
    with pytest.raises(ValueError, match="ff_hidden_size"):
        AmpCelo2Transformation(ff_hidden_size=16)
    with pytest.raises(ValueError, match="ff_hidden_layers"):
        AmpCelo2Transformation(ff_hidden_layers=3)
    AmpCelo2Transformation(hidden="classical", ff_hidden_size=16, ff_hidden_layers=3)  # the reference allows them


def test_an_unknown_hidden_layer_is_refused():
    with pytest.raises(ValueError, match="hidden"):
        AmpCelo2Transformation(hidden="quantum")


def test_scale_by_amp_celo2_is_an_optax_transformation():
    tx = scale_by_amp_celo2(THETA_A, **ELO)
    step, state = jax.jit(tx.update)(GRADS[0], tx.init(PARAMS), PARAMS)
    assert jax.tree.map(jnp.shape, step) == jax.tree.map(jnp.shape, PARAMS)
    assert int(state.iteration) == 1
    (eager,) = updates(AmpCelo2Transformation(theta=THETA_A, **ELO), PARAMS, GRADS[:1])
    for name in TREE:  # compiled and eager agree
        np.testing.assert_allclose(step[name], eager[name], atol=1e-4)

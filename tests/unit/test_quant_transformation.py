"""Celo2's update network with the quantum hidden layer: the copied forward pass is the reference, and the
quantum variant keeps the reference's guarantees (347 values, finite, unit-RMS updates)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from celo2_optax import Celo2Transformation

from quantlo.layer import PARAM_SHAPES
from quantlo.transformation import QuantCelo2Transformation, scale_by_quant_celo2

# One kernel of every kind the U-Net has: a 3×3 convolution, a 1×1 shortcut, the one-channel head, the 7×7 stem.
TREE = {"conv": (3, 3, 4, 8), "shortcut": (1, 1, 8, 8), "head": (3, 3, 8, 1), "stem": (7, 7, 3, 8)}
ELO = {"orthogonalize": True, "bias_correction": True}  # the configuration ELO-Celo2 runs with (D40)

RNG = np.random.default_rng(20261116)
PARAMS = {name: jnp.asarray(RNG.normal(size=shape), jnp.float32) for name, shape in TREE.items()}
GRADS = [{name: jnp.asarray(RNG.normal(size=shape), jnp.float32) for name, shape in TREE.items()} for _ in range(3)]
ZERO_GRADS = {name: jnp.zeros(shape, jnp.float32) for name, shape in TREE.items()}

KEY = jax.random.PRNGKey(0)
THETA_REF = Celo2Transformation().init_meta_params(KEY)
THETA_Q = QuantCelo2Transformation().init_meta_params(KEY)


def reference(theta, **config):
    return Celo2Transformation(theta=theta, **config)


def ours_classical(theta, **config):
    return QuantCelo2Transformation(theta=theta, hidden="classical", **config)


def ours_quantum(theta, **config):
    return QuantCelo2Transformation(theta=theta, hidden="quantum", **config)


def updates(make, theta, grads, **config) -> list[dict[str, np.ndarray]]:
    """The update of every tensor of ``TREE`` after each gradient in ``grads``, starting from a fresh state."""
    transformation = make(theta, **config)
    state = transformation.init(PARAMS)
    out = []
    for g in grads:
        step, state = transformation.update(g, state, PARAMS)
        out.append({name: np.asarray(u) for name, u in step.items()})
    return out


@pytest.mark.parametrize("config", [{}, ELO, {"orthogonalize": False, "mlp_activation": "tanh"}])
def test_classical_mode_reproduces_the_reference_bit_for_bit(config):
    """Guards the copied forward pass: with the classical layer it must BE the reference."""
    for want, got in zip(
        updates(reference, THETA_REF, GRADS, **config), updates(ours_classical, THETA_REF, GRADS, **config), strict=True
    ):
        for name in TREE:
            np.testing.assert_array_equal(got[name], want[name])


def test_classical_mode_initialises_the_reference_parameters():
    ours = QuantCelo2Transformation(hidden="classical").init_meta_params(KEY)["ff_mod_stack"]["~"]
    theirs = THETA_REF["ff_mod_stack"]["~"]
    assert set(ours) == set(theirs)
    for name in theirs:
        np.testing.assert_array_equal(ours[name], theirs[name])


def test_quantum_theta_has_347_values_and_the_named_tensors():
    leaves = THETA_Q["ff_mod_stack"]["~"]
    assert sum(v.size for v in leaves.values()) == 347 == sum(v.size for v in THETA_REF["ff_mod_stack"]["~"].values())
    assert {"q_scale", "q_offset", "q_theta", "w2", "b2", "b0"} <= set(leaves) and not {"w1", "b1"} & set(leaves)
    assert {k: v.shape for k, v in leaves.items() if k.startswith("q_")} == PARAM_SHAPES
    assert float(jnp.abs(leaves["q_theta"]).max()) <= np.pi and float(jnp.abs(leaves["q_offset"]).max()) == 0.0


def test_quantum_update_is_finite_and_unit_rms_on_every_kind_of_kernel():
    for step in updates(ours_quantum, THETA_Q, GRADS, **ELO):
        for u in step.values():
            assert np.all(np.isfinite(u))
            np.testing.assert_allclose(np.sqrt((u**2).mean(axis=(-2, -1))), 1.0, rtol=1e-3)


def test_zero_gradients_and_empty_accumulators_give_a_finite_update():
    (step,) = updates(ours_quantum, THETA_Q, [ZERO_GRADS], **ELO)
    assert all(np.all(np.isfinite(u)) for u in step.values())


def test_quantum_and_classical_modes_give_different_updates():
    (quantum,) = updates(ours_quantum, THETA_Q, GRADS[:1], **ELO)
    (classical,) = updates(ours_classical, THETA_REF, GRADS[:1], **ELO)
    assert max(float(np.abs(quantum[name] - classical[name]).max()) for name in TREE) > 1e-3


def test_other_layer_sizes_are_refused_in_quantum_mode():
    with pytest.raises(ValueError, match="ff_hidden_size"):
        QuantCelo2Transformation(ff_hidden_size=4)
    with pytest.raises(ValueError, match="ff_hidden_layers"):
        QuantCelo2Transformation(ff_hidden_layers=3)
    QuantCelo2Transformation(hidden="classical", ff_hidden_size=4, ff_hidden_layers=3)  # the reference allows them


def test_an_unknown_hidden_layer_is_refused():
    with pytest.raises(ValueError, match="hidden"):
        QuantCelo2Transformation(hidden="photonic")


def test_scale_by_quant_celo2_is_an_optax_transformation_with_bias_correction():
    tx = scale_by_quant_celo2(THETA_Q, **ELO)
    step, state = jax.jit(tx.update)(GRADS[0], tx.init(PARAMS), PARAMS)
    assert jax.tree.map(jnp.shape, step) == jax.tree.map(jnp.shape, PARAMS)
    assert int(state.iteration) == 1
    (eager,) = updates(ours_quantum, THETA_Q, GRADS[:1], **ELO)
    for name in TREE:  # compiled and eager agree: the layer has no Python-side state
        np.testing.assert_allclose(step[name], eager[name], atol=1e-4)

"""The ELO-Celo2 arm: its weight conversion and the three points where its recipe differs from Celo2's."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import safetensors.numpy
from celo2_optax import Celo2Transformation
from conftest import ELO_THETA_FILE, ELO_THETA_SHA256

from segstudy.optim.celo2 import ThetaError
from segstudy.optim.elo_celo2 import build_elo_celo2, load_elo_theta, theta_from_safetensors

FEATURE_DIMS = (1, 1, 1, 3, 1, 3, 1, 3, 1, 3, 3, 3, 3, 3)  # the 14 input groups of the Celo2 MLP
LR = 1e-3


def pylo_state(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """A random state dict with the names and shapes PyLO's ``CELO2MLP`` saves."""
    state = {f"w0.{i}": rng.normal(size=(d, 8)) for i, d in enumerate(FEATURE_DIMS)}
    state |= {"b0": rng.normal(size=(8,)), "dense_w.0": rng.normal(size=(8, 8)), "dense_b.0": rng.normal(size=(8,))}
    state |= {"dense_w.1": rng.normal(size=(8, 3)), "dense_b.1": rng.normal(size=(3,))}
    return {k: v.astype(np.float32) for k, v in state.items()}


@pytest.fixture
def state_file(tmp_path):
    state = pylo_state(np.random.default_rng(0))
    safetensors.numpy.save_file(state, tmp_path / "model.safetensors")
    return state, tmp_path / "model.safetensors"


@pytest.fixture(scope="module")
def elo_theta():
    return load_elo_theta(ELO_THETA_FILE, ELO_THETA_SHA256)


@pytest.fixture(scope="module")
def params():
    """One conv kernel and one 1-D parameter: the two kinds ELO-Celo2 treats differently."""
    key = jax.random.key(0)
    return {"kernel": 0.05 * jax.random.normal(key, (3, 3, 4, 8)), "bias": jnp.zeros((8,))}


def one_update(theta, params, grads, **overrides):
    settings = {"weight_decay": 0.0, "mult_1d": 20.0, "clip_norm": 1.0, "bias_correction": True} | overrides
    tx = build_elo_celo2(theta, optax.constant_schedule(LR), **settings)
    updates, _ = tx.update(grads, tx.init(params), params)
    return updates


# ----------------------------------------------------------------------------------------- weights


def test_conversion_inverts_pylos_converter(state_file):
    """PyLO's ``scripts/convert_celo2_checkpoint.py`` writes w0__i → w0.i, b0 → b0, w(j+1) → dense_w.j and
    b(j+1) → dense_b.j, without transposing; reading the file back must undo exactly that."""
    state, path = state_file
    leaves = theta_from_safetensors(path)["ff_mod_stack"]["~"]
    assert len(leaves) == len(state) == 19
    for i in range(len(FEATURE_DIMS)):
        np.testing.assert_array_equal(leaves[f"w0__{i}"], state[f"w0.{i}"])
    for j in range(2):
        np.testing.assert_array_equal(leaves[f"w{j + 1}"], state[f"dense_w.{j}"])
        np.testing.assert_array_equal(leaves[f"b{j + 1}"], state[f"dense_b.{j}"])
    np.testing.assert_array_equal(leaves["b0"], state["b0"])


def test_converted_theta_has_the_tree_celo2_optax_expects(state_file):
    theta = theta_from_safetensors(state_file[1])
    reference = Celo2Transformation().init_meta_params(jax.random.key(0))
    assert jax.tree.map(jnp.shape, theta) == jax.tree.map(jnp.shape, reference)


@pytest.mark.parametrize("change", ["missing", "extra", "shape"])
def test_conversion_refuses_a_file_that_is_not_a_celo2_mlp(change, tmp_path):
    state = pylo_state(np.random.default_rng(0))
    if change == "missing":
        del state["dense_w.1"]
    elif change == "extra":
        state["dense_w.2"] = np.zeros((3, 3), np.float32)
    else:
        state["w0.3"] = np.zeros((2, 8), np.float32)
    safetensors.numpy.save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ThetaError, match=r"dense_w\.[12]|w0\.3"):
        theta_from_safetensors(tmp_path / "model.safetensors")


def test_elo_theta_hash_refusal(state_file):
    with pytest.raises(ThetaError, match="sha256"):
        load_elo_theta(state_file[1], "e2d9b3ed" + "0" * 56)


def test_pinned_elo_theta_is_not_celo2s(elo_theta, theta_file):
    """The arm would silently be a second Celo2 arm if the two weight files held the same values."""
    from segstudy.optim.celo2 import load_theta

    celo2 = load_theta(theta_file, "3cc2eb5faa73dc2636257cff206e5e146ffbfc69f1497cb069173c119fa49159")
    assert jax.tree.map(jnp.shape, elo_theta) == jax.tree.map(jnp.shape, celo2)
    assert not np.allclose(elo_theta["ff_mod_stack"]["~"]["w1"], celo2["ff_mod_stack"]["~"]["w1"])


# ------------------------------------------------------------------------------------------ recipe


def test_gradients_above_the_clip_norm_give_the_same_update(elo_theta, params):
    """Global-norm clipping at 1.0: once the gradient's norm exceeds 1, scaling it changes nothing."""
    grads = jax.tree.map(lambda p: jnp.full_like(p, 0.5), params)  # norm ≈ 8.7
    a = one_update(elo_theta, params, grads)
    b = one_update(elo_theta, params, jax.tree.map(lambda g: 7.0 * g, grads))
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-9)


def test_clipping_is_over_the_whole_tree_not_per_parameter(elo_theta, params):
    """A huge bias gradient uses up the norm budget, so the kernel's gradient is scaled down below the ε inside
    the MLP features and its update changes. A per-parameter clip would leave the kernel's update alone."""
    kernel_grad = 1e-3 * jax.random.normal(jax.random.key(1), params["kernel"].shape)
    alone = one_update(elo_theta, params, {"kernel": kernel_grad, "bias": jnp.zeros_like(params["bias"])})
    crowded = one_update(elo_theta, params, {"kernel": kernel_grad, "bias": jnp.full_like(params["bias"], 1e4)})
    assert float(jnp.abs(alone["kernel"] - crowded["kernel"]).max()) > 1e-6


def test_1d_parameters_take_mult_1d_times_the_learning_rate(elo_theta, params):
    """Step 1 of bias-corrected Adam is sign(g), so a 1-D parameter moves by exactly mult_1d · η."""
    grads = jax.tree.map(lambda p: jnp.full_like(p, 0.01), params)
    np.testing.assert_allclose(one_update(elo_theta, params, grads)["bias"], -20.0 * LR, rtol=1e-4)
    np.testing.assert_allclose(one_update(elo_theta, params, grads, mult_1d=1.0)["bias"], -LR, rtol=1e-4)


def test_kernels_take_a_unit_rms_step_at_the_learning_rate(elo_theta, params):
    """Celo2's direction has RMS 1 over each tap's (in, out) matrix; mult_1d does not touch it."""
    grads = {"kernel": 0.01 * jax.random.normal(jax.random.key(1), params["kernel"].shape), "bias": params["bias"]}
    step = one_update(elo_theta, params, grads)["kernel"] / -LR
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(jnp.square(step), axis=(-2, -1))), 1.0, rtol=1e-3)


def test_bias_correction_of_the_mlp_features_changes_the_kernel_update(elo_theta, params):
    """With tiny gradients the uncorrected second moment sits below the ε inside the features, so correcting the
    accumulators changes what the MLP sees."""
    grads = {"kernel": 1e-5 * jax.random.normal(jax.random.key(1), params["kernel"].shape), "bias": params["bias"]}
    on = one_update(elo_theta, params, grads)["kernel"]
    off = one_update(elo_theta, params, grads, bias_correction=False)["kernel"]
    assert float(jnp.abs(on - off).max()) > 1e-6


def test_weight_decay_is_decoupled_and_reaches_both_kinds(elo_theta, params):
    ones = jax.tree.map(jnp.ones_like, params)
    zeros = jax.tree.map(jnp.zeros_like, params)
    with_wd = one_update(elo_theta, ones, zeros, weight_decay=0.1)
    without = one_update(elo_theta, ones, zeros)
    np.testing.assert_allclose(with_wd["kernel"] - without["kernel"], -LR * 0.1, rtol=1e-4)
    np.testing.assert_allclose(with_wd["bias"] - without["bias"], -20.0 * LR * 0.1, rtol=1e-4)

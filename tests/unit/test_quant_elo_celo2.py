"""The Quant-ELO-Celo2 optimizer: ELO-Celo2's recipe around the network with the quantum hidden layer."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from conftest import ELO_THETA_FILE, ELO_THETA_SHA256

from quantlo.checkpoint import ThetaFileError, init_theta, save_theta
from segstudy.bench import ARM_SETTINGS, bench, small_tree
from segstudy.hashing import sha256_file
from segstudy.optim import build_optimizer
from segstudy.optim.celo2 import ThetaError
from segstudy.optim.elo_celo2 import build_elo_celo2, load_elo_theta
from segstudy.optim.quant_elo_celo2 import build_quant_elo_celo2, load_quant_theta
from segstudy.weights import QUANT_THETA_FILE

LR = 1e-3
COMMON = {"lr": LR, "total_steps": 100, "warmup_frac": 0.05, "weight_decay": 0.1}
RECIPE = {"mult_1d": 20.0, "clip_norm": 1.0, "bias_correction": True}


@pytest.fixture(scope="module")
def theta_path(tmp_path_factory):
    """Untrained weights of the quantum network: the recipe around them does not depend on their values."""
    path = tmp_path_factory.mktemp("quant") / "theta.msgpack"
    return path, save_theta(path, init_theta(0))


@pytest.fixture(scope="module")
def theta(theta_path):
    return load_quant_theta(*theta_path)


@pytest.fixture(scope="module")
def params():
    """One conv kernel and one 1-D parameter: the two kinds the recipe treats differently."""
    return {"kernel": 0.05 * jax.random.normal(jax.random.key(0), (3, 3, 4, 8)), "bias": jnp.zeros((8,))}


def one_update(theta, params, grads, **overrides):
    settings = {"weight_decay": 0.0} | RECIPE | overrides
    tx = build_quant_elo_celo2(theta, optax.constant_schedule(LR), **settings)
    updates, _ = tx.update(grads, tx.init(params), params)
    return updates


# ----------------------------------------------------------------------------------------- weights


def test_the_weight_file_lives_beside_the_optimizer():
    assert QUANT_THETA_FILE.name == "quant_elo_celo2_theta.msgpack"
    assert QUANT_THETA_FILE.parent.name == "data" and QUANT_THETA_FILE.parent.parent.name == "optim"


def test_load_refuses_a_wrong_hash_and_the_classical_weights(theta_path):
    path, _ = theta_path
    with pytest.raises(ThetaError, match="sha256"):
        load_quant_theta(path, "0" * 64)
    with pytest.raises(ThetaError):  # ELO-Celo2's own file is not a quantum weight file
        load_quant_theta(ELO_THETA_FILE, ELO_THETA_SHA256)
    assert issubclass(ThetaError, Exception) and not issubclass(ThetaFileError, ThetaError)  # translated, not shared


# ------------------------------------------------------------------------------------------ recipe


def test_gradients_above_the_clip_norm_give_the_same_update(theta, params):
    grads = jax.tree.map(lambda p: jnp.full_like(p, 0.5), params)  # norm ≈ 8.7
    a = one_update(theta, params, grads)
    b = one_update(theta, params, jax.tree.map(lambda g: 7.0 * g, grads))
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-9)


def test_1d_parameters_take_mult_1d_times_the_learning_rate(theta, params):
    grads = jax.tree.map(lambda p: jnp.full_like(p, 0.01), params)
    np.testing.assert_allclose(one_update(theta, params, grads)["bias"], -20.0 * LR, rtol=1e-4)
    np.testing.assert_allclose(one_update(theta, params, grads, mult_1d=1.0)["bias"], -LR, rtol=1e-4)


def test_kernels_take_a_unit_rms_step_at_the_learning_rate(theta, params):
    grads = {"kernel": 0.01 * jax.random.normal(jax.random.key(1), params["kernel"].shape), "bias": params["bias"]}
    step = one_update(theta, params, grads)["kernel"] / -LR
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(jnp.square(step), axis=(-2, -1))), 1.0, rtol=1e-3)


def test_weight_decay_is_decoupled_and_reaches_both_kinds(theta, params):
    ones = jax.tree.map(jnp.ones_like, params)
    zeros = jax.tree.map(jnp.zeros_like, params)
    with_wd = one_update(theta, ones, zeros, weight_decay=0.1)
    without = one_update(theta, ones, zeros)
    np.testing.assert_allclose(with_wd["kernel"] - without["kernel"], -LR * 0.1, rtol=1e-4)
    np.testing.assert_allclose(with_wd["bias"] - without["bias"], -20.0 * LR * 0.1, rtol=1e-4)


def test_only_the_kernel_update_differs_from_elo_celo2(theta, params):
    """The two arms share everything but the network: 1-D parameters get the same update, kernels another."""
    grads = jax.tree.map(lambda p: 0.01 * jax.random.normal(jax.random.key(2), p.shape), params)
    quantum = one_update(theta, params, grads)
    elo_tx = build_elo_celo2(
        load_elo_theta(ELO_THETA_FILE, ELO_THETA_SHA256), optax.constant_schedule(LR), weight_decay=0.0, **RECIPE
    )
    classical, _ = elo_tx.update(grads, elo_tx.init(params), params)
    np.testing.assert_array_equal(quantum["bias"], classical["bias"])
    assert float(jnp.abs(quantum["kernel"] - classical["kernel"]).max()) > 1e-6


# ---------------------------------------------------------------------------------------- registry


def test_build_optimizer_needs_the_theta_and_the_three_settings(theta_path):
    path, sha = theta_path
    file = {"theta_file": path, "theta_sha256": sha}
    with pytest.raises(ValueError, match="theta"):
        build_optimizer("quant_elo_celo2", **COMMON, **RECIPE)
    with pytest.raises(ValueError, match="clip_norm"):
        build_optimizer("quant_elo_celo2", **COMMON, **file, mult_1d=20.0, bias_correction=True)
    tx, prov = build_optimizer("quant_elo_celo2", **COMMON, **file, **RECIPE)
    assert prov["theta_sha256"] == sha and prov["hidden_layer"] == "quantum, 4 qubits, 3 rounds"
    assert prov["arm"] == "quant_elo_celo2" and prov["celo2_optax_commit"]
    assert {k: prov[k] for k in RECIPE} == RECIPE
    params = small_tree()
    updates, _ = tx.update(jax.tree.map(jnp.ones_like, params), tx.init(params), params)
    assert all(bool(jnp.all(jnp.isfinite(u))) for u in jax.tree.leaves(updates))


def test_the_committed_weight_file_is_the_pinned_one(cfg):
    """The file in the repository is the one the config pins (D45), and it is the quantum network."""
    pinned = cfg["optim.quant_elo_celo2"]["theta_sha256"]
    assert sha256_file(QUANT_THETA_FILE) == pinned
    meta_trained = load_quant_theta(QUANT_THETA_FILE, pinned)
    weights = meta_trained["ff_mod_stack"]["~"]
    assert {"q_scale", "q_offset", "q_theta"} <= set(weights) and "w1" not in weights
    assert sum(int(np.size(w)) for w in weights.values()) == 347
    untrained = init_theta(0)["ff_mod_stack"]["~"]
    assert float(np.abs(np.asarray(weights["q_theta"]) - np.asarray(untrained["q_theta"])).max()) > 1e-3


def test_bench_runs_the_arm_on_a_small_tree(theta_path):
    path, sha = theta_path
    assert ARM_SETTINGS["quant_elo_celo2"] == ARM_SETTINGS["elo_celo2"]
    r = bench("quant_elo_celo2", 1e-4, theta_file=path, theta_sha256=sha, n_warmup=1, n_steps=2, params=small_tree())
    assert r["arm"] == "quant_elo_celo2" and r["ms_mean"] > 0 and r["opt_state_mb"] > 0

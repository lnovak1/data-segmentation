"""The Quant-Amp-ELO-Celo2 optimizer: ELO-Celo2's recipe around the network with the amplitude-loading layer."""

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from conftest import ELO_THETA_FILE, ELO_THETA_SHA256

from quantamp.checkpoint import ThetaFileError, init_theta, save_theta
from segstudy.bench import ARM_SETTINGS, bench, small_tree
from segstudy.config import config_sha256, run_identity
from segstudy.hashing import sha256_file
from segstudy.optim import build_optimizer
from segstudy.optim.celo2 import ThetaError
from segstudy.optim.elo_celo2 import build_elo_celo2, load_elo_theta
from segstudy.optim.quant_amp_elo_celo2 import HIDDEN_LAYER, build_quant_amp_elo_celo2, load_quant_amp_theta
from segstudy.weights import QUANT_AMP_THETA_FILE, QUANT_THETA_FILE

LR = 1e-3
COMMON = {"lr": LR, "total_steps": 100, "warmup_frac": 0.05, "weight_decay": 0.1}
RECIPE = {"mult_1d": 20.0, "clip_norm": 1.0, "bias_correction": True}


@pytest.fixture(scope="module")
def theta_path(tmp_path_factory):
    """Untrained weights of the amplitude network: the recipe around them does not depend on their values."""
    path = tmp_path_factory.mktemp("quant_amp") / "theta.msgpack"
    return path, save_theta(path, init_theta(0))


@pytest.fixture(scope="module")
def theta(theta_path):
    return load_quant_amp_theta(*theta_path)


@pytest.fixture(scope="module")
def params():
    """One conv kernel and one 1-D parameter: the two kinds the recipe treats differently."""
    return {"kernel": 0.05 * jax.random.normal(jax.random.key(0), (3, 3, 4, 8)), "bias": jnp.zeros((8,))}


def one_update(theta, params, grads, **overrides):
    settings = {"weight_decay": 0.0} | RECIPE | overrides
    tx = build_quant_amp_elo_celo2(theta, optax.constant_schedule(LR), **settings)
    updates, _ = tx.update(grads, tx.init(params), params)
    return updates


# ----------------------------------------------------------------------------------------- weights


def test_the_weight_file_lives_beside_the_optimizer():
    assert QUANT_AMP_THETA_FILE.name == "quant_amp_elo_celo2_theta.msgpack"
    assert QUANT_AMP_THETA_FILE.parent == QUANT_THETA_FILE.parent  # optim/data, beside the fourth arm's


def test_load_refuses_a_wrong_hash_and_the_classical_weights(theta_path):
    path, _ = theta_path
    with pytest.raises(ThetaError, match="sha256"):
        load_quant_amp_theta(path, "0" * 64)
    with pytest.raises(ThetaError):  # ELO-Celo2's own file is not an amplitude-network weight file
        load_quant_amp_theta(ELO_THETA_FILE, ELO_THETA_SHA256)
    assert issubclass(ThetaError, Exception) and not issubclass(ThetaFileError, ThetaError)  # translated, not shared


def test_the_quant_elo_celo2_weights_are_refused(cfg):
    """The fourth arm's file is a quantum network too, but another one (347 values, q_scale and q_offset)."""
    with pytest.raises(ThetaError, match="q_scale"):
        load_quant_amp_theta(QUANT_THETA_FILE, cfg["optim.quant_elo_celo2"]["theta_sha256"])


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


@pytest.mark.parametrize("shape", [(1, 1, 8, 8), (3, 3, 4, 8), (7, 7, 3, 8), (3, 3, 8, 1)])
def test_every_kernel_shape_takes_a_finite_step_under_jit(theta, shape):
    """The kernels of the real model: 1×1 shortcuts, 3×3, the 7×7 stem and the one-channel head. A gradient of
    zeros is the degenerate input of the recipe (zero accumulators); the update must stay finite there too."""
    params = {"kernel": 0.05 * jax.random.normal(jax.random.key(1), shape)}
    tx = build_quant_amp_elo_celo2(theta, optax.constant_schedule(LR), weight_decay=0.0, **RECIPE)
    update = jax.jit(tx.update)
    random, _ = update({"kernel": jax.random.normal(jax.random.key(2), shape)}, tx.init(params), params)
    zeros, _ = update({"kernel": jnp.zeros(shape)}, tx.init(params), params)
    assert np.all(np.isfinite(np.asarray(random["kernel"]))) and np.all(np.isfinite(np.asarray(zeros["kernel"])))
    rms = jnp.sqrt(jnp.mean(jnp.square(random["kernel"] / -LR), axis=(-2, -1)))
    np.testing.assert_allclose(rms, 1.0, rtol=1e-3)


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
        build_optimizer("quant_amp_elo_celo2", **COMMON, **RECIPE)
    with pytest.raises(ValueError, match="clip_norm"):
        build_optimizer("quant_amp_elo_celo2", **COMMON, **file, mult_1d=20.0, bias_correction=True)
    tx, prov = build_optimizer("quant_amp_elo_celo2", **COMMON, **file, **RECIPE)
    assert prov["theta_sha256"] == sha and prov["hidden_layer"] == HIDDEN_LAYER
    assert HIDDEN_LAYER == "quantum, 4 qubits, amplitude loading, 1 layer, PennyLane"
    assert prov["pennylane_version"] == "0.45.1"  # the version of the meta-training (D54)
    assert prov["arm"] == "quant_amp_elo_celo2" and prov["celo2_optax_commit"]
    assert {k: prov[k] for k in RECIPE} == RECIPE
    params = small_tree()
    updates, _ = tx.update(jax.tree.map(jnp.ones_like, params), tx.init(params), params)
    assert all(bool(jnp.all(jnp.isfinite(u))) for u in jax.tree.leaves(updates))


def test_the_committed_weight_file_is_the_pinned_one(cfg):
    """The file in the repository is the one the config pins (D56), and it is the amplitude network."""
    pinned = cfg["optim.quant_amp_elo_celo2"]["theta_sha256"]
    assert pinned == "bb0d80bb435a161e594701481d814df8dcbfef619690def39d3cf796e36d55f2"
    assert sha256_file(QUANT_AMP_THETA_FILE) == pinned
    meta_trained = load_quant_amp_theta(QUANT_AMP_THETA_FILE, pinned)
    weights = meta_trained["ff_mod_stack"]["~"]
    assert "q_theta" in weights and not {"w1", "q_scale", "q_offset"} & set(weights)
    assert sum(int(np.size(w)) for w in weights.values()) == 279
    assert np.asarray(weights["q_theta"]).shape == (4,)


def test_the_arm_has_elo_celo2s_settings_and_its_own_weights(cfg):
    """D54: only the network and its weights differ from ELO-Celo2 (and from the fourth arm)."""
    a, e, q = (cfg[f"optim.{arm}"] for arm in ("quant_amp_elo_celo2", "elo_celo2", "quant_elo_celo2"))
    assert {k: v for k, v in a.items() if k != "theta_sha256"} == {k: v for k, v in e.items() if k != "theta_sha256"}
    assert len({a["theta_sha256"], e["theta_sha256"], q["theta_sha256"]}) == 3


def test_adding_the_fifth_arm_keeps_the_other_arms_run_identity(cfg):
    """The finished runs of the four arms recorded these fingerprints; a resume or a report of them must still
    be accepted after ``[optim.quant_amp_elo_celo2]`` joined the config (D54)."""
    assert config_sha256(cfg, "celo2") == "76408782d46c0c5e63c89f5cb9aa743e925fb49a0e96937768aed2587a423e75"
    assert config_sha256(cfg, "adamw") == "3c243c1a89d6c48c57b02678dfced6e37bfa6cfb4011438835166bc82a4c1ffc"
    assert config_sha256(cfg, "elo_celo2") == "7fa5592d04851e05bd77332271092023917677a0be091c03e1e5b1aed0d77789"
    without = {section: values for section, values in cfg.items() if section != "optim.quant_amp_elo_celo2"}
    assert config_sha256(cfg, "quant_elo_celo2") == config_sha256(without, "quant_elo_celo2")
    optim_sections = {s for s in run_identity(cfg, "quant_amp_elo_celo2") if s.startswith("optim.")}
    assert optim_sections == {"optim.quant_amp_elo_celo2"}


def test_bench_runs_the_arm_on_a_small_tree(theta_path):
    path, sha = theta_path
    assert ARM_SETTINGS["quant_amp_elo_celo2"] == ARM_SETTINGS["elo_celo2"]
    r = bench(
        "quant_amp_elo_celo2", 1e-4, theta_file=path, theta_sha256=sha, n_warmup=1, n_steps=2, params=small_tree()
    )
    assert r["arm"] == "quant_amp_elo_celo2" and r["ms_mean"] > 0 and r["opt_state_mb"] > 0


# ----------------------------------------------------------------------------------------- pairing


def test_building_and_running_the_arm_leaves_numpys_global_generator_alone(theta_path):
    """In fold k every arm must see the same initial weights, batches and augmentations (D22). The study's own
    generators are keyed by seed and fold; this checks that the fifth arm, which loads PennyLane, does not
    consume a number of NumPy's global generator on the way (it did once: PennyLane's device seeding itself)."""
    path, sha = theta_path
    code = f"""
import jax, jax.numpy as jnp
import numpy as np
np.random.seed(123)
keys, position = np.random.get_state()[1].copy(), np.random.get_state()[2]
from segstudy.optim import build_optimizer
from segstudy.bench import small_tree
tx, _ = build_optimizer("quant_amp_elo_celo2", lr=1e-3, total_steps=10, warmup_frac=0.1, weight_decay=0.1,
                        mult_1d=20.0, clip_norm=1.0, bias_correction=True,
                        theta_file={str(path)!r}, theta_sha256={sha!r})
params = small_tree()
jax.jit(tx.update)(jax.tree.map(jnp.ones_like, params), tx.init(params), params)
state = np.random.get_state()
assert (keys == state[1]).all() and position == state[2], "the global NumPy random state moved"
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy())
    assert result.returncode == 0, result.stderr[-2000:]


def test_the_other_arms_never_load_pennylane():
    """ "No existing arm changes" (D54), by construction: a process that builds another arm, or runs the queue,
    the report or the command line, loads neither PennyLane nor the amplitude layer, and ``jax.core`` is as JAX
    ships it. Only building the fifth arm loads them."""
    code = """
import sys
from segstudy.optim import build_optimizer
build_optimizer("adamw", lr=1e-3, total_steps=10, warmup_frac=0.1, weight_decay=0.1)
import segstudy.bench, segstudy.cli, segstudy.jobs, segstudy.queue, segstudy.report, segstudy.train
loaded = sorted(m for m in sys.modules if m == "pennylane" or m.startswith("quantamp"))
assert not loaded, loaded
import jax
assert not hasattr(jax.core, "is_concrete"), "jax.core was patched in a process that does not run the fifth arm"
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy())
    assert result.returncode == 0, result.stderr[-2000:]

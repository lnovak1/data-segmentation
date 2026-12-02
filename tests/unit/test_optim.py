import inspect
import itertools

import jax
import jax.numpy as jnp
import optax
import pytest
from conftest import ELO_THETA_FILE, ELO_THETA_SHA256, THETA_FILE, THETA_SHA256, optimizer_for

from segstudy.model import init_variables
from segstudy.optim import ARMS, build_optimizer, state_nbytes
from segstudy.optim.celo2 import ThetaError, load_theta, param_labels
from segstudy.optim.schedule import make_schedule


@pytest.fixture(scope="module")
def tiny_params():
    return init_variables(jax.random.key(0), (64, 64))["params"]


@pytest.fixture(scope="module")
def small_params():
    """The model tree's kinds of leaves (conv kernels, BatchNorm scale/bias, the 1-unit head), small. Celo2 runs its
    MLP over every element, so an update on the full 14M-parameter tree needs gigabytes; the mechanics do not."""
    keys = jax.random.split(jax.random.key(0), 4)
    return {
        "encoder": {
            "conv1": {"kernel": 0.05 * jax.random.normal(keys[0], (3, 3, 3, 8))},
            "bn1": {"scale": jnp.ones((8,)), "bias": jnp.zeros((8,))},
        },
        "decoder": {"conv": {"kernel": 0.05 * jax.random.normal(keys[1], (3, 3, 8, 8))}},
        "segmentation_head": {
            "conv": {"kernel": 0.05 * jax.random.normal(keys[2], (3, 3, 8, 1)), "bias": jnp.zeros((1,))}
        },
    }


@pytest.fixture(scope="module")
def small_grads(small_params):
    return jax.tree.map(lambda p: jnp.full_like(p, 0.01), small_params)


def test_routing(tiny_params):
    labels = param_labels(tiny_params)
    assert labels["encoder"]["conv1"]["kernel"] == "celo2" and labels["encoder"]["bn1"]["scale"] == "adam"
    assert labels["segmentation_head"]["conv"]["bias"] == "adam"
    assert labels["decoder"]["blocks_0"]["conv1"]["conv"]["kernel"] == "celo2"


def test_schedule_shape():
    s = make_schedule(1e-4, 1000, 0.05)
    assert float(s(0)) == 0.0 and float(s(50)) == pytest.approx(1e-4, rel=1e-6) and float(s(1000)) == 0.0
    assert float(s(25)) == pytest.approx(0.5e-4, rel=1e-6) and float(s(500)) < 1e-4


def test_state_nbytes_is_larger_for_celo2(cfg, small_params):
    sizes = {arm: state_nbytes(optimizer_for(cfg, arm, 1e-3, 10)[0].init(small_params)) for arm in ARMS}
    param_bytes = sum(p.nbytes for p in jax.tree.leaves(small_params))
    assert sizes["adamw"] >= 2 * param_bytes and sizes["celo2"] > sizes["adamw"]
    assert sizes["elo_celo2"] >= sizes["celo2"]  # the same accumulators (the clip keeps no state)
    assert sizes["quant_elo_celo2"] == sizes["elo_celo2"]  # the circuit keeps nothing between steps
    assert sizes["quant_amp_elo_celo2"] == sizes["elo_celo2"]  # neither does the amplitude circuit


def test_theta_hash_refusal(tmp_path):
    (tmp_path / "t.state").write_bytes(b"not theta")
    with pytest.raises(ThetaError, match="sha256"):
        load_theta(tmp_path / "t.state", "3cc2eb5f" + "0" * 56)


@pytest.mark.parametrize("arm", ARMS)
def test_three_steps_change_params_and_stay_finite(arm, cfg, small_params, small_grads):
    tx, prov = optimizer_for(cfg, arm, 1e-3, 10)
    params, state = small_params, tx.init(small_params)
    for _ in range(3):
        updates, state = tx.update(small_grads, state, params)
        params = optax.apply_updates(params, updates)
    changed = jax.tree.leaves(jax.tree.map(lambda a, b: bool(jnp.any(a != b)), params, small_params))
    assert any(changed) and all(bool(jnp.all(jnp.isfinite(p))) for p in jax.tree.leaves(params))
    assert prov["arm"] == arm and prov["lr"] == 1e-3


@pytest.mark.parametrize("arm", ARMS)
def test_weight_decay_reaches_1d_params_in_both_arms(arm, cfg, small_params):
    params = jax.tree.map(lambda p: p, small_params)
    params["segmentation_head"]["conv"]["bias"] = jnp.ones((1,))
    zeros = jax.tree.map(jnp.zeros_like, params)
    tx, _ = optimizer_for(cfg, arm, 1e-2, 100)  # 5 warm-up steps
    state = tx.init(params)
    for _ in range(8):
        updates, state = tx.update(zeros, state, params)
        params = optax.apply_updates(params, updates)
    assert float(params["segmentation_head"]["conv"]["bias"][0]) < 1.0


def test_arm_modules_are_separate():
    """One module per optimizer (teaching rule); Celo2 hands 1-D parameters to AdamW, so it names it."""
    import segstudy.optim.adamw as adamw_module
    import segstudy.optim.celo2 as celo2_module

    assert "celo2" not in inspect.getsource(adamw_module).lower()
    assert "optax.adamw(" in inspect.getsource(celo2_module)
    assert ARMS == ("celo2", "adamw", "elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2")


def test_elo_celo2_has_its_own_module_built_on_celo2():
    """ELO changes Celo2's weights and recipe, not its forward pass: the arm reuses ``scale_by_celo2``."""
    import segstudy.optim.celo2 as celo2_module
    import segstudy.optim.elo_celo2 as elo_module

    assert "ELO" not in inspect.getsource(celo2_module) and "elo_celo2" not in inspect.getsource(celo2_module)
    assert "scale_by_celo2(" in inspect.getsource(elo_module)


def test_celo2_needs_the_pinned_theta():
    with pytest.raises(ValueError, match="theta"):
        build_optimizer("celo2", lr=1e-3, total_steps=10, warmup_frac=0.05, weight_decay=0.1, mult_1d=1.0)
    _, prov = build_optimizer(
        "celo2",
        lr=1e-3,
        total_steps=10,
        warmup_frac=0.05,
        weight_decay=0.1,
        mult_1d=1.0,
        theta_file=THETA_FILE,
        theta_sha256=THETA_SHA256,
    )
    assert prov["theta_sha256"] == THETA_SHA256 and prov["mult_1d"] == 1.0


def test_elo_celo2_needs_its_theta_and_its_three_settings():
    common = {"lr": 1e-3, "total_steps": 10, "warmup_frac": 0.05, "weight_decay": 0.1}
    theta = {"theta_file": ELO_THETA_FILE, "theta_sha256": ELO_THETA_SHA256}
    with pytest.raises(ValueError, match="theta"):
        build_optimizer("elo_celo2", **common, mult_1d=20.0, clip_norm=1.0, bias_correction=True)
    with pytest.raises(ValueError, match="clip_norm"):
        build_optimizer("elo_celo2", **common, **theta, mult_1d=20.0, bias_correction=True)
    with pytest.raises(ValueError, match="bias_correction"):
        build_optimizer("elo_celo2", **common, **theta, mult_1d=20.0, clip_norm=1.0)
    _, prov = build_optimizer("elo_celo2", **common, **theta, mult_1d=20.0, clip_norm=1.0, bias_correction=True)
    assert prov["theta_sha256"] == ELO_THETA_SHA256 and prov["theta_repo"] == "DiamondXL/elo-celo2"
    assert (prov["mult_1d"], prov["clip_norm"], prov["bias_correction"]) == (20.0, 1.0, True)
    assert (
        prov["celo2_optax_commit"]
        == build_optimizer("celo2", **common, mult_1d=1.0, theta_file=THETA_FILE, theta_sha256=THETA_SHA256)[1][
            "celo2_optax_commit"
        ]
    )


def test_the_arms_take_different_first_steps(cfg, small_params, small_grads):
    """Same parameters, same gradient, same learning rate: four update rules, four results."""
    steps = {}
    for arm in ARMS:
        tx, _ = optimizer_for(cfg, arm, 1e-3, 10)
        state = tx.init(small_params)
        for _ in range(2):  # the schedule is 0 at step 0
            updates, state = tx.update(small_grads, state, small_params)
        steps[arm] = updates["decoder"]["conv"]["kernel"]
    for a, b in itertools.combinations(ARMS, 2):
        assert float(jnp.abs(steps[a] - steps[b]).max()) > 1e-6, (a, b)


def test_unknown_arm_is_refused():
    with pytest.raises(ValueError, match="muon"):
        build_optimizer("muon", lr=1e-3, total_steps=10, warmup_frac=0.05, weight_decay=0.1)

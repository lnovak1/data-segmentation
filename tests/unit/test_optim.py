import jax
import jax.numpy as jnp
import optax
import pytest

from segstudy.model import init_variables
from segstudy.optim import ThetaError, build_optimizer, load_theta, make_schedule, param_labels


@pytest.fixture(scope="module")
def tiny_params():
    return init_variables(jax.random.key(0), (64, 64))["params"]


@pytest.fixture(scope="module")
def tiny_grads(tiny_params):
    return jax.tree.map(lambda p: jnp.full_like(p, 0.01), tiny_params)


def test_routing(tiny_params):
    labels = param_labels(tiny_params)
    assert labels["encoder"]["conv1"]["kernel"] == "celo2" and labels["encoder"]["bn1"]["scale"] == "adam"
    assert labels["segmentation_head"]["conv"]["bias"] == "adam"
    assert labels["decoder"]["blocks_0"]["conv1"]["conv"]["kernel"] == "celo2"


def test_schedule_shape():
    s = make_schedule(1e-4, 1000, 0.05)
    assert float(s(0)) == 0.0 and float(s(50)) == pytest.approx(1e-4, rel=1e-6) and float(s(1000)) == 0.0
    assert float(s(25)) == pytest.approx(0.5e-4, rel=1e-6) and float(s(500)) < 1e-4


def test_state_nbytes_is_larger_for_celo2(cfg, tiny_params):
    from segstudy.optim import state_nbytes

    sizes = {arm: state_nbytes(build_optimizer(cfg, arm, 1e-3, 10)[0].init(tiny_params)) for arm in ("celo2", "adamw")}
    param_bytes = sum(p.nbytes for p in jax.tree.leaves(tiny_params))
    assert sizes["adamw"] >= 2 * param_bytes and sizes["celo2"] > sizes["adamw"]


def test_theta_hash_refusal(tmp_path):
    (tmp_path / "t.state").write_bytes(b"not theta")
    with pytest.raises(ThetaError, match="sha256"):
        load_theta(tmp_path / "t.state", "3cc2eb5f" + "0" * 56)


@pytest.mark.parametrize("arm", ["celo2", "adamw"])
def test_three_steps_change_params_and_stay_finite(arm, cfg, tiny_params, tiny_grads):
    tx, prov = build_optimizer(cfg, arm, 1e-3, total_steps=10)
    params, state = tiny_params, tx.init(tiny_params)
    for _ in range(3):
        updates, state = tx.update(tiny_grads, state, params)
        params = optax.apply_updates(params, updates)
    changed = jax.tree.leaves(jax.tree.map(lambda a, b: bool(jnp.any(a != b)), params, tiny_params))
    assert any(changed) and all(bool(jnp.all(jnp.isfinite(p))) for p in jax.tree.leaves(params))
    assert prov["arm"] == arm and prov["lr"] == 1e-3


@pytest.mark.parametrize("arm", ["celo2", "adamw"])
def test_weight_decay_reaches_1d_params_in_both_arms(arm, cfg, tiny_params):
    params = jax.tree.map(lambda p: p, tiny_params)
    params["segmentation_head"]["conv"]["bias"] = jnp.ones((1,))
    zeros = jax.tree.map(jnp.zeros_like, params)
    tx, _ = build_optimizer(cfg, arm, 1e-2, total_steps=100)  # 5 warm-up steps
    state = tx.init(params)
    for _ in range(8):
        updates, state = tx.update(zeros, state, params)
        params = optax.apply_updates(params, updates)
    assert float(params["segmentation_head"]["conv"]["bias"][0]) < 1.0

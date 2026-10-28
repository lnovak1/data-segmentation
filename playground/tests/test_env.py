"""The installed JAX stack can run one official Celo2 update (spec §10, version risk)."""
from pathlib import Path

CELO2_THETA = Path(__file__).resolve().parents[1] / "celo2" / "theta.state"


def test_celo2_update_runs_on_toy_tree():
    import jax.numpy as jnp
    import optax
    from celo2_optax import load_checkpoint, scale_by_celo2

    theta = load_checkpoint(str(CELO2_THETA))
    params = {"w": jnp.ones((3, 3, 4, 8))}
    tx = optax.chain(scale_by_celo2(theta, orthogonalize=True), optax.scale(-1e-3))
    state = tx.init(params)
    upd, _ = tx.update({"w": jnp.full((3, 3, 4, 8), 0.1)}, state, params)
    assert upd["w"].shape == (3, 3, 4, 8) and bool(jnp.all(jnp.isfinite(upd["w"])))

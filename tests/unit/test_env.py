"""The installed JAX stack can run one official Celo2 update (spec §10, version risk)."""

from pathlib import Path

import pytest
from conftest import CFG, THETA_FILE, skip_or_fail


def test_celo2_update_runs_on_toy_tree():
    import jax.numpy as jnp
    import optax
    from celo2_optax import load_checkpoint, scale_by_celo2

    theta = load_checkpoint(str(THETA_FILE))
    params = {"w": jnp.ones((3, 3, 4, 8))}
    tx = optax.chain(scale_by_celo2(theta, orthogonalize=True), optax.scale(-1e-3))
    state = tx.init(params)
    upd, _ = tx.update({"w": jnp.full((3, 3, 4, 8), 0.1)}, state, params)
    assert upd["w"].shape == (3, 3, 4, 8) and bool(jnp.all(jnp.isfinite(upd["w"])))


@pytest.mark.gpu
def test_gpu_allocates_one_block_of_more_than_4_gib():
    """The train step (batch 8, 512² crops) needs one ~4.1 GiB block. Under WSL2, XLA's default
    allocator cannot hand out a block of 4 GiB or more; ``apply_xla_flags`` works around it. A fresh
    process, because XLA reads its flags once, when the backend starts."""
    import subprocess
    import sys

    code = (
        "import sys, jax, jax.numpy as jnp\n"
        "from segstudy.config import apply_xla_flags, load_config\n"
        f"apply_xla_flags(load_config({str(CFG)!r}))\n"
        "if jax.default_backend() != 'gpu': sys.exit(3)\n"
        "jnp.zeros((int(4.5 * 2**30) // 4,), jnp.float32).block_until_ready()\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True
    )
    if r.returncode == 3:
        skip_or_fail("no GPU", "SEGSTUDY_REQUIRE_GPU")
    assert r.returncode == 0, r.stderr[-800:]

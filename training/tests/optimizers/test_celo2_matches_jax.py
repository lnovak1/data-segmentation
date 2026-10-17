"""The thesis's correctness claim: our PyTorch Celo2 equals the official JAX/Optax Celo2.

Runs both on the same random parameters and gradients (2-D and 4-D shapes, including the
one-channel segmentation head and 1×1 convolutions, plus a bias routed to AdamW) for 50
steps and asserts the parameters agree to a relative error of 1e-5 after **every** step.
Needs the ``jaxref`` extra; JAX is a test-only dependency.
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.jaxref
celo2_optax = pytest.importorskip("celo2_optax")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

from dentseg.optimizers.celo2 import Celo2, from_jax_layout, to_jax_layout  # noqa: E402
from dentseg.optimizers.celo2_checkpoint import download_theta, load_theta  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")

SHAPES_JAX = {"conv": (3, 3, 8, 16), "head": (3, 3, 16, 1), "pointwise": (1, 1, 4, 8),
              "dense": (24, 32), "square": (16, 16), "bias": (16,)}


def test_decoder_equals_flax_loader():
    path = download_theta()
    ref = celo2_optax.load_checkpoint(str(path))["ff_mod_stack"]["~"]
    ours = load_theta(path)
    assert set(ref) == set(ours)
    assert all(np.array_equal(np.asarray(ref[k]), ours[k].numpy()) for k in ref)


def test_50_steps_match_reference():
    rng = np.random.default_rng(1234)
    params0 = {k: (rng.normal(size=s) * 0.1).astype(np.float32) for k, s in SHAPES_JAX.items()}
    grads = [{k: (rng.normal(size=s) * 0.05).astype(np.float32) for k, s in SHAPES_JAX.items()} for _ in range(50)]
    theta = celo2_optax.load_checkpoint(str(download_theta()))
    tx = optax.multi_transform(
        {"celo2": optax.chain(celo2_optax.scale_by_celo2(theta, orthogonalize=True),
                              optax.add_decayed_weights(0.1), optax.scale_by_learning_rate(1e-3)),
         "adam": optax.adamw(1e-3, 0.9, 0.95, weight_decay=0.1)},
        param_labels=lambda ps: {k: ("adam" if v.ndim <= 1 else "celo2") for k, v in ps.items()})
    jp = {k: jnp.asarray(v) for k, v in params0.items()}
    state = tx.init(jp)

    tp = {k: torch.nn.Parameter(from_jax_layout(torch.from_numpy(v.copy())) if v.ndim >= 2
                                else torch.from_numpy(v.copy())) for k, v in params0.items()}
    opt = Celo2(list(tp.values()), lr=1e-3, weight_decay=0.1, theta=load_theta(download_theta()))

    for t, g in enumerate(grads):
        u, state = tx.update({k: jnp.asarray(v) for k, v in g.items()}, state, jp)
        jp = optax.apply_updates(jp, u)
        for k, v in g.items():
            gt = torch.from_numpy(v.copy())
            tp[k].grad = from_jax_layout(gt) if v.ndim >= 2 else gt
        opt.step()
        for k in SHAPES_JAX:
            ours = to_jax_layout(tp[k].detach()).numpy() if tp[k].ndim >= 2 else tp[k].detach().numpy()
            np.testing.assert_allclose(ours, np.asarray(jp[k]), rtol=1e-5, atol=1e-6,
                                       err_msg=f"step {t}, tensor {k}")

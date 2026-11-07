"""How big a step each arm takes: the numbers in docs/findings/2026-11-01-celo2-vs-adamw-update.md.

Feeds one toy 3×3 64→128 kernel the same gradients under Celo2 and Adam for 50 steps and prints the RMS
of the last update, before weight decay and the learning rate. Also prints the size of Celo2's learned
network and the two axes its factored statistics use on this model's kernel shapes.

Usage:
    JAX_PLATFORMS=cpu .venv/Scripts/python.exe -I analysis/step_size.py
"""
import jax
import jax.numpy as jnp
import optax
from celo2_optax import factored_dims, load_checkpoint, scale_by_celo2

SHAPE = (3, 3, 64, 128)
KERNELS = {"stem": (7, 7, 3, 64), "conv 3x3": SHAPE, "shortcut 1x1": (1, 1, 64, 128), "head": (3, 3, 16, 1)}
N_STEPS = 50

theta = load_checkpoint("celo2/theta.state")
print("learned weights:", sum(x.size for x in jax.tree.leaves(theta)))
for name, shape in KERNELS.items():
    print(f"{name:14s}{str(shape):18s}factored axes {factored_dims(shape)}")

key_p, key_g = jax.random.split(jax.random.PRNGKey(0))
params = {"k": 0.05 * jax.random.normal(key_p, SHAPE)}
fixed_grad = jax.random.normal(key_g, SHAPE)


def last_step_rms(tx, grad_at) -> float:
    state = tx.init(params)
    for i in range(N_STEPS):
        updates, state = tx.update({"k": grad_at(i)}, state, params)
    return float(jnp.sqrt(jnp.mean(updates["k"] ** 2)))


def noise(scale):
    return lambda i: scale * jax.random.normal(jax.random.PRNGKey(i), SHAPE)


CASES = {"noise, scale 1": noise(1.0), "noise, scale 1e-3": noise(1e-3), "noise, scale 1e-6": noise(1e-6),
         "constant": lambda i: fixed_grad, "zero": lambda i: 0 * fixed_grad}

celo2 = scale_by_celo2(theta, orthogonalize=True)
adam = optax.scale_by_adam(0.9, 0.999)
for name, grad_at in CASES.items():
    print(f"{name:20s}celo2 {last_step_rms(celo2, grad_at):.4f}   adam {last_step_rms(adam, grad_at):.4f}")

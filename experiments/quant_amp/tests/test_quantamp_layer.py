"""The amplitude-loading layer, run by PennyLane, checked against explicit 16 × 16 gate matrices.

PennyLane produces the results of this test, so it is checked the other way round from Quant-ELO-Celo2: an
independent NumPy computation in float64, written from the circuit's description, is the reference.
"""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from quantamp.layer import N_PARAMS, PARAM_SHAPES, amplitude_layer, draw, load_amplitudes

RNG = np.random.default_rng(20261201)
H = np.maximum(RNG.normal(size=(6, 8)), 0).astype(np.float32)  # like the ReLU outputs the layer receives
THETA = RNG.uniform(-np.pi, np.pi, size=4).astype(np.float32)
RING = ((0, 1), (1, 2), (2, 3), (3, 0))


# --- the reference: explicit matrices, qubit 0 the most significant bit of the basis index ---
I2 = np.eye(2)
Z = np.diag([1.0, -1.0])
X = np.array([[0.0, 1.0], [1.0, 0.0]])
HAD = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)


def ry(angle: float) -> np.ndarray:
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array([[c, -s], [s, c]])


def on_qubit(gate: np.ndarray, qubit: int) -> np.ndarray:
    out = np.eye(1)
    for q in range(4):
        out = np.kron(out, gate if q == qubit else I2)
    return out


def cnot(control: int, target: int) -> np.ndarray:
    keep, flip = np.eye(1), np.eye(1)
    for q in range(4):
        keep = np.kron(keep, np.diag([1.0, 0.0]) if q == control else I2)
        flip = np.kron(flip, np.diag([0.0, 1.0]) if q == control else (X if q == target else I2))
    return keep + flip


def dense(h: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """The eight read-out values for one input, from the circuit's description."""
    v = np.concatenate([np.asarray(h, np.float64), [1.0], np.zeros(7)])
    state = v / np.linalg.norm(v)
    for q in range(4):
        state = on_qubit(HAD, q) @ state
    for q in range(4):
        state = on_qubit(ry(float(theta[q])), q) @ state
    for control, target in RING:
        state = cnot(control, target) @ state
    singles = [state @ on_qubit(Z, q) @ state for q in range(4)]
    pairs = [state @ on_qubit(Z, a) @ on_qubit(Z, b) @ state for a, b in RING]
    return np.array(singles + pairs)


# --- the tests ---
def test_parameter_count_is_4():
    assert PARAM_SHAPES == {"q_theta": (4,)} and N_PARAMS == 4


def test_loading_puts_the_inputs_and_the_constant_in_the_first_nine_amplitudes():
    v = np.asarray(load_amplitudes(jnp.asarray([3.0, 0, 0, 0, 0, 0, 0, 4.0])))
    np.testing.assert_allclose(v, np.array([3, 0, 0, 0, 0, 0, 0, 4, 1] + [0] * 7) / np.sqrt(26), atol=1e-6)


def test_matches_dense_matrices():
    got = np.asarray(amplitude_layer(jnp.asarray(H), jnp.asarray(THETA)))
    for i in range(6):
        np.testing.assert_allclose(got[i], dense(H[i], THETA), atol=1e-5)


def test_zero_input_is_the_state_1000_and_is_finite():
    """Review Focus 1: every ReLU output of the first layer can be zero; the constant keeps the state valid."""
    value, grads = jax.value_and_grad(lambda h, t: amplitude_layer(h, t).sum(), argnums=(0, 1))(
        jnp.zeros((2, 8)), jnp.asarray(THETA)
    )
    np.testing.assert_allclose(
        np.asarray(amplitude_layer(jnp.zeros(8), jnp.asarray(THETA))), dense(np.zeros(8), THETA), atol=1e-6
    )
    assert np.isfinite(value) and all(np.all(np.isfinite(g)) for g in grads)


def test_the_size_of_the_input_matters():
    small = amplitude_layer(jnp.asarray(H), jnp.asarray(THETA))
    large = amplitude_layer(jnp.asarray(10 * H), jnp.asarray(THETA))
    assert np.max(np.abs(np.asarray(small - large))) > 1e-2


def test_huge_inputs_stay_finite_and_normalised():
    """Review Focus 2: a plain norm of 1e30 overflows in float32."""
    h = jnp.asarray([1e30, 0, 0, 0, 0, 0, 0, 1e30], jnp.float32)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(load_amplitudes(h))), 1.0, atol=1e-6)
    assert np.all(np.isfinite(np.asarray(amplitude_layer(h, jnp.asarray(THETA)))))


def test_outputs_are_expectation_values():
    assert np.all(np.abs(np.asarray(amplitude_layer(jnp.asarray(H), jnp.asarray(THETA)))) <= 1 + 1e-6)


def test_any_leading_shape_and_jit():
    h = jnp.reshape(jnp.tile(jnp.asarray(H), (10, 1))[:56], (7, 2, 4, 8))
    got = jax.jit(amplitude_layer)(h, jnp.asarray(THETA))
    assert got.shape == (7, 2, 4, 8)
    np.testing.assert_allclose(got.reshape(-1, 8)[:6], amplitude_layer(jnp.asarray(H), jnp.asarray(THETA)), atol=1e-6)


def test_vmap_over_the_weights_equals_one_call_per_copy():
    """Review Focus 3: the meta-gradient estimator batches the weights while the state is already batched."""
    thetas = jnp.stack([jnp.asarray(THETA), jnp.asarray(THETA) + 0.5, -jnp.asarray(THETA)])
    hs = jnp.stack([jnp.asarray(H), 2 * jnp.asarray(H), jnp.asarray(H)[::-1]])
    got = jax.jit(jax.vmap(amplitude_layer))(hs, thetas)
    for k in range(3):
        np.testing.assert_allclose(got[k], amplitude_layer(hs[k], thetas[k]), atol=1e-6)
    g = jax.grad(lambda h, t: (jax.vmap(amplitude_layer)(h, t) ** 2).sum(), argnums=1)(hs, thetas)
    assert g.shape == (3, 4) and np.all(np.isfinite(g)) and np.any(g != 0)


def test_drawing_shows_the_gates_in_order():
    text = draw()
    assert all(s in text for s in ("|Ψ⟩", "H", "RY", "<Z>")) and text.index("H") < text.index("RY")


def test_importing_and_running_the_layer_leaves_numpys_global_random_state_alone():
    # The host program (ELO's trainer, the segmentation pipeline) draws its batches and initial weights from
    # seeded generators. An import that consumes a number from NumPy's global generator shifts that stream, so
    # "seed k" would no longer be the same problem as seed k of another optimizer.
    code = """
import jax.numpy as jnp  # the host has JAX loaded before it seeds its generators
import numpy as np
np.random.seed(123)
keys, position = np.random.get_state()[1].copy(), np.random.get_state()[2]
from quantamp.layer import amplitude_layer  # loads PennyLane and builds the device
amplitude_layer(jnp.ones(8), jnp.zeros(4))
state = np.random.get_state()
assert (keys == state[1]).all() and position == state[2], "the global NumPy random state moved"
"""
    # The child process must find the package as this one does (src/ of the repository, three levels up).
    source = str(Path(__file__).resolve().parents[3] / "src")
    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr[-2000:]


def test_the_layer_runs_under_jit_in_this_jax_version():
    # PennyLane 0.45.1 asks jax.core.is_concrete, which JAX removed after 0.9: without quantamp._jax_compat the
    # layer does not trace in the study's environment (JAX 0.12).
    out = jax.jit(amplitude_layer)(jnp.asarray(H), jnp.asarray(THETA))
    np.testing.assert_allclose(np.asarray(out), np.stack([dense(h, THETA) for h in H]), atol=1e-5)


def test_jax_core_is_concrete_is_jaxs_own_function():
    """PennyLane asks ``jax.core.is_concrete``. Where JAX no longer exports it, quantamp puts JAX's own
    function back, not a look-alike, so both environments run the same predicate."""
    import jax._src.core as internal

    from quantamp import _jax_compat

    assert _jax_compat.ensure_is_concrete() is False  # importing the layer already settled it
    assert jax.core.is_concrete is internal.is_concrete
    assert jax.core.is_concrete(jnp.ones(2)) is True
    seen = []
    jax.jit(lambda x: seen.append(jax.core.is_concrete(x)) or x)(jnp.ones(2))
    jax.grad(lambda x: seen.append(jax.core.is_concrete(x)) or x**2)(1.0)
    assert seen == [False, True]  # a tracer of jit has no value; a tracer of grad outside jit carries one

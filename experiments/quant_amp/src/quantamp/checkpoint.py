"""The weights (``theta``) of the amplitude network: initialisation, checking and averaging.

The weights are the tree Haiku gives the network of :mod:`quantamp.transformation`:
``{"ff_mod_stack": {"~": {name: array}}}``, 279 values in 17 tensors (``q_theta`` is the circuit's).

The meta-training code of the ELO authors writes them as ``.pickle`` files, one every 500 outer steps. As for
ELO-Celo2 and Quant-ELO-Celo2, the weights that are evaluated are the mean of the last checkpoints (outer
steps 97,500 to 100,000). :func:`check_theta` refuses a tree that is not this network, so that a checkpoint
of another network (Quant-ELO-Celo2's 347-value files, say) cannot be averaged or evaluated by mistake.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from quantamp.transformation import AmpCelo2Transformation

STACK = "ff_mod_stack"  # the name celo2_optax gives the network's weights
SCOPE = "~"  # Haiku's name for parameters created outside any module


def init_theta(seed: int = 0) -> dict:
    """Untrained weights: the network's own initialisation, from ``seed``."""
    theta: dict = AmpCelo2Transformation().init_meta_params(jax.random.PRNGKey(seed))
    return theta


@functools.cache
def expected_shapes() -> dict[str, tuple[int, ...]]:
    """The name and shape of every tensor of the amplitude network (279 values)."""
    return {name: tuple(value.shape) for name, value in init_theta()[STACK][SCOPE].items()}


def _leaves(theta: Any, where: str) -> dict[str, np.ndarray]:
    """The tensors of ``theta`` as float32 NumPy arrays, or ``ValueError`` naming the first difference."""
    if not isinstance(theta, dict) or not isinstance(theta.get(STACK), dict) or SCOPE not in theta[STACK]:
        raise ValueError(f"{where}: no {STACK!r}/{SCOPE!r} tree; this is not a learned-optimizer weight tree")
    leaves, expected = theta[STACK][SCOPE], expected_shapes()
    missing, extra = sorted(set(expected) - set(leaves)), sorted(set(leaves) - set(expected))
    if missing or extra:
        raise ValueError(
            f"{where}: not the amplitude network: missing tensors {missing}, extra tensors {extra} "
            "(q_theta of shape (4,) is this network's; w1/b1 are Celo2's, q_scale/q_offset Quant-ELO-Celo2's)"
        )
    out = {}
    for name, shape in expected.items():
        value = np.asarray(leaves[name])
        if tuple(value.shape) != shape:
            raise ValueError(f"{where}: {name} has shape {tuple(value.shape)}, expected shape {shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{where}: {name} has values that are not finite")
        out[name] = value.astype(np.float32)
    return out


def check_theta(theta: Any, where: str) -> None:
    """Raise ``ValueError`` unless ``theta`` is this network's weights with finite values."""
    _leaves(theta, where)


def average_thetas(thetas: Sequence[dict]) -> dict:
    """The mean of each tensor over ``thetas`` (computed in float64, returned as float32 JAX arrays)."""
    if not thetas:
        raise ValueError("no checkpoints to average")
    checked = [_leaves(theta, f"checkpoint {i}") for i, theta in enumerate(thetas)]
    mean = {name: np.mean([c[name].astype(np.float64) for c in checked], axis=0) for name in expected_shapes()}
    return {STACK: {SCOPE: {name: jnp.asarray(value, jnp.float32) for name, value in mean.items()}}}


__all__ = ["SCOPE", "STACK", "average_thetas", "check_theta", "expected_shapes", "init_theta"]

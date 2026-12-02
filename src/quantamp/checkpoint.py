"""The weights (``theta``) of the amplitude network: initialisation, checking and averaging.

The weights are the tree Haiku gives the network of :mod:`quantamp.transformation`:
``{"ff_mod_stack": {"~": {name: array}}}``, 279 values in 17 tensors (``q_theta`` is the circuit's).

The meta-training code of the ELO authors writes them as ``.pickle`` files, one every 500 outer steps. As for
ELO-Celo2 and Quant-ELO-Celo2, the weights that are evaluated are the mean of the last checkpoints (outer
steps 97,500 to 100,000). :func:`check_theta` refuses a tree that is not this network, so that a checkpoint
of another network (Quant-ELO-Celo2's 347-value files, say) cannot be averaged or evaluated by mistake.

**The file the study reads (D56).** The study pins every weight file by its SHA-256 and stores its own in the
format of Flax (msgpack). :func:`save_theta` writes that file and returns its hash; :func:`load_theta` reads
it, or a ``.pickle`` of the meta-training, refuses a file with another hash than the pinned one, and always
checks that the tree is this network. The conversion changes no value::

    python -m quantamp.checkpoint convert averaged.pickle quant_amp_elo_celo2_theta.msgpack

Every refusal of this module is a :class:`ThetaFileError`.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np

from quantamp.transformation import AmpCelo2Transformation

STACK = "ff_mod_stack"  # the name celo2_optax gives the network's weights
SCOPE = "~"  # Haiku's name for parameters created outside any module


class ThetaFileError(ValueError):
    """A weight tree or file that is not the amplitude network's, has another hash, or cannot be read.

    It is a ``ValueError``, which is what this module raised before the study read its files.
    """


def init_theta(seed: int = 0) -> dict:
    """Untrained weights: the network's own initialisation, from ``seed``."""
    theta: dict = AmpCelo2Transformation().init_meta_params(jax.random.PRNGKey(seed))
    return theta


@functools.cache
def expected_shapes() -> dict[str, tuple[int, ...]]:
    """The name and shape of every tensor of the amplitude network (279 values)."""
    return {name: tuple(value.shape) for name, value in init_theta()[STACK][SCOPE].items()}


def _leaves(theta: Any, where: str) -> dict[str, np.ndarray]:
    """The tensors of ``theta`` as float32 NumPy arrays, or ``ThetaFileError`` naming the first difference."""
    if not isinstance(theta, dict) or not isinstance(theta.get(STACK), dict) or SCOPE not in theta[STACK]:
        raise ThetaFileError(f"{where}: no {STACK!r}/{SCOPE!r} tree; this is not a learned-optimizer weight tree")
    leaves, expected = theta[STACK][SCOPE], expected_shapes()
    missing, extra = sorted(set(expected) - set(leaves)), sorted(set(leaves) - set(expected))
    if missing or extra:
        raise ThetaFileError(
            f"{where}: not the amplitude network: missing tensors {missing}, extra tensors {extra} "
            "(q_theta of shape (4,) is this network's; w1/b1 are Celo2's, q_scale/q_offset Quant-ELO-Celo2's)"
        )
    out = {}
    for name, shape in expected.items():
        value = np.asarray(leaves[name])
        if tuple(value.shape) != shape:
            raise ThetaFileError(f"{where}: {name} has shape {tuple(value.shape)}, expected shape {shape}")
        if not np.all(np.isfinite(value)):
            raise ThetaFileError(f"{where}: {name} has values that are not finite")
        out[name] = value.astype(np.float32)
    return out


def check_theta(theta: Any, where: str) -> None:
    """Raise ``ThetaFileError`` unless ``theta`` is this network's weights with finite values."""
    _leaves(theta, where)


def average_thetas(thetas: Sequence[dict]) -> dict:
    """The mean of each tensor over ``thetas`` (computed in float64, returned as float32 JAX arrays)."""
    if not thetas:
        raise ThetaFileError("no checkpoints to average")
    checked = [_leaves(theta, f"checkpoint {i}") for i, theta in enumerate(thetas)]
    mean = {name: np.mean([c[name].astype(np.float64) for c in checked], axis=0) for name in expected_shapes()}
    return {STACK: {SCOPE: {name: jnp.asarray(value, jnp.float32) for name, value in mean.items()}}}


def _tree(leaves: dict[str, np.ndarray]) -> dict:
    return {STACK: {SCOPE: {name: jnp.asarray(value, jnp.float32) for name, value in leaves.items()}}}


def save_theta(path: Path, theta: dict) -> str:
    """Write ``theta`` to ``path`` (Flax msgpack) and return the file's SHA-256.

    Nothing is written if the tree is not this network's or holds a value that is not finite.
    """
    leaves = _leaves(theta, "theta to save")
    data = flax.serialization.to_bytes({STACK: {SCOPE: leaves}})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load_theta(path: Path, sha256: str | None = None) -> dict:
    """The weights in ``path``: a Flax msgpack file, or a ``.pickle`` written by the meta-training.

    With ``sha256``, the file must have that hash. The tree is always checked: only the amplitude network's
    weights, with finite values, are returned.
    """
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ThetaFileError(f"{path}: cannot be read ({error})") from error
    actual = hashlib.sha256(data).hexdigest()
    if sha256 is not None and actual != sha256:
        raise ThetaFileError(f"{path}: sha256 {actual} != pinned {sha256}")
    try:
        # The pickles are this study's own files, from its own meta-training run; nothing downloaded is read.
        tree = pickle.loads(data) if path.suffix == ".pickle" else flax.serialization.msgpack_restore(data)
    except Exception as error:  # msgpack and pickle raise several unrelated types for bytes they cannot read
        raise ThetaFileError(f"{path}: not a weight file this module can read ({error})") from error
    return _tree(_leaves(tree, str(path)))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m quantamp.checkpoint", description="Weight files of Quant-Amp.")
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="write a meta-training .pickle as the study's .msgpack file")
    convert.add_argument("source", type=Path)
    convert.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    sha = save_theta(args.out, load_theta(args.source))
    print(f"{args.out}  sha256 {sha}")


__all__ = [
    "SCOPE",
    "STACK",
    "ThetaFileError",
    "average_thetas",
    "check_theta",
    "expected_shapes",
    "init_theta",
    "load_theta",
    "save_theta",
]


if __name__ == "__main__":
    main()

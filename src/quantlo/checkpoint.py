"""Weight files of the quantum update network: create, save, load, and average.

The weights (``theta``) are the tree Haiku gives the network of :mod:`quantlo.transformation`:

    {"ff_mod_stack": {"~": {"w0__0": …, …, "w0__13": …, "b0": …,          first layer   (248 values)
                            "q_scale": …, "q_offset": …, "q_theta": …,     the circuit   (72 values)
                            "w2": …, "b2": …}}}                            output layer  (27 values)

A file holds that tree in Flax's msgpack format, the format ``celo2_optax`` uses for Celo2's weights. Two
things are checked whenever a file is read or written, because a wrong weight file would not crash the
training, it would silently train with another optimizer:

* the SHA-256 of the file, when the caller pins one (the study pins every weight file it uses);
* that the tree has exactly the quantum network's tensors, with their shapes and finite values. Celo2's or
  ELO-Celo2's weights (which have ``w1`` and ``b1`` where this network has the circuit) are refused by name.

:func:`average_thetas` is the plain mean of several checkpoints of one meta-training run. The study uses the
mean of the last checkpoints instead of the very last one, which depends less on where the run happened to
stop.

Command line::

    python -m quantlo.checkpoint init OUT [--seed N]         # untrained weights (for tests and timing)
    python -m quantlo.checkpoint average OUT IN [IN ...]     # the mean of checkpoints

Each prints the SHA-256 of the file it wrote.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import flax
import jax
import jax.numpy as jnp
import numpy as np

from quantlo.transformation import QuantCelo2Transformation

STACK = "ff_mod_stack"  # the name celo2_optax gives the network's weights
SCOPE = "~"  # Haiku's name for parameters created outside any module


class ThetaFileError(Exception):
    """A weight file (or tree) that is not a usable set of weights of the quantum network."""


def init_theta(seed: int = 0) -> dict:
    """Untrained weights: the network's own initialisation, from ``seed``."""
    theta: dict = QuantCelo2Transformation().init_meta_params(jax.random.PRNGKey(seed))
    return theta


@functools.cache
def expected_shapes() -> dict[str, tuple[int, ...]]:
    """The name and shape of every tensor of the quantum network (19 tensors, 347 values)."""
    return {name: tuple(value.shape) for name, value in init_theta()[STACK][SCOPE].items()}


def _checked_leaves(theta: Any, where: str) -> dict[str, np.ndarray]:
    """The tensors of ``theta`` as float32 NumPy arrays, or :class:`ThetaFileError` saying what is wrong."""
    if not isinstance(theta, dict) or not isinstance(theta.get(STACK), dict) or SCOPE not in theta[STACK]:
        raise ThetaFileError(f"{where}: no {STACK!r}/{SCOPE!r} tree; this is not a learned-optimizer weight file")
    leaves, expected = theta[STACK][SCOPE], expected_shapes()
    missing, extra = sorted(set(expected) - set(leaves)), sorted(set(leaves) - set(expected))
    if missing or extra:
        raise ThetaFileError(
            f"{where}: not the quantum network: missing tensors {missing}, extra tensors {extra} "
            "(w1 and b1 belong to the classical Celo2 network)"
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


def _tree(leaves: dict[str, np.ndarray]) -> dict:
    return {STACK: {SCOPE: {name: jnp.asarray(value, jnp.float32) for name, value in leaves.items()}}}


def save_theta(path: Path, theta: dict) -> str:
    """Write ``theta`` to ``path`` and return the file's SHA-256. Nothing is written if the tree is not valid."""
    leaves = _checked_leaves(theta, "theta to save")
    data = flax.serialization.to_bytes({STACK: {SCOPE: leaves}})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def load_theta(path: Path, sha256: str | None = None) -> dict:
    """The weights in ``path``. With ``sha256``, the file must have that hash; the tree is always checked."""
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise ThetaFileError(f"{path}: cannot be read ({error})") from error
    actual = hashlib.sha256(data).hexdigest()
    if sha256 is not None and actual != sha256:
        raise ThetaFileError(f"{path}: sha256 {actual} != pinned {sha256}")
    try:
        tree = flax.serialization.msgpack_restore(data)
    except Exception as error:  # msgpack raises several unrelated types for bytes that are not msgpack
        raise ThetaFileError(f"{path}: not a Flax msgpack file ({error})") from error
    return _tree(_checked_leaves(tree, str(path)))


def average_thetas(thetas: Sequence[dict]) -> dict:
    """The mean of each tensor over ``thetas`` (computed in float64, returned as float32)."""
    if not thetas:
        raise ThetaFileError("no checkpoints to average")
    checked = [_checked_leaves(theta, f"checkpoint {i}") for i, theta in enumerate(thetas)]
    return _tree(
        {name: np.mean([leaves[name].astype(np.float64) for leaves in checked], axis=0) for name in expected_shapes()}
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m quantlo.checkpoint", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="write untrained weights")
    init.add_argument("out", type=Path)
    init.add_argument("--seed", type=int, default=0)
    average = commands.add_parser("average", help="write the mean of several checkpoints")
    average.add_argument("out", type=Path)
    average.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args(argv)

    if args.command == "init":
        theta = init_theta(args.seed)
    else:
        theta = average_thetas([load_theta(path) for path in args.inputs])
    print(f"{args.out}  sha256 {save_theta(args.out, theta)}")


if __name__ == "__main__":
    main()

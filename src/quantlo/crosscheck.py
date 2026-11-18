"""Do two environments compute the same update from the same weights?

The quantum network is meta-trained in one Python environment (the ELO authors' package, with its own JAX
version) and then used in another (this study's). If the two computed different updates from the same weights,
the study would be evaluating an optimizer that was never trained. This module makes the comparison explicit:

1. in each environment, ``write`` computes three consecutive updates of four fixed tensors from a weight file,
   with fixed inputs, in float64, and stores them in an ``.npz`` file;
2. ``compare`` loads the two files and fails unless every number agrees to within ``tol`` (default 1e-9).

float64 is used so that a real difference (another formula, another gate order, another qubit order) is not
hidden behind float32 rounding, which differs between JAX versions and devices. The inputs come from NumPy's
generator with a fixed seed, which is stable across NumPy versions and platforms.

Command line::

    python -m quantlo.crosscheck write THETA.msgpack OUT.npz
    python -m quantlo.crosscheck compare A.npz B.npz [--tol 1e-9]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from quantlo.checkpoint import load_theta
from quantlo.transformation import QuantCelo2Transformation

# One kernel of every kind the study's U-Net has: 3×3 convolution, 1×1 shortcut, one-channel head, 7×7 stem.
TREE = {"conv": (3, 3, 4, 8), "shortcut": (1, 1, 8, 8), "head": (3, 3, 8, 1), "stem": (7, 7, 3, 8)}
SEED = 20261116
N_STEPS = 3
CONFIG: dict[str, Any] = {
    "orthogonalize": True,
    "bias_correction": True,
}  # how ELO-Celo2 runs the network (decision D40)


def reference_update(theta: dict) -> dict[str, np.ndarray]:
    """Three consecutive updates of :data:`TREE` from ``theta``, as ``{"step{k}/{tensor}": float64 array}``.

    JAX must be in 64-bit mode (``jax.config.update("jax_enable_x64", True)``); otherwise ``RuntimeError``.
    """
    if jnp.result_type(float) != jnp.float64:
        raise RuntimeError("reference_update needs JAX in 64-bit mode: enable jax_enable_x64 first (x64)")
    rng = np.random.default_rng(SEED)
    params = {name: jnp.asarray(rng.normal(size=shape)) for name, shape in TREE.items()}
    grads = [{name: jnp.asarray(rng.normal(size=shape)) for name, shape in TREE.items()} for _ in range(N_STEPS)]

    theta64 = jax.tree.map(lambda value: jnp.asarray(value, jnp.float64), theta)
    transformation = QuantCelo2Transformation(theta=theta64, **CONFIG)
    state = transformation.init(params)
    out: dict[str, np.ndarray] = {}
    for k, g in enumerate(grads):
        step, state = transformation.update(g, state, params)
        out |= {f"step{k}/{name}": np.asarray(update, np.float64) for name, update in step.items()}
    return out


def compare(a: Path, b: Path, tol: float = 1e-9) -> float:
    """The largest absolute difference between two files written by ``write``.

    Exits (``SystemExit``) naming the tensors if the files do not hold the same ones; a tensor whose shape
    differs or that holds a value that is not finite (a NaN would otherwise pass, because no comparison with
    NaN is true); or the tensor that differs most if the difference is above ``tol``.
    """
    with np.load(a) as file_a, np.load(b) as file_b:
        first, second = dict(file_a), dict(file_b)
    if set(first) != set(second):
        raise SystemExit(f"{a} and {b} hold different tensors: {sorted(set(first) ^ set(second))}")
    for key in sorted(first):
        if first[key].shape != second[key].shape:
            raise SystemExit(f"{key} has shape {first[key].shape} in {a} and {second[key].shape} in {b}")
        for path, values in ((a, first[key]), (b, second[key])):
            if not np.all(np.isfinite(values)):
                raise SystemExit(f"{key} holds a value that is not finite in {path}")
    differences = {key: float(np.abs(first[key] - second[key]).max()) for key in first}
    worst = max(differences, key=lambda key: differences[key])
    if differences[worst] > tol:
        raise SystemExit(f"{worst} differs by {differences[worst]:.3e}, above the tolerance {tol:.1e} ({a} vs {b})")
    return differences[worst]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m quantlo.crosscheck", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write", help="compute the reference updates of a weight file")
    write.add_argument("theta", type=Path)
    write.add_argument("out", type=Path)
    check = commands.add_parser("compare", help="compare two files written by `write`")
    check.add_argument("a", type=Path)
    check.add_argument("b", type=Path)
    check.add_argument("--tol", type=float, default=1e-9)
    args = parser.parse_args(argv)

    if args.command == "write":
        jax.config.update("jax_enable_x64", True)
        np.savez(args.out, **reference_update(load_theta(args.theta)))  # type: ignore[arg-type]
        print(f"{args.out}: {N_STEPS} updates of {len(TREE)} tensors, JAX {jax.__version__}")
    else:
        print(f"largest absolute difference: {compare(args.a, args.b, args.tol)}")


if __name__ == "__main__":
    main()

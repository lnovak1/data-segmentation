"""Do two environments compute the same update from the same weights?

The amplitude network is meta-trained in one Python environment (the ELO authors' package with JAX 0.9, where
PennyLane executes the circuit) and then used in another (the study's, JAX 0.12, the same PennyLane version
behind :mod:`quantamp._jax_compat`). If the two computed different updates from the same weights, the study
would be evaluating an optimizer that was never trained. This module makes the comparison explicit, in the
way :mod:`quantlo.crosscheck` does for Quant-ELO-Celo2, with the same tensors, the same seed and the same
settings:

1. in each environment, ``write`` computes three consecutive updates of four fixed tensors from a weight file,
   with fixed inputs, in float64, and stores them in an ``.npz`` file;
2. ``compare`` (the function of :mod:`quantlo.crosscheck`, used as it is) loads the two files and fails unless
   every number agrees to within ``tol`` (default 1e-9). A tensor that is missing, has another shape or holds
   a value that is not finite also fails.

float64 is used so that a real difference (another gate order, another qubit order, another normalisation of
the amplitudes) is not hidden behind float32 rounding, which differs between JAX versions and devices.

Command line::

    python -m quantamp.crosscheck write THETA.msgpack|THETA.pickle OUT.npz
    python -m quantamp.crosscheck compare A.npz B.npz [--tol 1e-9]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from quantamp.checkpoint import load_theta
from quantamp.transformation import AmpCelo2Transformation
from quantlo.crosscheck import CONFIG, N_STEPS, SEED, TREE, compare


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
    transformation = AmpCelo2Transformation(theta=theta64, **CONFIG)
    state = transformation.init(params)
    out: dict[str, np.ndarray] = {}
    for k, g in enumerate(grads):
        step, state = transformation.update(g, state, params)
        out |= {f"step{k}/{name}": np.asarray(update, np.float64) for name, update in step.items()}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m quantamp.crosscheck", description=(__doc__ or "").split("\n\n")[0])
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


__all__ = ["CONFIG", "N_STEPS", "SEED", "TREE", "compare", "reference_update"]


if __name__ == "__main__":
    main()

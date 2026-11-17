"""Turn ELO's ``.pickle`` checkpoints of ``Quant_ELO_Celo2LOpt`` into one weight file of the study.

    python export_theta.py OUT.msgpack IN.pickle [IN.pickle ...]

One input is converted as it is; several are averaged (``quantlo.checkpoint.average_thetas``). The output is
checked to be the quantum network with finite values, and its SHA-256 is printed. Runs in the meta-training
environment, where the checkpoints were written (they are pickled JAX arrays).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

from quantlo.checkpoint import average_thetas, save_theta


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    out, inputs = Path(argv[0]), [Path(a) for a in argv[1:]]
    thetas = []
    for path in inputs:
        with open(path, "rb") as f:
            thetas.append(pickle.load(f))
    print(f"{out}  sha256 {save_theta(out, average_thetas(thetas))}  (mean of {len(thetas)} checkpoint(s))")


if __name__ == "__main__":
    main(sys.argv[1:])

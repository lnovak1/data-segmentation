"""Turn ELO's ``.pickle`` checkpoints of ``Quant_Amp_ELO_Celo2LOpt`` into one weight file.

    python export_theta.py OUT.pickle IN.pickle [IN.pickle ...]

One input is converted as it is; several are averaged (``quantamp.checkpoint.average_thetas``, the authors'
"checkpoint soup"). Every input must be this network's weights with finite values. The output is a pickle of
NumPy arrays, which ``Quant_Amp_ELO_Celo2LOpt.load_meta_params`` reads; its SHA-256 is printed.
"""

from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np

from quantamp.checkpoint import SCOPE, STACK, average_thetas


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    out, inputs = Path(argv[0]), [Path(a) for a in argv[1:]]
    thetas = []
    for path in inputs:
        with open(path, "rb") as f:
            thetas.append(pickle.load(f))
    mean = average_thetas(thetas)
    tree = {STACK: {SCOPE: {name: np.asarray(value) for name, value in mean[STACK][SCOPE].items()}}}
    data = pickle.dumps(tree)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(f"{out}  sha256 {hashlib.sha256(data).hexdigest()}  (mean of {len(thetas)} checkpoint(s))")


if __name__ == "__main__":
    main(sys.argv[1:])

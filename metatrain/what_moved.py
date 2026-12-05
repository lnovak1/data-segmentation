"""What the meta-training of Quant-ELO-Celo2 changed in its quantum layer, and which change matters.

    uv run python metatrain/what_moved.py            # print the result
    uv run python metatrain/what_moved.py --record   # also write it into runs/quant_elo_celo2/record.json

The layer is built from rotations only (``src/quantlo/layer.py``). Each input h_j enters as the angle of a
rotation, a_j = pi * tanh(s_j * h_j + c_j), with a trainable scale s_j and offset c_j (angle encoding), and the
next gate on the same qubit is a rotation by a trainable angle theta_j. Two rotations about the same axis add
up, R_Y(a) R_Y(theta) = R_Y(a + theta), so the offset (inside the tanh) and the angle (outside it) both move the
same rotation. This script measures which of the two the meta-training actually moved.

It compares the checkpoint of outer step 2 (the random initialization) with that of step 100,000 and reports:

* the largest change of each group of trainable values (angles, offsets, scales, the classical layers);
* the largest change of the effective rotation a_j + theta_j at h = 0;
* how much the output of the layer changes when one group is put back to its initial value while the others
  keep their final value. The inputs are drawn at random (|N(0, 1)|, fixed seed): the first layer of the
  network ends in a ReLU, so the inputs of the circuit are never negative.

It reads the archived meta-training checkpoints (``runs/quant_elo_celo2/archive/``, not in git: see
``record.json``, field ``archive``). It runs on the CPU in a few seconds.
"""

from __future__ import annotations

import io
import json
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np

from quantlo.layer import quantum_layer

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs" / "quant_elo_celo2"
ARCHIVE = RUN / "archive" / "quant_elo_celo2_metatraining_2026-11-17.tar.gz"
KEPT = "scratch/checkpoints/ean44ay1_Quant_ELO_Celo2LOpt_quant_elo_celo2/kept/"
QUANTUM = ("q_theta", "q_offset", "q_scale")
SEED, SAMPLES = 0, 20_000


class _Arrays(pickle.Unpickler):
    """Unpickles the checkpoint's arrays and nothing else: a checkpoint is data, not code."""

    ALLOWED = frozenset(
        {
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("jax._src.array", "_reconstruct_array"),
        }
    )

    def find_class(self, module: str, name: str):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)


def load_checkpoint(archive: tarfile.TarFile, step: int) -> dict[str, np.ndarray]:
    """The 20 tensors of the network at an outer step, as float64 arrays keyed by name."""
    data = archive.extractfile(f"{KEPT}global_step{step}.pickle").read()
    theta = _Arrays(io.BytesIO(data)).load()["ff_mod_stack"]["~"]
    return {name: np.asarray(value, np.float64) for name, value in theta.items()}


def measure() -> dict:
    with tarfile.open(ARCHIVE) as archive:
        first, last = load_checkpoint(archive, 2), load_checkpoint(archive, 100_000)

    def largest_change(names: list[str]) -> float:
        return float(max(np.abs(last[n] - first[n]).max() for n in names))

    classical = [name for name in first if name not in QUANTUM]
    rotation = {
        checkpoint: np.pi * np.tanh(theta["q_offset"]) + theta["q_theta"]  # a_j + theta_j at h = 0
        for checkpoint, theta in (("first", first), ("last", last))
    }

    h = np.abs(np.random.default_rng(SEED).normal(size=(SAMPLES, 8)))

    def layer(scale: np.ndarray, offset: np.ndarray, angle: np.ndarray) -> np.ndarray:
        return np.asarray(quantum_layer(h, scale, offset, angle))

    final = layer(last["q_scale"], last["q_offset"], last["q_theta"])
    resets = {
        "everything": layer(first["q_scale"], first["q_offset"], first["q_theta"]),
        "angles only": layer(last["q_scale"], last["q_offset"], first["q_theta"]),
        "scales and offsets": layer(first["q_scale"], first["q_offset"], last["q_theta"]),
    }
    return {
        "what": (
            "metatrain/what_moved.py: checkpoints of outer steps 2 and 100000 from the archive; the output change "
            f"is the mean absolute change of the 8 outputs of the layer over {SAMPLES} inputs |N(0,1)|, seed {SEED}"
        ),
        "largest_change": {
            "angles": largest_change(["q_theta"]),
            "offsets": largest_change(["q_offset"]),
            "scales": largest_change(["q_scale"]),
            "classical_layers": largest_change(classical),
            "rotation_at_h0": float(np.abs(rotation["last"] - rotation["first"]).max()),
        },
        "output_change_when_reset_to_initial": {
            name: float(np.abs(final - value).mean()) for name, value in resets.items()
        },
    }


def main(argv: list[str]) -> None:
    result = measure()
    print(json.dumps(result, indent=2))
    if "--record" in argv:
        path = RUN / "record.json"
        record = json.loads(path.read_text())
        record["what_the_meta_training_changed"] = result
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        print(f"written into {path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main(sys.argv[1:])

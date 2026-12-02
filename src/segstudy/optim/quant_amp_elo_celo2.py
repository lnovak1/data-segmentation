"""The Quant-Amp-ELO-Celo2 optimizer: ELO-Celo2 with the second hidden layer of its network replaced by an
amplitude-loading 4-qubit circuit that PennyLane executes.

**What differs from ELO-Celo2 in the code: the network and its weights, nothing else.** ELO-Celo2 computes the
update of every entry of a kernel with a small network, 30 features → 8 → 8 → 3 (347 trainable values). Here
the middle layer, 8 → 8 with 72 values, is the circuit of :mod:`quantamp.layer`: the eight inputs and a
constant are loaded at once as the amplitudes of four qubits, then a Hadamard on each qubit, one layer of four
trainable R_Y rotations and a ring of CNOTs; eight expectation values are read out. That layer has **4**
trainable values, so the network has **279** instead of 347.

**What differs from Quant-ELO-Celo2 (the fourth arm, :mod:`.quant_elo_celo2`).** There the inputs enter one
after the other as rotation angles, in three rounds, with 72 trainable values, and the circuit is simulated
by code written for the study (:mod:`quantlo`). Here they enter together as amplitudes, the layer has 4
trainable values, and the circuit is **executed by PennyLane** (``default.qubit``, exact expectation values)
at every training step, as it was during the meta-training (D54).

**What the comparison cannot say (D55).** The planned comparison is with ELO-Celo2. The two arms differ in the
layer, in its number of trainable values, and in where their weights come from: ELO-Celo2 uses the file its
authors published, and this network was meta-trained here, once. A difference between the arms mixes all of
these, so it cannot be put down to the layer alone.

The recipe is ELO-Celo2's, setting by setting (:mod:`segstudy.optim.elo_celo2`, D40). With g̃_t the gradient
clipped element-wise to ±1000 and then to a global L2 norm of at most ``clip_norm``:

    θ_t = θ_{t−1} − η_t · ( u_t + λ · θ_{t−1} )                              parameters with ≥ 2 dimensions
    θ_t = θ_{t−1} − mult_1d · η_t · ( m̂_t / (√v̂_t + ε) + λ · θ_{t−1} )      1-D parameters

u_t is the orthogonalised, unit-RMS direction the network computes from g̃_t and its bias-corrected
accumulators; only the network inside u_t is new. 1-D parameters (biases, BatchNorm scales and shifts) never
reach the network: they are updated by AdamW with β = (0.9, 0.95), exactly as in ELO-Celo2.

**Weights.** The network was meta-trained with the ELO authors' own code and settings (the test of D51), and
the mean of its last checkpoints is a file of the repository
(:data:`segstudy.weights.QUANT_AMP_THETA_FILE`, Flax msgpack), pinned by SHA-256 like every weight file of the
study (D56). :func:`load_quant_amp_theta` refuses a file with another hash and a file that is not this network
(ELO-Celo2's weights, or Quant-ELO-Celo2's).

**Cost.** PennyLane simulates the circuit exactly on the same device as the rest of the training: 16 complex
amplitudes per kernel entry. No quantum hardware is involved and the result has no sampling noise.

The code of the network lives in the package :mod:`quantamp`, which does not depend on this study, because the
meta-training runs in the authors' environment. This module is the study's side: the recipe and the pinned
weights.
"""

from __future__ import annotations

from pathlib import Path

import optax

from quantamp.checkpoint import ThetaFileError, load_theta
from quantamp.transformation import scale_by_amp_celo2
from segstudy.optim.celo2 import BETAS_1D, ThetaError, param_labels
from segstudy.optim.elo_celo2 import ELEMENT_CLIP, EPS_1D

HIDDEN_LAYER = "quantum, 4 qubits, amplitude loading, 1 layer, PennyLane"  # recorded in every run's provenance


def load_quant_amp_theta(path: Path, sha256: str) -> dict:
    """The meta-trained weights of the amplitude network, refused unless the file's SHA-256 equals the pinned
    one and the file holds exactly that network."""
    try:
        return load_theta(Path(path), sha256)
    except ThetaFileError as error:
        raise ThetaError(str(error)) from error


def build_quant_amp_elo_celo2(
    theta: dict,
    schedule: optax.Schedule,
    weight_decay: float,
    mult_1d: float,
    clip_norm: float,
    bias_correction: bool,
) -> optax.GradientTransformation:
    """ELO-Celo2's chain with the amplitude network: clip the gradient, then the network's direction on ≥ 2-D
    parameters and AdamW (0.9, 0.95) at ``mult_1d`` × the schedule on 1-D parameters."""
    return optax.chain(
        optax.clip(ELEMENT_CLIP),
        optax.clip_by_global_norm(clip_norm),
        optax.multi_transform(
            {
                "celo2": optax.chain(
                    scale_by_amp_celo2(theta, orthogonalize=True, bias_correction=bias_correction),
                    optax.add_decayed_weights(weight_decay),
                    optax.scale_by_learning_rate(schedule),
                ),
                "adam": optax.adamw(
                    lambda step: mult_1d * schedule(step),
                    BETAS_1D[0],
                    BETAS_1D[1],
                    eps=EPS_1D,
                    weight_decay=weight_decay,
                ),
            },
            param_labels,
        ),
    )

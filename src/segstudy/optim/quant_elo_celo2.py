"""The Quant-ELO-Celo2 optimizer: ELO-Celo2 with the second hidden layer of its network replaced by a
simulated 4-qubit circuit.

**What differs from ELO-Celo2 in the code: the network and its weights, nothing else.** ELO-Celo2 computes the update of
every entry of a kernel with a small network, 30 features → 8 → 8 → 3 (347 trainable values). Here the middle
layer, 8 → 8 with 72 values, is the circuit of :mod:`quantlo.layer`: four qubits, RY rotations and a ring of
CNOTs, the eight inputs loaded three times, eight expectation values read out, also with 72 values. The
network therefore keeps its 347 values, and the question the arm answers is narrow: with the same size, the
same inputs and the same recipe, does this update rule do better or worse than ELO-Celo2?

**What the comparison cannot say (D44).** The two arms also differ in where their weights come from:
ELO-Celo2 uses the file its authors published, and this network was meta-trained here, once, on another
machine and with other software versions. A difference between the arms mixes the layer with those, so it
cannot be put down to the layer alone.

The recipe is ELO-Celo2's, setting by setting (:mod:`segstudy.optim.elo_celo2`, D40). With g̃_t the gradient
clipped element-wise to ±1000 and then to a global L2 norm of at most ``clip_norm``:

    θ_t = θ_{t−1} − η_t · ( u_t + λ · θ_{t−1} )                              parameters with ≥ 2 dimensions
    θ_t = θ_{t−1} − mult_1d · η_t · ( m̂_t / (√v̂_t + ε) + λ · θ_{t−1} )      1-D parameters

u_t is the orthogonalised, unit-RMS direction the network computes from g̃_t and its bias-corrected
accumulators; only the network inside u_t is new. 1-D parameters (biases, BatchNorm scales and shifts) never
reach the network: they are updated by AdamW with β = (0.9, 0.95), exactly as in ELO-Celo2.

**Weights.** A circuit cannot reuse the classical layer's weights, so the network is meta-trained again, with
the ELO authors' own code and settings, and the result is stored in the repository
(:data:`segstudy.weights.QUANT_THETA_FILE`, Flax msgpack) and pinned by SHA-256 like every weight file of the study.
:func:`load_quant_theta` refuses a file with another hash and a file that is not the quantum network (for
example ELO-Celo2's own weights).

**Cost.** The circuit is simulated exactly, on the same device as the rest of the training: 16 real
amplitudes per kernel entry and 72 small gates. No quantum hardware is involved and the result has no
sampling noise.

The code of the network lives in the package :mod:`quantlo`, which does not depend on this study, because the
meta-training runs in the authors' environment. This module is the study's side: the recipe and the pinned
weights.
"""

from __future__ import annotations

from pathlib import Path

import optax

from quantlo.checkpoint import ThetaFileError, load_theta
from quantlo.transformation import scale_by_quant_celo2
from segstudy.optim.celo2 import BETAS_1D, ThetaError, param_labels
from segstudy.optim.elo_celo2 import ELEMENT_CLIP, EPS_1D

HIDDEN_LAYER = "quantum, 4 qubits, 3 rounds"  # recorded in every run's provenance


def load_quant_theta(path: Path, sha256: str) -> dict:
    """The meta-trained weights of the quantum network, refused unless the file's SHA-256 equals the pinned one
    and the file holds exactly that network."""
    try:
        return load_theta(Path(path), sha256)
    except ThetaFileError as error:
        raise ThetaError(str(error)) from error


def build_quant_elo_celo2(
    theta: dict,
    schedule: optax.Schedule,
    weight_decay: float,
    mult_1d: float,
    clip_norm: float,
    bias_correction: bool,
) -> optax.GradientTransformation:
    """ELO-Celo2's chain with the quantum network: clip the gradient, then the network's direction on ≥ 2-D
    parameters and AdamW (0.9, 0.95) at ``mult_1d`` × the schedule on 1-D parameters."""
    return optax.chain(
        optax.clip(ELEMENT_CLIP),
        optax.clip_by_global_norm(clip_norm),
        optax.multi_transform(
            {
                "celo2": optax.chain(
                    scale_by_quant_celo2(theta, orthogonalize=True, bias_correction=bias_correction),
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

"""The ELO-Celo2 arm: Celo2's update rule with weights meta-trained by ELO (Huang, Thérien, Harrison &
Belilovsky, 2026; arXiv 2607.06772).

ELO ("Efficient Long-hOrizon learning") is a *meta-training* method. It keeps Celo2's architecture — the same
347-weight MLP, the same input features, the same Newton–Schulz orthogonalisation — and changes how the MLP's
weights are learned: a resume buffer spends the meta-training compute on long unrolls, and an expert optimizer
(Muon, for Celo2) supervises the early updates. At training time nothing of that remains, so this arm is the
forward pass of :mod:`segstudy.optim.celo2` with a different weight file and the recipe its authors evaluate it
with (the ``ELO_Celo2LOpt`` commands of github.com/xiaol827/ELO at commit ``f6744c9``; D40). That recipe
differs from the Celo2 arm in three places, each a setting of ``[optim.elo_celo2]``:

1. **Gradient clipping** (``clip_norm`` = 1.0). The whole gradient is clipped element-wise to ±1000 and then
   rescaled so that its global L2 norm is at most ``clip_norm``. The Celo2 arm has no global clip.
2. **Bias-corrected features** (``bias_correction`` = true). The momenta, the second moment and the factored
   row and column statistics are divided by 1 − βᵗ before they become MLP inputs. The MLP normalises each
   input by its RMS, so the correction acts through the ε terms inside the features: it matters while the
   accumulators are still smaller than those ε, that is in the first steps and for small gradients.
3. **A faster rate for 1-D parameters** (``mult_1d`` = 20). Biases and BatchNorm scales and shifts are updated
   by AdamW with β = (0.9, 0.95), as in Celo2, but at 20 × η_t.

With g̃_t the clipped gradient, the update is

    θ_t = θ_{t−1} − η_t · ( u_t + λ · θ_{t−1} )                   parameters with ≥ 2 dimensions
    θ_t = θ_{t−1} − 20 · η_t · ( m̂_t / (√v̂_t + ε) + λ · θ_{t−1} )   1-D parameters

where u_t is Celo2's orthogonalised, unit-RMS direction computed from g̃_t by the ELO-trained MLP.

**Weights.** The authors publish them for PyTorch (``model.safetensors`` of ``DiamondXL/elo-celo2``, pinned by
revision and SHA-256). :func:`theta_from_safetensors` renames the 19 tensors to the names ``celo2_optax`` uses.
It is the inverse of the authors' own converter (``scripts/convert_celo2_checkpoint.py`` of
github.com/Belilovsky-Lab/pylo at commit ``d05c6c1``), which copies every tensor without transposing it.

Hyperparameters shared with the other arms: λ = ``weight_decay`` = 0.1 and the schedule η_t of
:mod:`segstudy.optim.schedule` (D13); the peak η is chosen by the LR screen (D10).
"""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import optax
import safetensors.numpy
from celo2_optax import Celo2Transformation, scale_by_celo2

from segstudy.hashing import sha256_file
from segstudy.optim.celo2 import BETAS_1D, ThetaError, param_labels

ELEMENT_CLIP = 1000.0  # the element-wise clip the authors apply before the global-norm clip
EPS_1D = 1e-8


def _pylo_name(name: str) -> str:
    """The name PyLO's ``CELO2MLP`` gives the ``celo2_optax`` tensor ``name``: ``w0__i`` → ``w0.i`` (the split
    first layer), ``b0`` → ``b0``, ``w(j+1)`` → ``dense_w.j`` and ``b(j+1)`` → ``dense_b.j``."""
    if name.startswith("w0__"):
        return f"w0.{name.removeprefix('w0__')}"
    if name == "b0":
        return name
    return f"dense_{name[0]}.{int(name[1:]) - 1}"


def theta_from_safetensors(path: Path) -> dict:
    """The theta tree ``scale_by_celo2`` expects, read from a ``CELO2MLP`` state dict (PyTorch names).

    Every tensor keeps its (in, out) layout. A file with a missing, extra or wrongly shaped tensor is refused.
    """
    state = safetensors.numpy.load_file(str(path))
    reference = Celo2Transformation().init_meta_params(jax.random.key(0))
    (module, leaves), *_ = reference["ff_mod_stack"].items()
    theta = {}
    for name, ref in leaves.items():
        source = _pylo_name(name)
        if source not in state:
            raise ThetaError(f"{path}: tensor {source} is missing")
        if state[source].shape != ref.shape:
            raise ThetaError(f"{path}: tensor {source} has shape {state[source].shape}, expected {ref.shape}")
        theta[name] = np.asarray(state[source], dtype=np.float32)
    extra = sorted(set(state) - {_pylo_name(name) for name in leaves})
    if extra:
        raise ThetaError(f"{path}: unexpected tensor(s) {', '.join(extra)}")
    return {"ff_mod_stack": {module: theta}}


def load_elo_theta(path: Path, sha256: str) -> dict:
    """The ELO-Celo2 MLP weights, refused unless the file's SHA-256 equals the pinned one."""
    actual = sha256_file(path)
    if actual != sha256:
        raise ThetaError(f"{path}: sha256 {actual} != pinned {sha256}")
    return theta_from_safetensors(path)


def build_elo_celo2(
    theta: dict,
    schedule: optax.Schedule,
    weight_decay: float,
    mult_1d: float,
    clip_norm: float,
    bias_correction: bool,
) -> optax.GradientTransformation:
    """Clip the gradient, then Celo2 with ELO's weights on ≥ 2-D parameters and AdamW (0.9, 0.95) at
    ``mult_1d`` × the schedule on 1-D parameters."""
    return optax.chain(
        optax.clip(ELEMENT_CLIP),
        optax.clip_by_global_norm(clip_norm),
        optax.multi_transform(
            {
                "celo2": optax.chain(
                    scale_by_celo2(theta, orthogonalize=True, bias_correction=bias_correction),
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

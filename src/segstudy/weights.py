"""The three pinned weight files the study downloads, each refused unless its SHA-256 matches (spec §6).

* The ImageNet ResNet18 encoder: ``model.safetensors`` of ``smp-hub/resnet18.imagenet`` at the revision in
  the config (the weights ``segmentation-models-pytorch`` 0.6.0 loads), converted by
  :func:`segstudy.model.convert_smp_state`.
* Celo2's meta-trained MLP: ``theta.state`` of ``amoudgl/celo2`` at :data:`CELO2_REVISION`.
* ELO-Celo2's meta-trained MLP: ``model.safetensors`` of ``DiamondXL/elo-celo2`` at :data:`ELO_CELO2_REVISION`
  (the same MLP under PyTorch names, converted by :func:`segstudy.optim.elo_celo2.theta_from_safetensors`; D40).

All go into ``$SEGSTUDY_HOME/weights/`` (``segstudy fetch-weights``), shared by every worktree on the
training PC.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

from segstudy.hashing import sha256_file

CELO2_REPO = "amoudgl/celo2"
CELO2_REVISION = "cc0e7927ebe54bdaa4c538c9e7b28873721ddb87"
CELO2_FILE = "theta.state"
ELO_CELO2_REPO = "DiamondXL/elo-celo2"
ELO_CELO2_REVISION = "3bb134297a0d48ef0c31546219cf1beff50b9866"
ELO_CELO2_FILE = "model.safetensors"
ENCODER_FILE = "model.safetensors"


class WeightsError(Exception):
    """A weight file is missing, has the wrong hash, or does not fit the model."""


def _fetch(repo: str, filename: str, revision: str, sha256: str, dest: Path) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(repo, filename, revision=revision, local_dir=dest))
    actual = sha256_file(path)
    if actual != sha256:
        raise WeightsError(f"{repo}@{revision}/{filename}: sha256 {actual} != pinned {sha256}")
    return path


def fetch_encoder(repo: str, revision: str, sha256: str, dest: Path) -> Path:
    """The encoder's ``model.safetensors`` in ``dest``, downloaded if absent, verified against ``sha256``."""
    return _fetch(repo, ENCODER_FILE, revision, sha256, dest)


def fetch_theta(sha256: str, dest: Path) -> Path:
    """Celo2's ``theta.state`` in ``dest``, downloaded if absent, verified against ``sha256``."""
    return _fetch(CELO2_REPO, CELO2_FILE, CELO2_REVISION, sha256, dest)


def fetch_elo_theta(sha256: str, dest: Path) -> Path:
    """ELO-Celo2's ``model.safetensors`` in ``dest``, downloaded if absent, verified against ``sha256``."""
    return _fetch(ELO_CELO2_REPO, ELO_CELO2_FILE, ELO_CELO2_REVISION, sha256, dest)


def fetch_arm_theta(arm: str, sha256: str | None, weights_dir: Path) -> Path | None:
    """The learned optimizer's weight file of ``arm``, in ``weights_dir/<arm>``; ``None`` for an arm without
    learned weights (AdamW)."""
    if arm == "celo2" and sha256:
        return fetch_theta(sha256, Path(weights_dir) / "celo2")
    if arm == "elo_celo2" and sha256:
        return fetch_elo_theta(sha256, Path(weights_dir) / "elo_celo2")
    return None

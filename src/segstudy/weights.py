"""The pinned weight files of the study, each refused unless its SHA-256 matches (spec §6). Three are
downloaded:

* The ImageNet ResNet18 encoder: ``model.safetensors`` of ``smp-hub/resnet18.imagenet`` at the revision in
  the config (the weights ``segmentation-models-pytorch`` 0.6.0 loads), converted by
  :func:`segstudy.model.convert_smp_state`.
* Celo2's meta-trained MLP: ``theta.state`` of ``amoudgl/celo2`` at :data:`CELO2_REVISION`.
* ELO-Celo2's meta-trained MLP: ``model.safetensors`` of ``DiamondXL/elo-celo2`` at :data:`ELO_CELO2_REVISION`
  (the same MLP under PyTorch names, converted by :func:`segstudy.optim.elo_celo2.theta_from_safetensors`; D40).

They go into ``$SEGSTUDY_HOME/weights/`` (``segstudy fetch-weights``), shared by every worktree on the
training PC.

Two more are not downloaded: the meta-trained networks of Quant-ELO-Celo2 (D43, D45) and of
Quant-Amp-ELO-Celo2 (D54, D56) were produced for this study and are files of the repository,
:data:`QUANT_THETA_FILE` and :data:`QUANT_AMP_THETA_FILE`. They are checked against their pinned hashes like
the others.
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
# Quant-ELO-Celo2's weights were meta-trained for this study (D43, D45), so they are a file of the repository.
QUANT_THETA_FILE = Path(__file__).parent / "optim" / "data" / "quant_elo_celo2_theta.msgpack"
# So were Quant-Amp-ELO-Celo2's (D54, D56): the file is beside the other.
QUANT_AMP_THETA_FILE = Path(__file__).parent / "optim" / "data" / "quant_amp_elo_celo2_theta.msgpack"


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


def _packaged(file: Path, sha256: str) -> Path:
    """A weight file of the repository, verified against ``sha256``. Nothing is downloaded."""
    if not file.is_file():
        raise WeightsError(f"{file}: the packaged weight file is missing")
    actual = sha256_file(file)
    if actual != sha256:
        raise WeightsError(f"{file}: sha256 {actual} != pinned {sha256}")
    return file


def packaged_quant_theta(sha256: str) -> Path:
    """Quant-ELO-Celo2's weight file in the repository, verified against ``sha256``. Nothing is downloaded."""
    return _packaged(QUANT_THETA_FILE, sha256)


def packaged_quant_amp_theta(sha256: str) -> Path:
    """Quant-Amp-ELO-Celo2's weight file in the repository, verified against ``sha256``. Nothing is downloaded."""
    return _packaged(QUANT_AMP_THETA_FILE, sha256)


def fetch_arm_theta(arm: str, sha256: str | None, weights_dir: Path) -> Path | None:
    """The learned optimizer's weight file of ``arm``: downloaded into ``weights_dir/<arm>`` (Celo2, ELO-Celo2)
    or the repository's own file (Quant-ELO-Celo2, Quant-Amp-ELO-Celo2); ``None`` for an arm without learned
    weights (AdamW)."""
    if arm == "celo2" and sha256:
        return fetch_theta(sha256, Path(weights_dir) / "celo2")
    if arm == "elo_celo2" and sha256:
        return fetch_elo_theta(sha256, Path(weights_dir) / "elo_celo2")
    if arm == "quant_elo_celo2" and sha256:
        return packaged_quant_theta(sha256)
    if arm == "quant_amp_elo_celo2" and sha256:
        return packaged_quant_amp_theta(sha256)
    return None

"""Pinned weight files: download, hash check, and the ``segstudy fetch-weights`` command."""

import jax
import numpy as np
import pytest
from conftest import CFG, ELO_THETA_SHA256, THETA_SHA256

from segstudy import cli, weights
from segstudy.hashing import sha256_file
from segstudy.model import init_variables, pretrained_variables
from segstudy.weights import (
    QUANT_AMP_THETA_FILE,
    QUANT_THETA_FILE,
    WeightsError,
    fetch_arm_theta,
    fetch_elo_theta,
    fetch_theta,
)


@pytest.mark.network
def test_fetch_theta_verifies_hash(tmp_path):
    path = fetch_theta(THETA_SHA256, tmp_path)
    assert path.parent == tmp_path and sha256_file(path) == THETA_SHA256
    with pytest.raises(WeightsError, match=r"theta\.state"):
        fetch_theta("0" * 64, tmp_path)


@pytest.mark.network
def test_fetch_elo_theta_verifies_hash(tmp_path):
    path = fetch_elo_theta(ELO_THETA_SHA256, tmp_path)
    assert path.parent == tmp_path and sha256_file(path) == ELO_THETA_SHA256
    with pytest.raises(WeightsError, match=r"DiamondXL/elo-celo2.*model\.safetensors"):
        fetch_elo_theta("0" * 64, tmp_path)


def test_fetch_arm_theta_picks_the_arms_file_and_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(weights, "fetch_theta", lambda sha256, dest: dest / "theta.state")
    monkeypatch.setattr(weights, "fetch_elo_theta", lambda sha256, dest: dest / "model.safetensors")
    assert fetch_arm_theta("celo2", "a" * 64, tmp_path) == tmp_path / "celo2" / "theta.state"
    assert fetch_arm_theta("elo_celo2", "b" * 64, tmp_path) == tmp_path / "elo_celo2" / "model.safetensors"
    assert fetch_arm_theta("adamw", None, tmp_path) is None


def test_fetch_arm_theta_returns_the_packaged_file_for_the_quant_arm(cfg, tmp_path, monkeypatch):
    """Quant-ELO-Celo2's weights are in the repository, not on a hub: nothing is downloaded, and the file is
    still refused unless its hash is the pinned one."""
    monkeypatch.setattr(weights, "hf_hub_download", lambda *a, **k: pytest.fail("the quant arm must not download"))
    pinned = cfg["optim.quant_elo_celo2"]["theta_sha256"]
    assert fetch_arm_theta("quant_elo_celo2", pinned, tmp_path) == QUANT_THETA_FILE
    assert sha256_file(QUANT_THETA_FILE) == pinned
    assert not list(tmp_path.iterdir())  # nothing is written to the weights folder
    with pytest.raises(WeightsError, match=r"quant_elo_celo2_theta\.msgpack.*pinned"):
        fetch_arm_theta("quant_elo_celo2", "0" * 64, tmp_path)


def test_fetch_arm_theta_returns_the_packaged_file_for_the_quant_amp_arm(cfg, tmp_path, monkeypatch):
    """Quant-Amp-ELO-Celo2's weights are a file of the repository too (D56): checked, never downloaded."""
    monkeypatch.setattr(weights, "hf_hub_download", lambda *a, **k: pytest.fail("this arm must not download"))
    pinned = cfg["optim.quant_amp_elo_celo2"]["theta_sha256"]
    assert fetch_arm_theta("quant_amp_elo_celo2", pinned, tmp_path) == QUANT_AMP_THETA_FILE
    assert sha256_file(QUANT_AMP_THETA_FILE) == pinned
    assert not list(tmp_path.iterdir())
    with pytest.raises(WeightsError, match=r"quant_amp_elo_celo2_theta\.msgpack.*pinned"):
        fetch_arm_theta("quant_amp_elo_celo2", "0" * 64, tmp_path)
    with pytest.raises(WeightsError, match=r"quant_amp_elo_celo2_theta\.msgpack.*pinned"):
        fetch_arm_theta("quant_amp_elo_celo2", cfg["optim.quant_elo_celo2"]["theta_sha256"], tmp_path)


def test_random_init_without_an_encoder_file():
    rng = jax.random.key(3)
    got, want = pretrained_variables(rng, None, (64, 64)), init_variables(rng, (64, 64))
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(a, b)


def test_cli_fetch_weights_prints_every_verified_path(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_encoder(repo, revision, sha256, dest):
        calls.append(("encoder", repo, revision, sha256, dest))
        return dest / "model.safetensors"

    def fake_theta(sha256, dest):
        calls.append(("theta", sha256, dest))
        return dest / "theta.state"

    monkeypatch.setattr(weights, "fetch_encoder", fake_encoder)
    monkeypatch.setattr(weights, "fetch_theta", fake_theta)
    monkeypatch.setattr(
        weights, "fetch_elo_theta", lambda sha256, dest: calls.append(("elo", sha256, dest)) or dest / "e"
    )
    monkeypatch.setenv("SEGSTUDY_HOME", str(tmp_path))
    cli.main(["fetch-weights", "--config", str(CFG)])
    out = capsys.readouterr().out
    assert calls[0][:4] == (
        "encoder",
        "smp-hub/resnet18.imagenet",
        "3f2325ff978283d47aa6a1d6878ca20565622683",
        "b1d1d36f298c29c07afa9d5be76d888b01d174824177026613bbd64a26612d19",
    )
    assert calls[0][4] == tmp_path / "weights" / "encoder" and calls[1] == (
        "theta",
        THETA_SHA256,
        tmp_path / "weights" / "celo2",
    )
    assert calls[2] == ("elo", ELO_THETA_SHA256, tmp_path / "weights" / "elo_celo2")
    assert str(tmp_path / "weights" / "encoder" / "model.safetensors") in out and "theta.state" in out
    assert f"elo_celo2 theta: {tmp_path / 'weights' / 'elo_celo2' / 'e'}" in out
    assert f"quant_elo_celo2 theta: {QUANT_THETA_FILE}" in out  # the packaged file, checked, not downloaded
    assert f"quant_amp_elo_celo2 theta: {QUANT_AMP_THETA_FILE}" in out

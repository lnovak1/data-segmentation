"""Pinned weight files: download, hash check, and the ``segstudy fetch-weights`` command."""

import jax
import numpy as np
import pytest
from conftest import LEGACY_CFG, THETA_SHA256

from segstudy import cli, weights
from segstudy.hashing import sha256_file
from segstudy.model import init_variables, pretrained_variables
from segstudy.weights import WeightsError, fetch_theta


@pytest.mark.network
def test_fetch_theta_verifies_hash(tmp_path):
    path = fetch_theta(THETA_SHA256, tmp_path)
    assert path.parent == tmp_path and sha256_file(path) == THETA_SHA256
    with pytest.raises(WeightsError, match=r"theta\.state"):
        fetch_theta("0" * 64, tmp_path)


def test_random_init_without_an_encoder_file():
    rng = jax.random.key(3)
    got, want = pretrained_variables(rng, None, (64, 64)), init_variables(rng, (64, 64))
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_array_equal(a, b)


def test_cli_fetch_weights_prints_both_verified_paths(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_encoder(repo, revision, sha256, dest):
        calls.append(("encoder", repo, revision, sha256, dest))
        return dest / "model.safetensors"

    def fake_theta(sha256, dest):
        calls.append(("theta", sha256, dest))
        return dest / "theta.state"

    monkeypatch.setattr(weights, "fetch_encoder", fake_encoder)
    monkeypatch.setattr(weights, "fetch_theta", fake_theta)
    monkeypatch.setenv("SEGSTUDY_HOME", str(tmp_path))
    cli.main(["fetch-weights", "--config", str(LEGACY_CFG)])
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
    assert str(tmp_path / "weights" / "encoder" / "model.safetensors") in out and "theta.state" in out

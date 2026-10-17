"""Tests for loading the official Celo2 weights without JAX (dentseg.optimizers.celo2_checkpoint)."""
import hashlib
import os

import msgpack
import numpy as np
import pytest

from dentseg.optimizers import celo2_checkpoint as ck

SHAPES = {
    **{f"w0__{i}": (1, 8) for i in (0, 1, 2, 4, 6, 8)},
    **{f"w0__{i}": (3, 8) for i in (3, 5, 7, 9, 10, 11, 12, 13)},
    "b0": (8,), "w1": (8, 8), "b1": (8,), "w2": (8, 3), "b2": (3,),
}


def fake_flax_bytes(tree) -> bytes:
    """Serialise like ``flax.serialization.to_bytes``: ndarrays as msgpack ext type 1."""
    def default(obj):
        if isinstance(obj, np.ndarray):
            return msgpack.ExtType(1, msgpack.packb((obj.shape, obj.dtype.name.encode(), obj.tobytes())))
        raise TypeError(type(obj))
    return msgpack.packb(tree, default=default, use_bin_type=True)


def random_theta(seed=0, shapes=SHAPES):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(size=s).astype(np.float32) for k, s in shapes.items()}


def test_decode_round_trip():
    theta = random_theta()
    decoded = ck.decode_flax_msgpack(fake_flax_bytes({"ff_mod_stack": {"~": theta}}))
    for k, v in theta.items():
        np.testing.assert_array_equal(decoded["ff_mod_stack"]["~"][k], v)


def test_shape_validation(tmp_path):
    bad = dict(SHAPES, w1=(8, 9))
    p = tmp_path / "theta.state"
    p.write_bytes(fake_flax_bytes({"ff_mod_stack": {"~": random_theta(shapes=bad)}}))
    with pytest.raises(ValueError, match="w1"):
        ck.load_theta(p)


def test_load_theta_returns_float32_tensors(tmp_path):
    p = tmp_path / "theta.state"
    p.write_bytes(fake_flax_bytes({"ff_mod_stack": {"~": random_theta()}}))
    theta = ck.load_theta(p)
    assert set(theta) == set(SHAPES) and all(tuple(t.shape) == SHAPES[k] for k, t in theta.items())


def test_checksum_mismatch(monkeypatch, tmp_path):
    p = tmp_path / "theta.state"
    p.write_bytes(b"not the official weights")
    monkeypatch.setattr(ck, "hf_hub_download", lambda *a, **k: str(p))
    with pytest.raises(ck.ChecksumError):
        ck.download_theta()


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("DENTSEG_OFFLINE") == "1", reason="offline")
def test_real_weights_download_and_validate():
    path = ck.download_theta()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ck.THETA_SHA256
    assert set(ck.load_theta(path)) == set(SHAPES)

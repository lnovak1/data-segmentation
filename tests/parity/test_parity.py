"""The Flax ResNet18-UNet reproduces smp 0.6.0's outputs (spec §4). No training run starts before this passes."""

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import safetensors.numpy

from segstudy.model import UNetResNet18, convert_smp_state

REF = Path(os.environ.get("CARIES_SMP_REFERENCE", Path(__file__).resolve().parents[2] / "data" / "smp_reference"))


@pytest.mark.parity
@pytest.mark.skipif(not (REF / "smp_unet_r18_io.npz").exists(), reason="run tools/export_smp_reference.py first")
@pytest.mark.parametrize("size", ["512", "768"])
def test_flax_matches_smp(size):
    v = convert_smp_state(safetensors.numpy.load_file(REF / "smp_unet_r18_ref.safetensors"), encoder_only=False)
    io = np.load(REF / "smp_unet_r18_io.npz")
    with jax.default_matmul_precision("highest"):
        y = UNetResNet18().apply(v, jnp.asarray(io[f"x{size}"].transpose(0, 2, 3, 1)), False)
    assert float(jnp.abs(y - io[f"y{size}"].transpose(0, 2, 3, 1)).max()) <= 1e-4

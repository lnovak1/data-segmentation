"""The official pretrained Celo2 weights, loaded without JAX.

**What they are.** Celo2's update rule is a tiny MLP (30 input features → 8 → 8 → 3, ReLU)
applied independently to every parameter coordinate. Its 1,833-byte weight file was
meta-trained by the authors with Persistent Evolution Strategies on four small image
classification MLP tasks (MNIST, Fashion-MNIST, CIFAR-10, SVHN at 8×8) — Moudgil, Knyazev &
Belilovsky, "Celo2: Towards Learned Optimization Free Lunch", ICLR 2026, arXiv:2602.19142.
We never re-train them: the study uses Celo2 exactly as released.

**Where they come from.** Hugging Face ``amoudgl/celo2`` (MIT licence, not gated). The file is
pinned by **revision and SHA-256** so every run of the study uses byte-identical weights,
and a silent upstream change would fail loudly instead of changing results.

**Format.** ``theta.state`` is written by ``flax.serialization.to_bytes``: msgpack, where a
NumPy array is the extension type 1 whose payload is itself ``msgpack((shape, dtype_name,
raw_bytes))`` and a NumPy scalar is extension type 3 with payload ``msgpack((dtype_name,
raw_bytes))``. Decoding that by hand (:func:`decode_flax_msgpack`) avoids a JAX/Flax runtime
dependency; a test proves the result equals Flax's own loader.

**Layout.** The weights live at ``["ff_mod_stack"]["~"]``. The first layer is split by input
feature group (``w0__0 … w0__13``: width 1 or 3, matching the feature table in
:mod:`dentseg.optimizers.celo2`), followed by ``b0``, ``w1``, ``b1``, ``w2``, ``b2``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import msgpack
import numpy as np
import torch
from huggingface_hub import hf_hub_download

HF_REPO = "amoudgl/celo2"
HF_REVISION = "cc0e7927ebe54bdaa4c538c9e7b28873721ddb87"
HF_FILENAME = "theta.state"
THETA_SHA256 = "3cc2eb5faa73dc2636257cff206e5e146ffbfc69f1497cb069173c119fa49159"

EXPECTED_SHAPES: dict[str, tuple[int, ...]] = {
    **{f"w0__{i}": (1, 8) for i in (0, 1, 2, 4, 6, 8)},
    **{f"w0__{i}": (3, 8) for i in (3, 5, 7, 9, 10, 11, 12, 13)},
    "b0": (8,), "w1": (8, 8), "b1": (8,), "w2": (8, 3), "b2": (3,),
}


class ChecksumError(RuntimeError):
    """The downloaded weight file is not the pinned official file."""


def download_theta() -> Path:
    """Download (or reuse the cached) pinned ``theta.state`` and verify its SHA-256."""
    path = Path(hf_hub_download(HF_REPO, HF_FILENAME, revision=HF_REVISION))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != THETA_SHA256:
        raise ChecksumError(f"{path}: sha256 {digest} != pinned {THETA_SHA256}")
    return path


def _ext_hook(code: int, data: bytes):
    if code == 1:
        shape, dtype, buffer = msgpack.unpackb(data, raw=True)
        return np.frombuffer(buffer, dtype=np.dtype(dtype.decode())).reshape(shape).copy()
    if code == 3:
        dtype, buffer = msgpack.unpackb(data, raw=True)
        return np.frombuffer(buffer, dtype=np.dtype(dtype.decode()))[0]
    raise ValueError(f"unsupported flax msgpack extension type {code}")


def decode_flax_msgpack(data: bytes) -> dict:
    """Decode bytes written by ``flax.serialization.to_bytes`` into nested dicts of NumPy arrays."""
    return msgpack.unpackb(data, ext_hook=_ext_hook, raw=False, strict_map_key=False)


def load_theta(path: Path | None = None) -> dict[str, torch.Tensor]:
    """The Celo2 MLP weights as float32 tensors; ``path=None`` downloads the pinned file.

    Raises ``ValueError`` if any expected key is missing, unexpected or has the wrong shape.
    """
    path = download_theta() if path is None else Path(path)
    flat = decode_flax_msgpack(path.read_bytes())["ff_mod_stack"]["~"]
    problems = sorted(set(EXPECTED_SHAPES) ^ set(flat))
    problems += sorted(k for k in EXPECTED_SHAPES if k in flat and tuple(np.shape(flat[k])) != EXPECTED_SHAPES[k])
    if problems:
        raise ValueError(f"unexpected Celo2 weights in {path}: {', '.join(problems)}")
    return {k: torch.as_tensor(np.asarray(flat[k], dtype=np.float32)) for k in EXPECTED_SHAPES}

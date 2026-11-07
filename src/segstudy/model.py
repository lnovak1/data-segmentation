"""The segmenter: a Flax Linen copy of segmentation-models-pytorch 0.6.0's default
``smp.Unet("resnet18", encoder_weights="imagenet", classes=1)`` (spec §4).

* **Encoder:** torchvision ResNet18 without ``fc``/``avgpool`` (He et al., CVPR 2016): 7×7/2 conv →
  BN → ReLU, 3×3/2 max-pool, then four stages of two BasicBlocks (64, 128, 256, 512 channels). Its six
  features (the input, then strides 2, 4, 8, 16, 32) feed the decoder.
* **Decoder:** 5 blocks with 256, 128, 64, 32 and 16 channels (Ronneberger et al., MICCAI 2015). Each
  resizes ×2 with nearest-neighbour to the next skip's size, concatenates that skip (none for the last
  block), then applies Conv3×3 (no bias) + BN + ReLU twice. No centre block, no attention.
* **Head:** Conv3×3, 16 → 1, with bias: one logit of "decay" per pixel.

Two things differ from a naive Flax port and both matter for numerical parity with PyTorch:

* **Padding is explicit and symmetric** (3 for the stem, 1 for every 3×3 conv and for the max-pool,
  which pads with −∞). Flax ``'SAME'`` pads stride-2 layers asymmetrically on even inputs, which shifts
  the sampling grid.
* **BatchNorm uses** ``momentum=0.9`` **and** ``epsilon=1e-5``: PyTorch's running-average update with
  its momentum 0.1, and its epsilon.

Submodule names mirror smp's state-dict names so that loading weights is a rename (see
:func:`convert_smp_state`). Layout is NHWC with HWIO kernels — for Celo2, the (in, out) matrix of each
kernel tap is the last two axes, as its authors intended. Decoder and head start the way smp
initialises them (``base/initialization.py``): Kaiming-uniform (fan_in, ReLU) decoder convs,
Xavier-uniform head, BN γ = 1 and β = 0, zero biases.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import safetensors.numpy
from flax import traverse_util

from segstudy.weights import WeightsError

DECODER_CHANNELS = (256, 128, 64, 32, 16)
STAGES = ((64, 1), (128, 2), (256, 2), (512, 2))  # (channels, stride of the first block)
KAIMING_UNIFORM = nn.initializers.variance_scaling(2.0, "fan_in", "uniform")
XAVIER_UNIFORM = nn.initializers.xavier_uniform()


def _pad(p: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return ((p, p), (p, p))


def _bn(train: bool, name: str) -> nn.BatchNorm:
    return nn.BatchNorm(use_running_average=not train, momentum=0.9, epsilon=1e-5, name=name)


class BasicBlock(nn.Module):
    """torchvision's BasicBlock: two 3×3 convs with BN, plus an identity or 1×1/stride shortcut."""

    features: int
    strides: int
    downsample: bool

    @nn.compact
    def __call__(self, x: jax.Array, train: bool) -> jax.Array:
        conv = partial(nn.Conv, self.features, use_bias=False)
        y = conv((3, 3), (self.strides, self.strides), padding=_pad(1), name="conv1")(x)
        y = nn.relu(_bn(train, "bn1")(y))
        y = conv((3, 3), padding=_pad(1), name="conv2")(y)
        y = _bn(train, "bn2")(y)
        if self.downsample:
            x = conv((1, 1), (self.strides, self.strides), padding="VALID", name="downsample_conv")(x)
            x = _bn(train, "downsample_bn")(x)
        return nn.relu(y + x)


class Encoder(nn.Module):
    """ResNet18 trunk returning the six features smp's Unet decoder consumes."""

    @nn.compact
    def __call__(self, x: jax.Array, train: bool) -> list[jax.Array]:
        feats = [x]
        y = nn.Conv(64, (7, 7), (2, 2), padding=_pad(3), use_bias=False, name="conv1")(x)
        y = nn.relu(_bn(train, "bn1")(y))
        feats.append(y)
        y = nn.max_pool(y, (3, 3), (2, 2), padding=_pad(1))
        in_ch = 64
        for i, (ch, stride) in enumerate(STAGES, start=1):
            y = BasicBlock(ch, stride, downsample=stride != 1 or in_ch != ch, name=f"layer{i}_0")(y, train)
            y = BasicBlock(ch, 1, downsample=False, name=f"layer{i}_1")(y, train)
            in_ch = ch
            feats.append(y)
        return feats


class Conv2dReLU(nn.Module):
    """smp's Conv2dReLU with batch norm: Conv3×3 (no bias) → BN → ReLU."""

    features: int

    @nn.compact
    def __call__(self, x: jax.Array, train: bool) -> jax.Array:
        x = nn.Conv(self.features, (3, 3), padding=_pad(1), use_bias=False, kernel_init=KAIMING_UNIFORM, name="conv")(x)
        return nn.relu(_bn(train, "bn")(x))


class DecoderBlock(nn.Module):
    """Nearest-neighbour resize to the skip's size, concatenate the skip, two Conv2dReLU."""

    features: int

    @nn.compact
    def __call__(self, x: jax.Array, skip: jax.Array | None, target_hw: tuple[int, int], train: bool) -> jax.Array:
        x = jax.image.resize(x, (x.shape[0], *target_hw, x.shape[-1]), method="nearest")
        if skip is not None:
            x = jnp.concatenate([x, skip], axis=-1)
        x = Conv2dReLU(self.features, name="conv1")(x, train)
        return Conv2dReLU(self.features, name="conv2")(x, train)


class Decoder(nn.Module):
    """smp's UnetDecoder for a depth-5 encoder without a centre block."""

    def setup(self) -> None:
        self.blocks = [DecoderBlock(ch) for ch in DECODER_CHANNELS]

    def __call__(self, feats: list[jax.Array], train: bool) -> jax.Array:
        shapes = [(f.shape[1], f.shape[2]) for f in feats][::-1]  # (h, w), deepest first: hw/32, hw/16, ..., hw
        skips = feats[1:-1][::-1]  # layer3, layer2, layer1, stem; the input itself is not a skip
        x = feats[-1]
        for i, block in enumerate(self.blocks):
            x = block(x, skips[i] if i < len(skips) else None, shapes[i + 1], train)
        return x


class SegmentationHead(nn.Module):
    """Conv3×3 from the last decoder block to one logit per pixel."""

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return nn.Conv(
            1, (3, 3), padding=_pad(1), kernel_init=XAVIER_UNIFORM, bias_init=nn.initializers.zeros, name="conv"
        )(x)


class UNetResNet18(nn.Module):
    """``smp.Unet("resnet18", classes=1)`` in Flax: NHWC images in, N×H×W×1 logits out."""

    def setup(self) -> None:
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.segmentation_head = SegmentationHead()

    def encode(self, x: jax.Array, train: bool) -> list[jax.Array]:
        """The six encoder features (input, strides 2, 4, 8, 16, 32)."""
        assert x.shape[1] % 32 == 0 and x.shape[2] % 32 == 0, f"H and W must be multiples of 32, got {x.shape}"
        return self.encoder(x, train)

    def __call__(self, x: jax.Array, train: bool) -> jax.Array:
        return self.segmentation_head(self.decoder(self.encode(x, train), train))


def init_variables(rng: jax.Array, input_hw: tuple[int, int] = (512, 512)) -> dict:
    """Fresh ``{"params", "batch_stats"}`` (random encoder; see ``pretrained_variables`` for ImageNet)."""
    variables = UNetResNet18().init(rng, jnp.zeros((1, *input_hw, 3), jnp.float32), False)
    return {"params": variables["params"], "batch_stats": variables["batch_stats"]}


# ------------------------------------------------------------------------------------- input and features

# The normalisation the ImageNet encoder was trained with (torchvision's constants, which smp uses).
IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), np.float32)


def normalize_u8(images_u8: np.ndarray) -> np.ndarray:
    """uint8 (…, 3) → float32: ÷255, then ImageNet mean and std per channel. Fixed constants: nothing is fitted
    on the study's data (D09)."""
    return ((np.asarray(images_u8, np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD


@functools.lru_cache(maxsize=1)
def _pooled_layer4() -> Callable[[dict, jax.Array], jax.Array]:
    model = UNetResNet18()

    def fn(variables: dict, x: jax.Array) -> jax.Array:
        stages = cast(list[jax.Array], model.apply(variables, x, False, method=UNetResNet18.encode))
        feats = stages[-1].mean(axis=(1, 2))
        return feats / jnp.linalg.norm(feats, axis=-1, keepdims=True)

    return jax.jit(fn)


def encoder_features(variables: dict, images_u8: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """N×H×W×3 uint8 → N×512 float32: L2-normalised global average of the encoder's ``layer4`` (D08).

    Batches are padded to ``batch_size`` so the jitted function compiles once per image size.
    """
    fn = _pooled_layer4()
    out = []
    for s in range(0, len(images_u8), batch_size):
        batch = normalize_u8(images_u8[s : s + batch_size])
        real = len(batch)
        if real < batch_size:
            batch = np.concatenate([batch, np.zeros((batch_size - real, *batch.shape[1:]), np.float32)])
        out.append(np.asarray(fn(variables, jnp.asarray(batch)))[:real])
    return np.concatenate(out).astype(np.float32)


# ----------------------------------------------------------------------------------------------- weights


_LEAF = {"kernel": "weight", "scale": "weight", "bias": "bias", "mean": "running_mean", "var": "running_var"}


def _smp_name(path: tuple[str, ...]) -> str:
    """Flax variable path (without the collection) → smp state-dict name.

    ``layer2_0`` → ``layer2.0``, ``blocks_3`` → ``blocks.3``, ``downsample_conv``/``_bn`` → ``downsample.0``/``.1``;
    in the decoder and the head, smp's ``Sequential`` indices: ``conv`` → ``0``, ``bn`` → ``1``.
    """
    parts: list[str] = []
    for key in path[:-1]:
        if m := re.fullmatch(r"(layer\d|blocks)_(\d+)", key):
            parts += [m.group(1), m.group(2)]
        elif key in ("downsample_conv", "downsample_bn"):
            parts += ["downsample", "0" if key == "downsample_conv" else "1"]
        elif path[0] in ("decoder", "segmentation_head") and key in ("conv", "bn"):
            parts.append("0" if key == "conv" else "1")
        else:
            parts.append(key)
    return ".".join([*parts, _LEAF[path[-1]]])


@functools.cache
def _template() -> dict[str, tuple[str, tuple[str, ...], tuple[int, ...]]]:
    """smp name → (collection, Flax path, Flax shape) for every model variable (shapes only, no compute)."""
    shapes = jax.eval_shape(lambda: init_variables(jax.random.key(0), (64, 64)))
    out = {}
    for collection in ("params", "batch_stats"):
        for path, leaf in traverse_util.flatten_dict(shapes[collection]).items():
            out[_smp_name(path)] = (collection, path, tuple(leaf.shape))
    return out


def convert_smp_state(arrays: dict[str, np.ndarray], *, encoder_only: bool) -> dict:
    """smp tensors (OIHW) → Flax ``{"params", "batch_stats"}`` (HWIO).

    ``encoder_only``: names lack the ``encoder.`` prefix (the smp-hub encoder file), ``fc.*`` is dropped,
    and only the encoder subtrees are returned. ``num_batches_tracked`` counters are always dropped. Any
    other unmapped, missing or wrongly shaped tensor raises :class:`WeightsError` naming it.
    """
    expected = {name: entry for name, entry in _template().items() if not encoder_only or entry[1][0] == "encoder"}
    prefix = "encoder." if encoder_only else ""
    given = {
        prefix + k: v
        for k, v in arrays.items()
        if not k.endswith("num_batches_tracked") and not (encoder_only and k.startswith("fc."))
    }
    unexpected, missing = sorted(given.keys() - expected.keys()), sorted(expected.keys() - given.keys())
    if unexpected:
        raise WeightsError(f"unmapped tensors: {', '.join(unexpected)}")
    if missing:
        raise WeightsError(f"missing tensors: {', '.join(missing)}")
    flat = {}
    for name, (collection, path, shape) in expected.items():
        arr = np.asarray(given[name], dtype=np.float32)
        if path[-1] == "kernel":
            arr = arr.transpose(2, 3, 1, 0)  # OIHW -> HWIO
        if arr.shape != shape:
            raise WeightsError(f"{name}: shape {arr.shape} (after layout change) does not fit {shape}")
        flat[(collection, *path)] = jnp.asarray(arr)
    return traverse_util.unflatten_dict(flat)


def pretrained_variables(rng: jax.Array, encoder_file: Path | None, input_hw: tuple[int, int] = (512, 512)) -> dict:
    """Fresh variables with the ImageNet encoder from ``encoder_file`` loaded; ``None`` keeps the random init.

    ``encoder_file`` is the verified ``model.safetensors`` from :func:`segstudy.weights.fetch_encoder`.
    """
    variables = init_variables(rng, input_hw)
    if encoder_file is None:
        return variables
    encoder = convert_smp_state(safetensors.numpy.load_file(encoder_file), encoder_only=True)
    return {c: {**variables[c], "encoder": encoder[c]["encoder"]} for c in ("params", "batch_stats")}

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

from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp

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
        x = nn.Conv(self.features, (3, 3), padding=_pad(1), use_bias=False, kernel_init=KAIMING_UNIFORM,
                    name="conv")(x)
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
        shapes = [f.shape[1:3] for f in feats][::-1]  # deepest first: hw/32, hw/16, ..., hw
        skips = feats[1:-1][::-1]  # layer3, layer2, layer1, stem; the input itself is not a skip
        x = feats[-1]
        for i, block in enumerate(self.blocks):
            x = block(x, skips[i] if i < len(skips) else None, shapes[i + 1], train)
        return x


class SegmentationHead(nn.Module):
    """Conv3×3 from the last decoder block to one logit per pixel."""

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return nn.Conv(1, (3, 3), padding=_pad(1), kernel_init=XAVIER_UNIFORM,
                       bias_init=nn.initializers.zeros, name="conv")(x)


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

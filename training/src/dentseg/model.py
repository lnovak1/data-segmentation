"""The segmenter: a UNet (Ronneberger et al., MICCAI 2015) with a ResNet18 encoder
(He et al., CVPR 2016) pretrained on ImageNet, from segmentation_models_pytorch
(Iakubovskii, 2019).

Every arm of the study trains this same model, fully fine-tuned (no frozen layers), with
one output channel: the logit of "decay" per pixel. ``encoder_weights: null`` gives a
randomly initialised encoder, used only by the offline unit tests.
"""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch


def build_model(cfg: dict) -> torch.nn.Module:
    """``smp.Unet(resnet18, imagenet, in_channels=3, classes=1)`` from ``cfg["model"]``."""
    m = cfg["model"]
    return smp.Unet(encoder_name=m.get("encoder", "resnet18"), encoder_weights=m.get("encoder_weights", "imagenet"),
                    in_channels=3, classes=1)

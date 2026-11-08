"""Export segmentation-models-pytorch 0.6.0's ResNet18-UNet as the parity reference (spec §4).

Runs on Windows in ``playground/.venv-torch`` (CPU torch + ``segmentation-models-pytorch==0.6.0``); this is
the only file in the playground that imports torch. It builds ``smp.Unet("resnet18", "imagenet",
classes=1)`` with a fixed seed and overwrites every BatchNorm's running statistics and affine parameters
with seeded random values, so that a wrong BatchNorm mapping in the Flax port cannot pass. It then saves
the full state dict, two random inputs (512×512 and 768×1152) with their eval-mode outputs, and the
library versions. ``tests/test_parity.py`` loads these into the Flax model and compares.

Usage (repository root, with the parity group installed: uv sync --locked --group parity):
    uv run --no-sync python tools/export_smp_reference.py --out data/smp_reference
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import safetensors.torch
import segmentation_models_pytorch as smp
import torch


def export(out_dir: Path, seed: int = 0) -> None:
    """Write ``smp_unet_r18_ref.safetensors``, ``smp_unet_r18_io.npz`` and ``smp_unet_r18_meta.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = smp.Unet("resnet18", encoder_weights="imagenet", classes=1)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                n = m.num_features
                m.running_mean.copy_(torch.randn(n, generator=gen) * 0.1)
                m.running_var.copy_(torch.rand(n, generator=gen) + 0.5)
                m.weight.copy_(torch.rand(n, generator=gen) + 0.5)
                m.bias.copy_(torch.randn(n, generator=gen) * 0.1)
    model.eval()
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    safetensors.torch.save_file(state, str(out_dir / "smp_unet_r18_ref.safetensors"))
    io = {}
    with torch.no_grad():
        for name, shape in (("512", (1, 3, 512, 512)), ("768", (1, 3, 768, 1152))):
            x = torch.randn(*shape, generator=gen)
            io[f"x{name}"] = x.numpy().astype(np.float32)
            io[f"y{name}"] = model(x).numpy().astype(np.float32)
    np.savez(out_dir / "smp_unet_r18_io.npz", **io)
    meta = {
        "torch": torch.__version__,
        "smp": smp.__version__,
        "seed": seed,
        "model": 'smp.Unet("resnet18", encoder_weights="imagenet", classes=1)',
        "bn_randomised": "running_mean~N(0,0.1), running_var~U(0.5,1.5), weight~U(0.5,1.5), bias~N(0,0.1)",
    }
    (out_dir / "smp_unet_r18_meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/smp_reference"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    export(args.out, args.seed)
    print(json.loads((args.out / "smp_unet_r18_meta.json").read_text()))


if __name__ == "__main__":
    main()

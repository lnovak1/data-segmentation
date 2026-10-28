# Encoder choice: the default ImageNet ResNet18-UNet (2026-10-27)

**Decision.** Mirror segmentation-models-pytorch 0.6.0's `smp.Unet("resnet18", encoder_weights="imagenet")`
in Flax, and feed it the grey X-rays repeated to 3 channels with ImageNet mean/std. ResNet18 + UNet
is the standard segmentation architecture, and it is also what the dentseg study trains.

The full survey behind this (three research notes and a ranked report, about 16k words, with every
source URL) is archived in `docs/archive/2026-10-27-encoder-research.zip`.

## What "default" means (smp 0.6.0 source)

smp 0.6.0 was released 2026-10-26 and is the version this study pins (user's choice). dentseg pins
0.5.0 (`>=0.5,<0.6`, released 2025-04-17). For this model the two are the same: the v0.5.0 and
v0.6.0 tags have byte-identical `decoders/unet/decoder.py`, `base/modules.py`,
`base/initialization.py` and `encoders/resnet.py` (including the weight revision pin). `unet/model.py`
differs only in docstrings, and `base/heads.py` only in the `upsampling > 1` path, which Unet does not
use. 0.6.0 loads the encoder's `model.safetensors` from the Hugging Face Hub at the pinned revision.

- **Encoder:** torchvision ResNet18 (BasicBlock, layers 2-2-2-2) without `fc` and `avgpool`, depth 5.
  Features have 3, 64, 64, 128, 256 and 512 channels at strides 1, 2, 4, 8, 16 and 32.
- **Weights:** `smp-hub/resnet18.imagenet` at revision `3f2325ff978283d47aa6a1d6878ca20565622683`
  (pinned in smp's `encoders/resnet.py`), stored as `model.safetensors`.
- **Decoder:** 5 blocks with 256, 128, 64, 32 and 16 channels. Each block resizes ×2 with
  nearest-neighbour to the next skip's size, concatenates the skip (256, 128, 64, 64, none), then
  applies Conv3×3 (no bias) + BatchNorm + ReLU twice. No centre block, no attention.
- **Head:** Conv3×3 from 16 channels to 1 logit, with bias, no activation, no upsampling.
- **Initialisation:** Kaiming-uniform (fan_in, ReLU) for decoder convs, Xavier-uniform for the head,
  BatchNorm γ = 1 and β = 0, biases 0.
- **Input:** 3 channels, mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225); height and width
  multiples of 32.

## Why not a grayscale-pretrained encoder

- **No dental ResNet18 or UNet-ResNet18 worth using is public.** Of 173 dental vision repos on
  Hugging Face, one holds a ResNet18: an undocumented CC BY-NC-SA classifier
  (`chemahc94/dentex-tooth-segmentation`). The CariesXrays authors' model is a ResNet-50 Faster R-CNN
  behind a Google sign-in, trained on the same images.
- **No ResNet18 pretrained on grayscale ImageNet, or with a native 1-channel stem, has been
  released.** Xie & Richmond (ECCVW 2018) used Inception-V3 and released no weights.
- **The grayscale candidates are chest X-ray models:** MoCo-CXR `r8w-00001` (MIDL 2021; no licence
  file) and C2L ResNet-18 (MICCAI 2020; weights unlicensed). RadImageNet's ResNet18 is CT/MRI/US only,
  and the GLoRIA ResNet18 file could not be confirmed.
- **On dental images the evidence favours ImageNet.** Okazaki et al. (J Imaging Inform Med 2024,
  PMC11811346): RadImageNet AUC 0.68 vs ImageNet 0.74 on panoramics. Rahman & Bagci (arXiv
  2609.14703, 2026): chest-radiograph pretraining transferred less well than ImageNet on periapicals.
  Raghu et al., "Transfusion" (arXiv 1902.07208): ImageNet transfer adds little on large medical tasks.
- **No public whole UNet-ResNet18 trained on medical grayscale images exists** (637 smp-tagged
  Hugging Face repos checked), so only the encoder is pretrained, as in smp's default.

## Citing the weights in the paper

The smp-hub card names `resnet18-5c106cde.pth`, but sampled tensors are byte-identical to
`timm/resnet18.tv_in1k`, i.e. torchvision `IMAGENET1K_V1` (`resnet18-f37072fd`). Cite them as
torchvision `IMAGENET1K_V1` via `smp-hub/resnet18.imagenet` at revision `3f2325ff…`. Licence:
BSD-3-Clause for the torchvision weights (as timm lists them); the smp-hub card says "other".

## Porting pitfalls (PyTorch → Flax)

- **Padding.** On even input sizes (512, 768, 1152), Flax `'SAME'` pads stride-2 layers
  asymmetrically: (2,3) for the 7×7 stem where PyTorch uses (3,3), and (0,1) for the max-pool and the
  stride-2 3×3 convs where PyTorch uses (1,1). The stem output then differs by up to 4.3; it is a
  shifted grid, not rounding. Use explicit symmetric padding everywhere; pad the max-pool with −∞
  (`flax.linen.max_pool` defaults to `'VALID'`).
- **BatchNorm:** `momentum=0.9` (Flax's default 0.99 is PyTorch's 0.01), `epsilon=1e-5`.
- **Layout:** conv kernels OIHW → HWIO with transpose `(2, 3, 1, 0)`; drop `num_batches_tracked`.

"""PyTorch datasets over the resized cache: random crops for training, whole images for evaluation.

**Training crops.** A cached image (≈1536×742) is too large for a batch of 8 in fp32, and most
of it is background: lesions are small (median ≈37×43 px at this scale). Each training item is
therefore a ``crop × crop`` window (512 by default). With probability ``lesion_crop_prob`` the
window is centred on a random lesion box plus a uniform jitter of ±crop/4 per axis, so small
objects are not starved; otherwise the window is uniform over the image. The window is
clamped inside the image.

**Evaluation.** The whole cached image is fed in one pass, padded at the bottom and right to
a multiple of 32 (the UNet's total down-sampling): the image with 0 (the normalised mean,
i.e. "no information") and the mask with 255, the *ignore* label, so padding never counts in
any metric. ``size`` records the unpadded ``(H, W)`` to crop predictions back exactly.

**Input encoding.** Grayscale is repeated to 3 channels and normalised with ImageNet
statistics, because the ResNet18 encoder was pretrained on RGB ImageNet.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_MULTIPLE = 32
IGNORE = 255


def _normalise(x: torch.Tensor) -> torch.Tensor:
    """``x``: float in [0, 1], shape (1|3, H, W) → 3-channel ImageNet-normalised tensor."""
    x = x.expand(3, *x.shape[-2:]) if x.shape[0] == 1 else x
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def to_model_input(gray: np.ndarray) -> torch.Tensor:
    """uint8 ``H × W`` grayscale → normalised float ``3 × H × W`` tensor."""
    x = torch.tensor(np.asarray(gray)).float().div_(255.0).unsqueeze(0)
    return _normalise(x).contiguous()


def _load(cache_dir: Path, image_id: str) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(cache_dir / "images" / f"{image_id}.png") as im:
        img = np.array(im.convert("L"))
    with Image.open(cache_dir / "masks_box" / f"{image_id}.png") as m:
        mask = np.array(m)
    return img, mask


class CariesTrainDataset(Dataset):
    """Random ``crop × crop`` training windows, lesion-centred with probability ``lesion_crop_prob``."""

    def __init__(self, cache_dir: Path, image_ids: Sequence[str], crop: int = 512,
                 lesion_crop_prob: float = 0.5, transforms: Callable | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.image_ids = list(image_ids)
        self.crop = crop
        self.lesion_crop_prob = lesion_crop_prob
        self.transforms = transforms
        self.boxes = json.loads((self.cache_dir / "boxes.json").read_text())
        meta_path = self.cache_dir / "meta.json"
        self.sizes = ({i: tuple(v["cache"]) for i, v in json.loads(meta_path.read_text()).items()}
                      if meta_path.exists() else {})

    def __len__(self) -> int:
        return len(self.image_ids)

    def _size(self, image_id: str) -> tuple[int, int]:
        if image_id not in self.sizes:
            with Image.open(self.cache_dir / "images" / f"{image_id}.png") as im:
                self.sizes[image_id] = im.size
        return self.sizes[image_id]

    def sample_origin(self, image_id: str) -> tuple[int, int]:
        """Top-left ``(x0, y0)`` of a crop window, drawn from torch's global RNG."""
        w, h = self._size(image_id)
        c = self.crop
        boxes = self.boxes.get(image_id, [])
        if boxes and torch.rand(()).item() < self.lesion_crop_prob:
            b = boxes[int(torch.randint(len(boxes), ()))]
            jx, jy = (torch.rand(2) * 2 - 1).mul(c / 4).tolist()
            cx, cy = (b["xmin"] + b["xmax"]) / 2 + jx, (b["ymin"] + b["ymax"]) / 2 + jy
            x0, y0 = round(cx - c / 2), round(cy - c / 2)
        else:
            x0 = int(torch.randint(max(1, w - c + 1), ()))
            y0 = int(torch.randint(max(1, h - c + 1), ()))
        return min(max(0, x0), max(0, w - c)), min(max(0, y0), max(0, h - c))

    def __getitem__(self, index: int) -> dict:
        image_id = self.image_ids[index]
        img, mask = _load(self.cache_dir, image_id)
        x0, y0 = self.sample_origin(image_id)
        c = self.crop
        img_c = np.zeros((c, c), np.uint8)
        mask_c = np.zeros((c, c), np.uint8)
        window = img[y0:y0 + c, x0:x0 + c]
        img_c[:window.shape[0], :window.shape[1]] = window
        mask_c[:window.shape[0], :window.shape[1]] = mask[y0:y0 + c, x0:x0 + c]
        image_t = tv_tensors.Image(torch.from_numpy(img_c).unsqueeze(0))
        mask_t = tv_tensors.Mask(torch.from_numpy(mask_c).unsqueeze(0))
        if self.transforms is not None:
            image_t, mask_t = self.transforms(image_t, mask_t)
        image = _normalise(image_t.as_subclass(torch.Tensor).float().div(255.0)).contiguous()
        return {"image": image, "mask": mask_t.as_subclass(torch.Tensor).float(), "image_id": image_id}


class CariesEvalDataset(Dataset):
    """Whole cached images, padded to a multiple of 32; padded mask pixels are 255 (ignore)."""

    def __init__(self, cache_dir: Path, image_ids: Sequence[str]) -> None:
        self.cache_dir = Path(cache_dir)
        self.image_ids = list(image_ids)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> dict:
        image_id = self.image_ids[index]
        img, mask = _load(self.cache_dir, image_id)
        h, w = img.shape
        hp, wp = -(-h // PAD_MULTIPLE) * PAD_MULTIPLE, -(-w // PAD_MULTIPLE) * PAD_MULTIPLE
        image = torch.zeros((3, hp, wp), dtype=torch.float32)
        image[:, :h, :w] = to_model_input(img)
        target = torch.full((1, hp, wp), IGNORE, dtype=torch.uint8)
        target[0, :h, :w] = torch.from_numpy(np.ascontiguousarray(mask))
        return {"image": image, "mask": target, "image_id": image_id, "size": (h, w)}


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive numpy/random seeds from torch's per-worker seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_generator(seed: int) -> torch.Generator:
    """A seeded generator for a DataLoader, so shuffling and worker seeds are reproducible."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g

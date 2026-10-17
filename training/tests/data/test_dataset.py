"""Tests for the crop-sampling training dataset, the padded evaluation dataset and transforms."""
import json

import numpy as np
import torch
from PIL import Image

from dentseg.data.dataset import (IMAGENET_MEAN, IMAGENET_STD, CariesEvalDataset, CariesTrainDataset,
                                  to_model_input)
from dentseg.data.transforms import build_train_transforms


def test_train_item_shapes(synthetic_dataset):
    ds = CariesTrainDataset(synthetic_dataset / "cache_128", ["000001"], crop=32)
    item = ds[0]
    assert item["image"].shape == (3, 32, 32) and item["mask"].shape == (1, 32, 32)
    assert item["image"].dtype == torch.float32 and item["image_id"] == "000001"


def test_lesion_crop_contains_lesion(synthetic_dataset):
    ds = CariesTrainDataset(synthetic_dataset / "cache_128", ["000001"], crop=32, lesion_crop_prob=1.0)
    torch.manual_seed(0)
    assert all(ds[0]["mask"].sum() > 0 for _ in range(20))


def test_uniform_crop_varies(synthetic_dataset):
    ds = CariesTrainDataset(synthetic_dataset / "cache_128", ["000004"], crop=32, lesion_crop_prob=0.0)
    torch.manual_seed(0)
    origins = {ds.sample_origin("000004") for _ in range(50)}
    assert len(origins) >= 5


def test_eval_padding_exact(synthetic_dataset, tmp_path):
    item = CariesEvalDataset(synthetic_dataset / "cache_128", ["000001"])[0]
    assert item["image"].shape == (3, 64, 128) and item["size"] == (64, 128)
    cache = tmp_path / "cache_x"
    (cache / "images").mkdir(parents=True)
    (cache / "masks_box").mkdir()
    Image.fromarray(np.full((70, 100), 200, np.uint8)).save(cache / "images/x.png")
    Image.fromarray(np.ones((70, 100), np.uint8)).save(cache / "masks_box/x.png")
    (cache / "boxes.json").write_text(json.dumps({"x": []}))
    item = CariesEvalDataset(cache, ["x"])[0]
    assert item["image"].shape == (3, 96, 128) and item["mask"].shape == (1, 96, 128)
    assert item["size"] == (70, 100)
    assert (item["mask"][0, 70:, :] == 255).all() and (item["mask"][0, :, 100:] == 255).all()
    assert (item["mask"][0, :70, :100] == 1).all() and (item["image"][:, 70:, :] == 0).all()


def test_transforms_keep_mask_binary():
    from torchvision import tv_tensors

    torch.manual_seed(0)
    t = build_train_transforms()
    img = tv_tensors.Image(torch.randint(0, 256, (1, 64, 64), dtype=torch.uint8))
    mask = torch.zeros((1, 64, 64), dtype=torch.uint8)
    mask[:, 20:40, 20:40] = 1
    for _ in range(10):
        _, m = t(img, tv_tensors.Mask(mask))
        assert set(torch.unique(m).tolist()) <= {0, 1}


def test_to_model_input_normalisation():
    x = to_model_input(np.full((4, 5), 255, np.uint8))
    assert x.shape == (3, 4, 5)
    for c in range(3):
        assert torch.allclose(x[c], torch.full((4, 5), (1 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]))

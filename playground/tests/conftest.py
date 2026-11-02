"""Shared fixtures: the shipped configuration and edited copies of it."""
import configparser
import json
import os
from pathlib import Path

# The test process takes GPU memory as it needs it instead of reserving 75% of the card up front, so
# tests that start their own JAX process (test_env's allocation check) find the memory free.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import pytest

from config import load_config

PLAYGROUND = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    """The shipped ``config.cfg``, parsed."""
    return load_config(PLAYGROUND / "config.cfg")


@pytest.fixture
def tmp_cfg(tmp_path):
    """Factory: ``tmp_cfg({section: {key: value}})`` writes an edited copy of ``config.cfg``."""

    def make(edits: dict[str, dict[str, str]]) -> Path:
        parser = configparser.ConfigParser(inline_comment_prefixes=(";",), interpolation=None)
        parser.optionxform = str
        parser.read(PLAYGROUND / "config.cfg", encoding="utf-8")
        for section, values in edits.items():
            if not parser.has_section(section):
                parser.add_section(section)
            for key, value in values.items():
                parser.set(section, key, value)
        path = tmp_path / "config.cfg"
        with path.open("w", encoding="utf-8") as f:
            parser.write(f)
        return path

    return make


@pytest.fixture
def tiny_split():
    """``(images, ids, boxes)`` like ``data.load_split``: 5 uint8 images of 96x128, the last without boxes."""
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (5, 96, 128), dtype=np.uint8)
    ids = [f"00000{i}" for i in range(1, 6)]
    boxes = {i: [{"box_id": f"{i}_b00", "xmin": 10 + 8 * k, "ymin": 20, "xmax": 30 + 8 * k, "ymax": 44}]
             for k, i in enumerate(ids[:4])}
    boxes[ids[4]] = []
    return images, ids, boxes


@pytest.fixture
def tiny_data_dir(tmp_path):
    """``prep.py``'s output layout: 6 train / 5 val / 5 test grey 96x128 images, the last of each without boxes."""
    out = tmp_path / "data"
    out.mkdir()
    rng = np.random.default_rng(1)
    index, boxes = {}, {}
    for split, n in (("train", 6), ("val", 5), ("test", 5)):
        ids = [f"{split[:2]}{i:04d}" for i in range(n)]
        np.save(out / f"images_{split}.npy", rng.integers(0, 256, (n, 96, 128), dtype=np.uint8))
        index[split] = ids
        for k, image_id in enumerate(ids):
            boxes[image_id] = [] if k == n - 1 else [
                {"box_id": f"{image_id}_b00", "xmin": 20 + 4 * k, "ymin": 30, "xmax": 44 + 4 * k, "ymax": 60}]
    (out / "index.json").write_text(json.dumps(index))
    (out / "boxes.json").write_text(json.dumps(boxes))
    return out


TINY_EDITS = {"run": {"backup_dir": ""},  # tests must never write to the real backup disk
              "model": {"pretrained": "false"}, "data": {"crop": "64"},
              "train": {"batch_size": "2", "eval_batch_size": "4", "epochs": "2"},
              "optim.celo2": {"theta": str(PLAYGROUND / "celo2" / "theta.state")}}


def tiny_edits(**changes: dict[str, str]) -> dict[str, dict[str, str]]:
    """``TINY_EDITS`` with some sections' keys changed, e.g. ``tiny_edits(train={"epochs": "3"})``."""
    out = {s: dict(v) for s, v in TINY_EDITS.items()}
    for section, values in changes.items():
        out.setdefault(section.replace("__", "."), {}).update(values)
    return out


@pytest.fixture
def cfg_path(tmp_cfg):
    """A tiny, CPU-friendly copy of the config (random encoder, 64-px crops, 2 epochs)."""
    return tmp_cfg(TINY_EDITS)


@pytest.fixture
def tiny_cfg(cfg_path):
    return load_config(cfg_path)

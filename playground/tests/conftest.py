"""Shared fixtures: the shipped configuration and edited copies of it."""
import configparser
from pathlib import Path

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

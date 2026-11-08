"""Shared fixtures.

Until Task 12 replaces the legacy CariesXrays pipeline, ``cfg``/``tmp_cfg``/``tiny_*`` describe
``configs/caries_legacy.cfg``. ``theta_file`` is the pinned Celo2 weight file from Hugging Face.
"""

import configparser
import json
import os
from pathlib import Path

# The test process takes GPU memory as it needs it instead of reserving 75% of the card up front, so
# tests that start their own JAX process (test_env's allocation check) find the memory free.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import pytest

from segstudy.config import load_config
from segstudy.hashing import sha256_file

REPO = Path(__file__).resolve().parents[1]
LEGACY_CFG = REPO / "configs" / "caries_legacy.cfg"
THETA_REPO, THETA_REVISION = "amoudgl/celo2", "cc0e7927ebe54bdaa4c538c9e7b28873721ddb87"
THETA_SHA256 = "3cc2eb5faa73dc2636257cff206e5e146ffbfc69f1497cb069173c119fa49159"


def _theta_path() -> Path:
    """The pinned ``theta.state`` (1.8 KB), from the Hugging Face cache or downloaded once."""
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(THETA_REPO, "theta.state", revision=THETA_REVISION))
    except Exception:  # offline: tests that need the file fail on the hash check, the rest still run
        return REPO / "weights" / "celo2" / "theta.state"


THETA_FILE = _theta_path()


@pytest.fixture(scope="session")
def theta_file() -> Path:
    """The pinned Celo2 weight file, checked against its SHA-256."""
    assert THETA_FILE.exists() and sha256_file(THETA_FILE) == THETA_SHA256, f"{THETA_FILE}: not the pinned theta.state"
    return THETA_FILE


def optimizer_for(cfg: dict, arm: str, lr: float, total_steps: int):
    """``segstudy.optim.build_optimizer`` with the arm's settings taken from a parsed config."""
    from segstudy.optim import build_optimizer

    o = cfg[f"optim.{arm}"]
    return build_optimizer(
        arm,
        lr=lr,
        total_steps=total_steps,
        warmup_frac=cfg["train"]["warmup_frac"],
        weight_decay=o["weight_decay"],
        mult_1d=o.get("mult_1d"),
        theta_file=o.get("theta", THETA_FILE),
        theta_sha256=o.get("theta_sha256"),
    )


@pytest.fixture
def cfg():
    """The legacy config, parsed, with ``optim.celo2.theta`` pointing at the pinned weight file."""
    out = load_config(LEGACY_CFG)
    out["optim.celo2"]["theta"] = THETA_FILE
    return out


@pytest.fixture
def tmp_cfg(tmp_path):
    """Factory: ``tmp_cfg({section: {key: value}})`` writes an edited copy of ``config.cfg``."""

    def make(edits: dict[str, dict[str, str]]) -> Path:
        parser = configparser.ConfigParser(inline_comment_prefixes=(";",), interpolation=None)
        parser.optionxform = str
        parser.read(LEGACY_CFG, encoding="utf-8")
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
    boxes = {
        i: [{"box_id": f"{i}_b00", "xmin": 10 + 8 * k, "ymin": 20, "xmax": 30 + 8 * k, "ymax": 44}]
        for k, i in enumerate(ids[:4])
    }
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
            boxes[image_id] = (
                []
                if k == n - 1
                else [{"box_id": f"{image_id}_b00", "xmin": 20 + 4 * k, "ymin": 30, "xmax": 44 + 4 * k, "ymax": 60}]
            )
    (out / "index.json").write_text(json.dumps(index))
    (out / "boxes.json").write_text(json.dumps(boxes))
    return out


TINY_EDITS = {
    "run": {"backup_dir": ""},  # tests must never write to the real backup disk
    "model": {"pretrained": "false"},
    "data": {"crop": "64"},
    "train": {"batch_size": "2", "eval_batch_size": "4", "epochs": "2"},
    "optim.celo2": {"theta": str(THETA_FILE)},
}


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


# ------------------------------------------------------------------------------------- tiny COCO pipeline


@pytest.fixture(scope="session")
def tiny_coco(tmp_path_factory):
    """The synthetic COCO of ``tests/fixtures/tiny_coco.py`` (session-wide; never modify it)."""
    from fixtures.tiny_coco import make_tiny_coco

    return make_tiny_coco(tmp_path_factory.mktemp("tiny_coco"))


@pytest.fixture(scope="session")
def tiny_dataset(tiny_coco, tmp_path_factory):
    """``(manifest, manifest_sha, manifest_path, indexes, images_dir)`` over the tiny COCO (pool 48, 5 folds)."""
    from fixtures.tiny_coco import build_tiny_manifest

    from segstudy.data.manifest import write_manifest

    root = tmp_path_factory.mktemp("tiny_dataset")
    images_dir = root / "images"
    manifest, indexes = build_tiny_manifest(tiny_coco, images_dir)
    path = root / "coco_person_v1.json"
    write_manifest(path, manifest)
    return manifest, sha256_file(path), path, indexes, images_dir


@pytest.fixture(scope="session")
def tiny_manifest(tiny_dataset):
    return tiny_dataset[0]


@pytest.fixture(scope="session")
def tiny_cache(tiny_dataset, tmp_path_factory):
    """The 64-px cache of ``tiny_manifest`` (session-wide)."""
    from segstudy.data.cache import Cache, build_cache

    manifest, sha, _, indexes, images_dir = tiny_dataset
    out = build_cache(manifest, sha, indexes, images_dir, tmp_path_factory.mktemp("tiny_cache"), 64)
    return Cache.open(out, sha)


# ------------------------------------------------------------------------------------------- MLflow


@pytest.fixture(scope="session")
def tracker(tmp_path_factory):
    """A Tracker on a session-wide local SQLite store (tests use their own experiment names)."""
    from segstudy.tracking import Tracker

    root = tmp_path_factory.mktemp("mlflow")
    return Tracker(f"sqlite:///{root}/mlflow.db", allow_local=True, artifact_root=root / "artifacts")


@pytest.fixture
def experiment(request):
    """A fresh experiment name per test."""
    return f"exp-{request.node.name}"[:200]

"""Shared fixtures: the study config and tiny CPU-friendly copies, the pinned Celo2 weights, a synthetic COCO
pipeline (manifest and cache) and a local MLflow store."""

import configparser
import os
from pathlib import Path

# The test process takes GPU memory as it needs it instead of reserving 75% of the card up front, so
# tests that start their own JAX process (test_env's allocation check) find the memory free.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import pytest

from segstudy.config import load_config
from segstudy.hashing import sha256_file
from segstudy.weights import QUANT_AMP_THETA_FILE, QUANT_THETA_FILE

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "configs" / "coco_person.cfg"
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

# ELO-Celo2's meta-trained MLP (2.6 KB, PyTorch names), pinned like Celo2's (D40).
ELO_THETA_REPO, ELO_THETA_REVISION = "DiamondXL/elo-celo2", "3bb134297a0d48ef0c31546219cf1beff50b9866"
ELO_THETA_SHA256 = "e2d9b3ed9a7454247aaeabe927ae4414904900baf44713a6ee8c6b730399f2cd"


def _elo_theta_path() -> Path:
    """The pinned ELO-Celo2 ``model.safetensors``, from the Hugging Face cache or downloaded once."""
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(ELO_THETA_REPO, "model.safetensors", revision=ELO_THETA_REVISION))
    except Exception:  # offline: tests that need the file fail on the hash check, the rest still run
        return REPO / "weights" / "elo_celo2" / "model.safetensors"


ELO_THETA_FILE = _elo_theta_path()

if os.environ.get("SEGSTUDY_REQUIRE_GPU") == "1":  # the PC's required checks run with the study's XLA flags
    from segstudy.config import apply_xla_flags

    apply_xla_flags(load_config(CFG))


def skip_or_fail(reason: str, required_env: str) -> None:
    """Skip a check that cannot run here, unless ``required_env=1`` says it must run here: then fail."""
    if os.environ.get(required_env) == "1":
        pytest.fail(f"{reason} ({required_env}=1: this check is required on this machine)")
    pytest.skip(reason)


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
        clip_norm=o.get("clip_norm"),
        bias_correction=o.get("bias_correction"),
        theta_file={
            "elo_celo2": ELO_THETA_FILE,
            "quant_elo_celo2": QUANT_THETA_FILE,
            "quant_amp_elo_celo2": QUANT_AMP_THETA_FILE,
        }.get(arm, THETA_FILE),
        theta_sha256=o.get("theta_sha256"),
    )


@pytest.fixture
def cfg():
    """The shipped ``configs/coco_person.cfg``, parsed."""
    return load_config(CFG)


@pytest.fixture
def tmp_cfg(tmp_path):
    """Factory: ``tmp_cfg({section: {key: value}})`` writes an edited copy to ``tmp_path/configs/`` (so the
    repository root it resolves paths against is ``tmp_path``)."""

    def make(edits: dict[str, dict[str, str]]) -> Path:
        parser = configparser.ConfigParser(inline_comment_prefixes=(";",), interpolation=None)
        parser.optionxform = str  # type: ignore[assignment,method-assign]
        parser.read(CFG, encoding="utf-8")
        for section, values in edits.items():
            if not parser.has_section(section):
                parser.add_section(section)
            for key, value in values.items():
                parser.set(section, key, value)
        path = tmp_path / "configs" / "coco_person.cfg"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            parser.write(f)
        return path

    return make


# A CPU-sized study: random encoder, 64-px images, 6 steps with a validation every 2.
TINY_EDITS = {
    "model": {"pretrained": "false"},
    "data": {"image_size": "64"},
    "train": {"max_steps": "6", "eval_every": "2", "batch_size": "2", "eval_batch_size": "4"},
    "screen": {"lrs": "1e-3, 3e-3", "max_extensions": "0"},
}


@pytest.fixture
def tiny_cfg(tmp_cfg):
    return load_config(tmp_cfg(TINY_EDITS))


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


# ------------------------------------------------------------------------------------------- git


def _git(cwd, *args):
    import subprocess

    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo_env(tmp_path):
    """A bare ``origin`` and a clone with one pushed commit holding the study config, tagged ``protocol-v1``."""
    import shutil

    remote, clone = tmp_path / "origin.git", tmp_path / "clone"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    _git(tmp_path, "clone", "-q", str(remote), str(clone))
    for k, v in (
        ("user.email", "test@example.com"),
        ("user.name", "test"),
        ("commit.gpgsign", "false"),
        ("tag.gpgsign", "false"),
    ):
        _git(clone, "config", k, v)
    (clone / "configs").mkdir()
    shutil.copy(CFG, clone / "configs" / "coco_person.cfg")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", "protocol")
    _git(clone, "tag", "-a", "protocol-v1", "-m", "freeze")
    _git(clone, "push", "-q", "origin", "main", "protocol-v1")

    class Env:
        pass

    env = Env()
    env.remote, env.clone, env.tagged_commit = remote, clone, _git(clone, "rev-parse", "HEAD")
    env.git = lambda *args: _git(clone, *args)
    return env

"""Read the study config (``configs/coco_person.cfg``): typed values, strict keys, loud errors (spec §10).

Every key is declared in :data:`SCHEMA`. An unknown section or key, a missing key or a value of the wrong
type raises :class:`ConfigError` naming it as ``section.key``. List keys take a comma-separated list. Path keys
resolve against the repository root (the config's folder is ``configs/``), never the working directory.

**Run identity.** :func:`run_identity` is the part of the config that defines one training run of an arm:
everything except the screen grid, the keys that only shape the manifest (their effect is pinned by the
manifest's SHA-256), the manifest's path, and the other arms' settings. :func:`config_sha256` fingerprints
it; every MLflow run records it, and a resume refuses a different one.

Machine paths (where data, weights and MLflow live) are not in the config: see :func:`machine_paths`.
"""

from __future__ import annotations

import configparser
import hashlib
import json
import os
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# elo_celo2 was added after the primary result (D39); quant_elo_celo2 after that one (D43);
# quant_amp_elo_celo2 after the four had been scored on the test set (D54).
ARMS = ("celo2", "adamw", "elo_celo2", "quant_elo_celo2", "quant_amp_elo_celo2")
MATMUL_PRECISIONS = ("default", "high", "highest")

# Value kinds: a Python type, "path", "optional_str", or ("list", item_type).
SCHEMA: dict[str, dict[str, Any]] = {
    "study": {"dataset": str, "experiment": str, "manifest": "path"},
    "data": {
        "image_size": int,
        "pool_size": int,
        "pool_seed": int,
        "n_folds": int,
        "phash_max_distance": int,
        "feature_min_cosine": float,
        "flickr_max_id_gap": int,
        "flickr_min_cosine": float,
    },
    "model": {"encoder_repo": str, "encoder_revision": str, "encoder_sha256": "optional_str", "pretrained": bool},
    "train": {
        "max_steps": int,
        "eval_every": int,
        "batch_size": int,
        "eval_batch_size": int,
        "warmup_frac": float,
        "threshold": float,
        "matmul_precision": str,
        "deterministic": bool,
    },
    "loss": {"bce_weight": float, "dice_weight": float},
    "screen": {"lrs": ("list", float), "max_extensions": int},
    "optim.celo2": {"weight_decay": float, "mult_1d": float, "theta_sha256": str},
    "optim.adamw": {"weight_decay": float},
    "optim.elo_celo2": {
        "weight_decay": float,
        "mult_1d": float,
        "clip_norm": float,
        "bias_correction": bool,
        "theta_sha256": str,
    },
    "optim.quant_elo_celo2": {  # ELO-Celo2's settings; only the network and its weights differ (D43)
        "weight_decay": float,
        "mult_1d": float,
        "clip_norm": float,
        "bias_correction": bool,
        "theta_sha256": str,
    },
    "optim.quant_amp_elo_celo2": {  # ELO-Celo2's settings again; another quantum layer and its weights (D54)
        "weight_decay": float,
        "mult_1d": float,
        "clip_norm": float,
        "bias_correction": bool,
        "theta_sha256": str,
    },
}
# Keys that only shape the manifest (their effect is pinned by its SHA-256) or name a file: not run identity.
NOT_IDENTITY = {
    "study.manifest",
    "data.pool_size",
    "data.pool_seed",
    "data.n_folds",
    "data.phash_max_distance",
    "data.feature_min_cosine",
    "data.flickr_max_id_gap",
    "data.flickr_min_cosine",
}


class ConfigError(Exception):
    """The configuration file is invalid; the message names the offending ``section.key``."""


def _scalar(raw: str, kind: Any, where: str) -> Any:
    try:
        if kind is bool:
            lowered = raw.lower()
            if lowered not in ("true", "false"):
                raise ValueError(raw)
            return lowered == "true"
        return kind(raw)
    except ValueError:
        raise ConfigError(f"{where}: {raw!r} is not a valid {kind.__name__}") from None


def _value(raw: str, kind: Any, where: str, root: Path) -> Any:
    raw = raw.strip()
    if kind == "optional_str":
        return raw or None
    if raw == "":
        raise ConfigError(f"{where}: empty value")
    if kind == "path":
        return (root / Path(raw).expanduser()).resolve()
    if isinstance(kind, tuple):
        items = [item.strip() for item in raw.split(",")]
        if any(not item for item in items):
            raise ConfigError(f"{where}: empty item in list {raw!r}")
        return [_scalar(item, kind[1], where) for item in items]
    return _scalar(raw, kind, where)


class _CaseSensitiveParser(configparser.ConfigParser):
    """A ConfigParser that keeps keys as written (the default lower-cases them)."""

    def optionxform(self, optionstr: str) -> str:
        return optionstr


def load_config(path: Path) -> dict[str, dict[str, Any]]:
    """Parse and validate ``path`` (see the module docstring); relative paths resolve against ``path``'s
    grandparent, the repository root."""
    path = Path(path).resolve()
    parser = _CaseSensitiveParser(inline_comment_prefixes=(";",), interpolation=None)
    if not parser.read(path, encoding="utf-8"):
        raise ConfigError(f"{path}: cannot read")
    root = path.parent.parent
    out: dict[str, dict[str, Any]] = {}
    for section in parser.sections():
        if section not in SCHEMA:
            raise ConfigError(f"unknown section [{section}]")
        keys = SCHEMA[section]
        for key in parser[section]:
            if key not in keys:
                raise ConfigError(f"unknown key {section}.{key}")
        missing = [key for key in keys if key not in parser[section]]
        if missing:
            raise ConfigError(f"missing key(s) {', '.join(f'{section}.{k}' for k in missing)}")
        out[section] = {key: _value(parser[section][key], kind, f"{section}.{key}", root) for key, kind in keys.items()}
    for section in SCHEMA:
        if section not in out:
            raise ConfigError(f"missing section [{section}]")
    t = out["train"]
    if t["matmul_precision"] not in MATMUL_PRECISIONS:
        raise ConfigError(f"train.matmul_precision: must be one of {', '.join(MATMUL_PRECISIONS)}")
    if t["max_steps"] % t["eval_every"]:
        raise ConfigError("train.eval_every must divide train.max_steps (the last step is always validated)")
    if out["data"]["image_size"] % 32:
        raise ConfigError("data.image_size must be a multiple of 32 (the UNet downsamples five times)")
    return out


def run_identity(cfg: Mapping[str, Mapping[str, Any]], arm: str) -> dict[str, dict[str, Any]]:
    """The config values that define one training run of ``arm`` (see the module docstring)."""
    other = {f"optim.{a}" for a in ARMS if a != arm}
    return {
        section: {k: v for k, v in values.items() if f"{section}.{k}" not in NOT_IDENTITY}
        for section, values in cfg.items()
        if section not in other and section != "screen"
    }


def config_sha256(cfg: Mapping[str, Mapping[str, Any]], arm: str) -> str:
    """SHA-256 of :func:`run_identity` as canonical JSON."""
    blob = json.dumps(run_identity(cfg, arm), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


DETERMINISTIC_FLAG = "--xla_gpu_deterministic_ops=true"
# Under WSL2, XLA's default device allocator (CUDA virtual memory management) cannot hand out one block
# of 4 GiB or more, however much memory is free (jax 0.12.0.1, RTX 5070: 3.99 GiB works, 4.00 GiB fails,
# while plain cuMemAlloc and cuMemCreate give 8 GiB). The train step needs one ~4.1 GiB block. Turning
# VMM off changes where memory comes from, not what is computed.
WSL_VMM_FLAG = "--xla_gpu_experimental_vmm_disabled=true"


def _on_wsl() -> bool:
    return "microsoft" in platform.uname().release.lower()


def apply_xla_flags(cfg: dict[str, dict[str, Any]]) -> None:
    """Add XLA's deterministic-ops flag to ``XLA_FLAGS`` when ``train.deterministic`` is set, and
    :data:`WSL_VMM_FLAG` under WSL2.

    Call it before the first JAX computation: XLA reads ``XLA_FLAGS`` when its backend starts, which
    happens at the first computation, not at ``import jax`` (verified on jax 0.12.0.1).
    """
    flags = os.environ.get("XLA_FLAGS", "").split()
    wanted = ([DETERMINISTIC_FLAG] if cfg["train"]["deterministic"] else []) + ([WSL_VMM_FLAG] if _on_wsl() else [])
    flags += [f for f in wanted if f not in flags]
    if flags:
        os.environ["XLA_FLAGS"] = " ".join(flags)


def config_diff(a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Sorted ``section.key`` names whose values differ between two parsed configs."""
    keys = {(s, k) for cfg in (a, b) for s, section in cfg.items() for k in section}
    return sorted(f"{s}.{k}" for s, k in keys if a.get(s, {}).get(k) != b.get(s, {}).get(k))


def run_diff(a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]], arm: str) -> list[str]:
    """:func:`config_diff` restricted to :func:`run_identity` for ``arm``."""
    return config_diff(run_identity(a, arm), run_identity(b, arm))


# ------------------------------------------------------------------------------------------- machine paths


@dataclass(frozen=True)
class MachinePaths:
    """Where things live on this machine. Set only by environment variables, never by the study config, and
    never part of a run's identity: a path says where something is, its hash says what it is.

    ``SEGSTUDY_HOME`` (default ``~/segstudy``), ``SEGSTUDY_TRACKING_URI`` (no default: the MLflow server),
    ``SEGSTUDY_BACKUP_DIR`` (default ``/mnt/d/segstudy-backup``, i.e. ``D:\\segstudy-backup`` from WSL2).
    """

    home: Path
    tracking_uri: str | None
    backup_dir: Path

    @property
    def weights_dir(self) -> Path:
        return self.home / "weights"

    @property
    def data_dir(self) -> Path:
        return self.home / "data" / "coco"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def annotations_dir(self) -> Path:
        return self.data_dir / "annotations"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    @property
    def mlflow_dir(self) -> Path:
        return self.home / "mlflow"

    @property
    def repo_dir(self) -> Path:
        return self.home / "repo"

    @property
    def worktrees_dir(self) -> Path:
        return self.home / "worktrees"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"


def machine_paths(environ: Mapping[str, str] | None = None) -> MachinePaths:
    """This machine's :class:`MachinePaths`, from ``environ`` (default: ``os.environ``)."""
    env = os.environ if environ is None else environ
    return MachinePaths(
        home=Path(env.get("SEGSTUDY_HOME") or "~/segstudy").expanduser(),
        tracking_uri=env.get("SEGSTUDY_TRACKING_URI") or None,
        backup_dir=Path(env.get("SEGSTUDY_BACKUP_DIR") or "/mnt/d/segstudy-backup").expanduser(),
    )

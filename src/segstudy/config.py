"""Read ``config.cfg``: typed values, comma lists and loud errors (spec §5).

Every key the study uses is declared in :data:`SCHEMA`. An unknown section or key, a missing key or a
value of the wrong type raises :class:`ConfigError` naming it as ``section.key``. List-typed keys accept
one value or a comma-separated list and always return a list, so a single value means one run and a
list means a sweep. Path keys resolve against the config file's folder, never the working directory,
so a run started from WSL or by the sweep reads the same files. An ``optional_path`` key may be blank or
absent, which gives ``None``: run folders written before ``run.backup_dir`` existed have to stay readable.
"""

from __future__ import annotations

import configparser
import os
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ARMS = ("celo2", "adamw")
MATMUL_PRECISIONS = ("default", "high", "highest")

# Value kinds: a Python type, "path", "optional_path", "optional_str", or ("list", item_type).
SCHEMA: dict[str, dict[str, Any]] = {
    "run": {
        "arms": ("list", str),
        "seeds": ("list", int),
        "runs_dir": "path",
        "results_dir": "path",
        "backup_dir": "optional_path",
    },
    "data": {"dir": "path", "crop": int, "lesion_crop_prob": float},
    "model": {"encoder_repo": str, "encoder_revision": str, "encoder_sha256": "optional_str", "pretrained": bool},
    "train": {
        "epochs": int,
        "batch_size": int,
        "eval_batch_size": int,
        "warmup_frac": float,
        "threshold": float,
        "matmul_precision": str,
        "deterministic": bool,
    },
    "loss": {"bce_weight": float, "dice_weight": float},
    "optim.celo2": {
        "lr": ("list", float),
        "weight_decay": float,
        "mult_1d": float,
        "theta": "path",
        "theta_sha256": str,
    },
    "optim.adamw": {"lr": ("list", float), "weight_decay": float},
}
OPTIONAL_SECTIONS = {f"optim.{arm}" for arm in ARMS}


class ConfigError(Exception):
    """The configuration file is invalid; the message names the offending ``section.key``."""


@dataclass(frozen=True)
class RunSpec:
    """One training run: an optimizer arm, a learning rate and a seed."""

    arm: str
    lr: float
    seed: int

    @property
    def name(self) -> str:
        """Run folder name inside ``runs/<arm>/``."""
        return f"lr{self.lr:g}_seed{self.seed}"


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


def _value(raw: str, kind: Any, where: str, base: Path) -> Any:
    raw = raw.strip()
    if kind == "optional_str":
        return raw or None
    if kind == "optional_path":
        return (base / Path(raw).expanduser()).resolve() if raw else None
    if raw == "":
        raise ConfigError(f"{where}: empty value")
    if kind == "path":
        return (base / Path(raw).expanduser()).resolve()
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
    """Parse and validate ``path``; see the module docstring for the rules."""
    path = Path(path).resolve()
    parser = _CaseSensitiveParser(inline_comment_prefixes=(";",), interpolation=None)
    if not parser.read(path, encoding="utf-8"):
        raise ConfigError(f"{path}: cannot read")
    out: dict[str, dict[str, Any]] = {}
    for section in parser.sections():
        if section not in SCHEMA:
            raise ConfigError(f"unknown section [{section}]")
        keys = SCHEMA[section]
        for key in parser[section]:
            if key not in keys:
                raise ConfigError(f"unknown key {section}.{key}")
        missing = [key for key, kind in keys.items() if key not in parser[section] and kind != "optional_path"]
        if missing:
            raise ConfigError(f"missing key(s) {', '.join(f'{section}.{k}' for k in missing)}")
        out[section] = {
            key: _value(parser[section].get(key, ""), kind, f"{section}.{key}", path.parent)
            for key, kind in keys.items()
        }
    for section in SCHEMA.keys() - OPTIONAL_SECTIONS:
        if section not in out:
            raise ConfigError(f"missing section [{section}]")
    for arm in out["run"]["arms"]:
        if arm not in ARMS:
            raise ConfigError(f"run.arms: unknown arm {arm!r} (known: {', '.join(ARMS)})")
        if f"optim.{arm}" not in out:
            raise ConfigError(f"run.arms lists {arm!r} but [optim.{arm}] is missing")
    if out["train"]["matmul_precision"] not in MATMUL_PRECISIONS:
        raise ConfigError(f"train.matmul_precision: must be one of {', '.join(MATMUL_PRECISIONS)}")
    return out


def expand_runs(cfg: dict[str, dict[str, Any]]) -> list[RunSpec]:
    """Every run the config asks for: arms in config order, then that arm's ``lr`` list, then ``seeds``."""
    return [
        RunSpec(arm, lr, seed)
        for arm in cfg["run"]["arms"]
        for lr in cfg[f"optim.{arm}"]["lr"]
        for seed in cfg["run"]["seeds"]
    ]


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


def config_diff(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]) -> list[str]:
    """Sorted ``section.key`` names whose values differ between two parsed configs."""
    keys = {(s, k) for cfg in (a, b) for s, section in cfg.items() for k in section}
    return sorted(f"{s}.{k}" for s, k in keys if a.get(s, {}).get(k) != b.get(s, {}).get(k))


def run_diff(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]], arm: str) -> list[str]:
    """:func:`config_diff` restricted to the keys that define one run of ``arm``.

    Left out: the sweep lists (``run.arms``, ``run.seeds``, the arm's own ``lr`` list — the run's lr and
    seed are in its folder name), the other arms' sections, and every path: a path says where something
    is, which may change (e.g. on WSL); *what* it is, is checked by hash.
    """
    ignored = {"run.arms", "run.seeds", f"optim.{arm}.lr"}
    ignored |= {
        f"{s}.{k}" for s, keys in SCHEMA.items() for k, kind in keys.items() if kind in ("path", "optional_path")
    }
    return [
        k
        for k in config_diff(a, b)
        if k not in ignored and not (k.startswith("optim.") and not k.startswith(f"optim.{arm}."))
    ]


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

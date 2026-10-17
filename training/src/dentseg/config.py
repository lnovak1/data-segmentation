"""Run configuration: a base YAML, one optimizer YAML, and command-line overrides.

``load_config(base, optim, ["train.epochs=3", "optim.lr=1e-3"])`` deep-merges the files (the
optimizer file goes under the key ``"optim"``) and applies ``a.b=value`` overrides, parsing
each value with ``yaml.safe_load`` so numbers, booleans and ``null`` get their proper types.
The merged dictionary is saved verbatim in every run folder (``config.yaml``).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Sequence

import yaml


def _deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(base: Path, optim: Path, overrides: Sequence[str] = ()) -> dict:
    """Merge ``base`` and ``optim`` (under ``"optim"``) and apply ``key.path=value`` overrides."""
    cfg = _deep_merge(yaml.safe_load(Path(base).read_text()) or {},
                      {"optim": yaml.safe_load(Path(optim).read_text()) or {}})
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not key=value")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return cfg

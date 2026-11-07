"""Test helper: write Flax UNet variables back out under smp's full state-dict names (OIHW kernels)."""

import re

import numpy as np
from flax import traverse_util

LEAF = {"kernel": "weight", "scale": "weight", "bias": "bias", "mean": "running_mean", "var": "running_var"}


def _module_parts(path: tuple[str, ...]) -> list[str]:
    parts = []
    for key in path:
        if m := re.fullmatch(r"(layer\d|blocks)_(\d+)", key):
            parts += [m.group(1), m.group(2)]
        elif key in ("downsample_conv", "downsample_bn"):
            parts += ["downsample", "0" if key.endswith("conv") else "1"]
        elif path[0] in ("decoder", "segmentation_head") and key in ("conv", "bn"):
            parts.append("0" if key == "conv" else "1")
        else:
            parts.append(key)
    return parts


def to_smp_names(variables: dict) -> dict[str, np.ndarray]:
    out = {}
    for collection in ("params", "batch_stats"):
        for path, value in traverse_util.flatten_dict(variables[collection]).items():
            arr = np.asarray(value)
            if path[-1] == "kernel":
                arr = arr.transpose(3, 2, 0, 1)  # HWIO -> OIHW
            out[".".join([*_module_parts(path[:-1]), LEAF[path[-1]]])] = arr
    return out

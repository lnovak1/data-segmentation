"""Build a gate from its configuration block, frozen, with the hash of the file it came from.

Gate blocks live under ``optim.gate`` in ``configs/optim/celo2_*.yaml``::

    {kind: quantum, n_qubits: 2, n_layers: 2, weights: gates/celo2_q2/phi.pt}
    {kind: mlp, weights: gates/celo2_mlp/phi.pt}
    {kind: fourier, coefficients: results/quantum_hw/celo2_q2/fourier_hw.json}
    {kind: identity}

Every problem — a missing file, weights for a different number of qubits, a SHA-256 that
does not match an optional ``sha256`` key — raises :class:`GateLoadError` naming the file,
**when the optimizer is built**, i.e. before the first training step rather than hours into
a run. Loaded gates are frozen (``requires_grad=False``): in the study they are fixed
functions, like Celo2's own weights. ``weights: null`` gives a freshly initialised,
trainable gate — only gate pre-training uses that.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from dentseg.gates.base import Gate, IdentityGate
from dentseg.gates.classical import MLPGate
from dentseg.gates.quantum.circuit import QuantumGate
from dentseg.gates.quantum.fourier import FourierGate, load_coefficients


class GateLoadError(RuntimeError):
    """The gate configuration or its file is unusable."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checked_file(path_value, expected_sha: str | None) -> tuple[Path, str]:
    path = Path(path_value)
    if not path.is_file():
        raise GateLoadError(f"gate file not found: {path}")
    digest = _sha256(path)
    if expected_sha and digest != expected_sha:
        raise GateLoadError(f"gate file {path}: sha256 {digest} != expected {expected_sha}")
    return path, digest


def build_gate(gate_cfg: dict) -> Gate:
    """Instantiate (and, if a file is given, load and freeze) the gate described by ``gate_cfg``."""
    kind = gate_cfg.get("kind")
    sha = None
    if kind == "quantum":
        gate: Gate = QuantumGate(int(gate_cfg["n_qubits"]), int(gate_cfg.get("n_layers", 2)),
                                 seed=int(gate_cfg.get("seed", 0)))
    elif kind == "mlp":
        gate = MLPGate(seed=int(gate_cfg.get("seed", 0)))
    elif kind == "fourier":
        path, sha = _checked_file(gate_cfg["coefficients"], gate_cfg.get("sha256"))
        try:
            coefficients, _ = load_coefficients(path)
            gate = FourierGate(coefficients)
        except (ValueError, KeyError) as exc:
            raise GateLoadError(f"bad coefficient file {path}: {exc}") from exc
    elif kind == "identity":
        gate = IdentityGate(int(gate_cfg.get("n_inputs", 2)))
    else:
        raise GateLoadError(f"unknown gate kind {kind!r}")

    weights = gate_cfg.get("weights")
    if kind in ("quantum", "mlp") and weights is not None:
        path, sha = _checked_file(weights, gate_cfg.get("sha256"))
        try:
            gate.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        except (RuntimeError, KeyError) as exc:
            raise GateLoadError(f"gate weights {path} do not fit {gate_cfg}: {exc}") from exc
    if sha is not None:
        gate.requires_grad_(False)
    gate.kind = kind
    gate.sha256 = sha
    return gate

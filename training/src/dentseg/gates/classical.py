"""The classical control gate (spec 2026-10-17 §4.5).

Research question RQ3 asks whether a gain comes from the *quantum circuit* or would come
from any small learned gate. The control is a tiny MLP with the same inputs as the 2-qubit
gate (the angles of u and g) and about the same number of parameters:

    Linear(2, 2) → tanh → Linear(2, 1) → tanh        2·2 + 2 + 2·1 + 1 = 9 parameters

(the 2-qubit circuit has 8). Its output is in [−1, 1] like ⟨Z_0⟩, and it goes through the
same s = 1 + z mapping, RMS restore and pre-training as the quantum gates.
"""
from __future__ import annotations

import torch

from dentseg.gates.base import Gate


class MLPGate(Gate):
    """``tanh(W₂ · tanh(W₁ · a + b₁) + b₂)`` with PyTorch's default init under a fixed seed."""

    def __init__(self, n_inputs: int = 2, hidden: int = 2, seed: int = 0) -> None:
        super().__init__()
        self.n_inputs = n_inputs
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net = torch.nn.Sequential(torch.nn.Linear(n_inputs, hidden), torch.nn.Tanh(),
                                           torch.nn.Linear(hidden, 1), torch.nn.Tanh())

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        return self.net(angles.to(self.net[0].weight.dtype)).squeeze(-1)

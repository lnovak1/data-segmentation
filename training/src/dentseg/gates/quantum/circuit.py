"""The quantum gate: a 2- or 3-qubit variational circuit applied to every update element.

Ansatz (hardware-efficient, Kandala et al., Nature 2017, with one round of angle encoding;
spec 2026-10-17 §4.3)::

    |0…0⟩ ─ RY(a_k) on every qubit k                                    encoding
          ─ repeat n_layers = 2 times:
                RY(φ[l,k,0]) · RZ(φ[l,k,1]) on every qubit k            trainable rotations
                CNOT(k+1 → k) for k = n−2 … 0                            entangling chain
          ─ measure z = ⟨Z_0⟩ ∈ [−1, 1]

Parameters: 2 layers × 2 angles × n qubits = **8** (n = 2) or **12** (n = 3), initialised
N(0, 0.1²) from a seeded generator.

**Why the CNOTs point toward qubit 0.** The readout is Z on qubit 0, and a CNOT whose
*control* is qubit 0 commutes with Z_0. With the "natural" chain CNOT(0→1) then CNOT(1→2),
working backwards from the measurement, the operator on qubit 0 can only ever spread to
qubit 1 — never to qubit 2 — so the third input (momentum) would have **no effect at all**
(we measured ∂z/∂a₂ ≈ 3·10⁻⁸). With the chain pointing toward qubit 0, CNOT(2→1) then
CNOT(1→0), every input influences z; a test checks ∂z/∂a_k ≠ 0 for every k. Both are a
linear chain, which maps onto IBM's heavy-hex and square-lattice chips without SWAP gates.

**What the circuit computes.** Each input is encoded by exactly one RY, so z is a
trigonometric polynomial with frequencies {−1, 0, 1} per input: at most 3ⁿ real
coefficients (Schuld, Sweke & Meyer, Phys. Rev. A 103, 032430, 2021). The circuit is thus a
*constrained* parameterisation of that function family — see
:mod:`dentseg.gates.quantum.fourier`.

**Simulation.** Exact, with :mod:`dentseg.gates.quantum.statevector`, in chunks of
``chunk_size`` elements to bound memory. Apple's MPS backend lacks some complex kernels, so
MPS inputs are evaluated on the CPU and the result is moved back.
"""
from __future__ import annotations

import torch

from dentseg.gates.base import Gate
from dentseg.gates.quantum.statevector import apply_cnot, apply_rz, apply_ry, expect_z, zero_state


class QuantumGate(Gate):
    """``z = ⟨Z_0⟩`` of the ansatz above, for every row of input angles."""

    def __init__(self, n_qubits: int, n_layers: int = 2, seed: int = 0, chunk_size: int = 2 ** 20) -> None:
        super().__init__()
        if n_qubits < 1:
            raise ValueError("n_qubits must be ≥ 1")
        self.n_qubits = self.n_inputs = n_qubits
        self.n_layers = n_layers
        self.chunk_size = chunk_size
        g = torch.Generator().manual_seed(seed)
        self.phi = torch.nn.Parameter(torch.randn(n_layers, n_qubits, 2, generator=g) * 0.1)

    def _circuit(self, angles: torch.Tensor) -> torch.Tensor:
        n = self.n_qubits
        cdtype = torch.complex128 if angles.dtype == torch.float64 else torch.complex64
        phi = self.phi.to(device=angles.device, dtype=angles.dtype)
        psi = zero_state(angles.shape[0], n, dtype=cdtype, device=angles.device)
        for k in range(n):
            psi = apply_ry(psi, k, angles[:, k], n)
        for layer in range(self.n_layers):
            for k in range(n):
                psi = apply_ry(psi, k, phi[layer, k, 0], n)
                psi = apply_rz(psi, k, phi[layer, k, 1], n)
            for k in range(n - 2, -1, -1):
                psi = apply_cnot(psi, k + 1, k, n)
        return expect_z(psi, 0, n)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        device = angles.device
        if device.type == "mps":
            angles = angles.cpu()
        z = torch.cat([self._circuit(chunk) for chunk in angles.split(self.chunk_size)]) if angles.shape[0] else \
            angles.new_zeros(0)
        return z.to(device)

"""Gates: small frozen functions that re-weight Celo2's update element by element.

A gate maps per-element *angles* (built from Celo2's update u, the gradient g and the
momentum m, see :mod:`dentseg.gates.features`) to z ∈ [−1, 1]; ``GatedCelo2`` multiplies the
update by s = 1 + z and restores its RMS (spec 2026-10-17 §4.1). Three kinds:

* :class:`~dentseg.gates.quantum.circuit.QuantumGate` — a 2- or 3-qubit variational circuit,
  simulated exactly by :mod:`dentseg.gates.quantum.statevector`;
* :class:`~dentseg.gates.classical.MLPGate` — the parameter-matched classical control;
* :class:`~dentseg.gates.quantum.fourier.FourierGate` — the circuit's exact trigonometric
  form, with coefficients fitted from a simulator or **measured on IBM quantum hardware**.
"""

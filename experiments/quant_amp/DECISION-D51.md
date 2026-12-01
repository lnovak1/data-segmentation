## D51 · An exploratory test, kept apart from the study: amplitude loading run by PennyLane (2026-12-01)

- **Decision:** a separate test, Quant-Amp-ELO-Celo2, of a different quantum layer in ELO-Celo2's update
  network. The eight inputs of the second hidden layer are loaded at once as the amplitudes of four qubits
  (`[h0 … h7, 1, 0 × 7]`, normalised; the constant keeps the size of h and makes h = 0 a valid state), followed
  by a Hadamard on each qubit, one R_Y per qubit (4 trainable values) and the ring of CNOTs; read-out as in
  Quant-ELO-Celo2 (⟨Z⟩ × 4, ⟨ZZ⟩ × 4). The circuit is defined and executed by PennyLane 0.45.1
  (`default.qubit`, JAX interface, back-propagation), not by a simulator written for the study, and is checked
  against explicit 16 × 16 matrices. One meta-training run with the ELO authors' code at the pinned f6744c9 and
  Quant-ELO-Celo2's command (only the optimizer class changes), then the evaluation on the four meta-training
  tasks. The work stops there and the results go to the author.
- **Why:** the author's hypothesis that the inputs should enter the circuit at once by amplitude, with a
  Hadamard and a single layer of rotations; and the author's requirement that the circuit be run by PennyLane.
- **Kept apart:** everything is in `experiments/quant_amp/` on branch `exp/quant-amp-pennylane`, with its own
  Python environment (JAX 0.9, as the meta-training environment) and, on the PC, its own home
  (`~/segstudy/metatrain-amp/`). `src/quantlo/`, `metatrain/`, the study's environment, the four arms, the report
  and the article are not changed. The article does not mention this test.
- **Same pinned ELO code as Quant-ELO-Celo2:** the run uses f6744c9, without the PES fix of 5af631c (D50), so
  that the two quantum layers are meta-trained by the same code.
- **Alternatives:** a new mode inside `src/quantlo/` (edits the files that produced the fourth arm); the study's
  own JAX simulator with PennyLane only in tests, as for Quant-ELO-Celo2 (rejected by the author).
- **Limits, to be stated with the result:** 4 trainable values in the circuit against 72 in the layer it
  replaces (the network has 279 values, not 347), so the comparison is not matched in parameters; with the
  loading fixed, the outputs are a fixed quadratic function of the normalised input turned by four angles; one
  meta-training run, evaluated on the tasks it was trained on; simulation only (loading 16 amplitudes on
  hardware needs a state-preparation circuit of its own).
- **Evidence:** `docs/superpowers/specs/2026-12-01-quant-amp-pennylane-design.md`,
  `docs/superpowers/plans/2026-12-01-quant-amp-pennylane.md`, `experiments/quant_amp/` (README, tests, records).
- **Article:** none.

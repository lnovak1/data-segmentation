# Fact-check: IBM QPU run of the quantum gating circuit, plus hypergradient and learned-optimizer citations
Checked 2026-10-17. Each claim is tagged **VERIFIED** with the URL I read, or **UNVERIFIED**. **[Inference]** marks my own reasoning or arithmetic. It rests on verified facts but is not a quoted claim.

---

## 0. Things that change the plan (read first)

1. **The EstimatorV2 and SamplerV2 classes are DEPRECATED as of qiskit-ibm-runtime 0.50.0 (2026-09-24).** Their replacements are the new *client-side* primitives `qiskit_ibm_runtime.executor_estimator.Estimator` and `qiskit_ibm_runtime.executor_sampler.Sampler`. They run on the new `Executor`. They keep the same PUB API, and in most cases the only change is the import. The paper should say "Qiskit Runtime Estimator primitive (V2 interface, client-side implementation, qiskit-ibm-runtime 0.50)". Do not write plain "EstimatorV2". VERIFIED: https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/release-notes.md and https://quantum.cloud.ibm.com/docs/guides/estimator-noise-management (both describe the "Client-side primitive introduced in qiskit-ibm-runtime 0.50.0"). The service has also been renamed "IBM Quantum Compute", and `QiskitRuntimeService` is now also available as `IBMQuantumComputeService` (0.49.0). VERIFIED, same release-notes URL.
2. **Qiskit 2.6.0 came out yesterday (2026-10-16).** VERIFIED via PyPI JSON: https://pypi.org/pypi/qiskit/json. Pin exact versions in the paper.
3. **4096 bindings × 1024 shots ≈ 18–25 min of QPU time on Heron.** That is about 2–2.5× the Open Plan's 10 min per 28 days. 512 × 1024 (≈3 min) fits. Details are in §2.4.
4. **Since the circuit's output is a truncated Fourier series of the input angles (§4), you can fit the hardware response with far fewer bindings than a dense 4096-point grid.** With one RY encoding per input, each input contributes frequencies {−1, 0, +1}. For d inputs that leaves at most 3^d real Fourier coefficients: 9 for d=2, 27 for d=3. A least-squares fit on a few hundred random bindings, with many shots each, determines them. The fitted series also interpolates smoothly between grid points. [Inference from Schuld, Sweke & Meyer 2021, VERIFIED abstract below.] A noise channel that does not depend on the input leaves the frequency spectrum unchanged and only shrinks or shifts coefficients [Inference]. That makes the Fourier-coefficient comparison a natural way to report simulator-vs-hardware fidelity, besides the pointwise error.
5. **A 3-qubit CNOT ring is not native on any current IBM topology.** Heron uses a heavy-hexagonal lattice (VERIFIED: https://quantum.cloud.ibm.com/docs/guides/processor-types). Nighthawk uses a square lattice (VERIFIED: https://thequantuminsider.com/2026/01/13/ibm-announces-nighthawk-and-latest-heron-are-now-available/). Neither graph contains a triangle, so the transpiler has to insert at least one SWAP (3 CZ) or reroute the ring [Inference, graph-theoretic]. Report the transpiled CZ count and depth. With 2 qubits the "ring" is just two CNOTs on one edge, which is fine. The Heron native gate set is `cz, sx, x, rz, id, delay, measure, reset…`, so RY and CNOT are compiled to rz/sx/cz. VERIFIED: https://quantum.cloud.ibm.com/docs/guides/qpu-information

---

## 1. IBM Quantum Platform access (as of 2026-10-17)

### Plans
| Claim | Status / source |
|---|---|
| Open Plan: free, "up to 10 minutes per 28-day rolling window"; Open Plan instances only in **us-east** | VERIFIED https://quantum.cloud.ibm.com/docs/guides/plans-overview |
| Older marketing page still says "10 minutes of runtime per month" (wording conflict; the docs page is newer) | VERIFIED https://www.ibm.com/quantum/pricing |
| Since 16 March 2026, active Open Plan users can opt in to an extra 180 minutes over 12 months | VERIFIED https://quantum.cloud.ibm.com/docs/guides/plans-overview |
| Eligibility condition for the 180 minutes: ≥20 min used in a 12-month period; one-time offer | VERIFIED (secondary) https://quantumcomputingreport.com/ibm-makes-special-promotion-to-open-plan-users/ ; the IBM announcement URL returned 404, so this is UNVERIFIED against a primary source |
| Open Plan users **cannot use session mode** (job and batch only) | VERIFIED https://quantum.cloud.ibm.com/docs/guides/execution-modes |
| At most 3 jobs running/queued per Open Plan user (error 3458) | UNVERIFIED (seen only in a search snippet of the instances guide) |
| Pay-As-You-Go from **$96/min**, billed per second; Flex from **$72/min**, min 400 min/yr; Premium from **$48/min**, min 5,200 min/yr; On-Prem by quote | VERIFIED https://www.ibm.com/quantum/pricing |
| Flex: prepurchase ≥400 min valid 1 year; Premium includes Qiskit Functions | VERIFIED https://quantum.cloud.ibm.com/docs/guides/plans-overview |
| Queue order follows a fair-share formula based on each instance's contracted allocation; "generally impossible to guarantee when a workload will be executed" | VERIFIED https://quantum.cloud.ibm.com/docs/guides/fair-share-scheduler |

### Researcher and academic programmes
| Claim | Status / source |
|---|---|
| **IBM Quantum Credits**: project-based hardware time beyond the Open Plan for academic researchers. Applicant must be "a tenure-track or permanent research staff member" at an eligible research institution. Rolling review. Successful proposals typically "show clear progress within 3-10 hours of QPU time". Results are yours and free to publish; acknowledging the programme is encouraged | VERIFIED https://www.ibm.com/quantum/quantum-credits |
| A master's student cannot apply directly. The advisor (permanent staff) would have to submit the application [Inference from the eligibility text] | — |
| **Classroom accounts**: professors request them for students; students use Open Plan resources without a credit card | VERIFIED https://www.ibm.com/quantum/researchers |
| IBM Quantum Network membership requires a minimum purchase | VERIFIED https://www.ibm.com/quantum/pricing |

### Which QPUs are on the Open Plan
| Claim | Status / source |
|---|---|
| ibm_kingston (Heron r2, 156 q) made available to all Open Plan users (March 2026) | VERIFIED (secondary) https://quantumcomputingreport.com/ibm-makes-special-promotion-to-open-plan-users/ |
| ibm_fez and ibm_marrakesh joined the Open Plan on 27 Oct 2025; ibm_torino retired ~1 Apr 2026 | UNVERIFIED (search snippets only; the IBM announcement pages returned 404) |
| Early access to Nighthawk ibm_miami is for **Premium and Flex** plans | VERIFIED https://thequantuminsider.com/2026/01/13/ibm-announces-nighthawk-and-latest-heron-are-now-available/ |
| Authoritative check: `service.backends()` on your own instance | VERIFIED as the IBM-recommended method: https://quantum.cloud.ibm.com/docs/guides/qpu-information |

### Processor families
| Family / revision | Facts | Source |
|---|---|---|
| Heron r1 (Dec 2023) | 133 qubits | VERIFIED https://quantum.cloud.ibm.com/docs/guides/processor-types |
| Heron r2 (Jul 2024) | 156 qubits, heavy-hex, TLS mitigation | VERIFIED same |
| Heron r3 (Jul 2025) | manufacturing improvements for coherence, gate fidelity and readout; 156 programmable qubits per the computers page | VERIFIED same + https://quantum.cloud.ibm.com/computers?type=Heron |
| Nighthawk r1 (Dec 2025) | 120 qubits, square lattice, 218 tunable couplers; median T1 ≈ 350 µs; up to 5,000 2Q gates | VERIFIED processor-types + https://thequantuminsider.com/2026/01/13/ibm-announces-nighthawk-and-latest-heron-are-now-available/ |
| Nighthawk r2 (Sep 2026) | 120 programmable qubits, fast per-qubit reset | VERIFIED https://quantum.cloud.ibm.com/docs/guides/processor-types |

### Live calibration snapshot (computers page, read 2026-10-17)
VERIFIED https://quantum.cloud.ibm.com/computers?type=Heron. **Caveat:** the fetch labelled the first 2Q column "2Q error (best)". An earlier search snippet called it "median", so cite the column name only after checking it on the page. Values drift daily.

| QPU | Rev | 2Q err (col.1) | 2Q err (layered) | Readout (median) | CLOPS | MCPS |
|---|---|---|---|---|---|---|
| ibm_boston | Heron r3 | 5.19e-4 | 2.41e-3 | 3.54e-3 | 340K | 3.8 kHz |
| ibm_pittsburgh | Heron r3 | 7.82e-4 | 3.89e-3 | 4.15e-3 | 330K | 3.8 kHz |
| ibm_aachen (eu-de) | Heron r3 | 6.82e-4 | 3.27e-3 | 5.49e-3 | 330K | 3.8 kHz |
| ibm_kingston | Heron r2 | 9.35e-4 | 3.52e-3 | 9.71e-3 | 340K | 3.8 kHz |
| ibm_fez | Heron r2 | 1.28e-3 | 4.14e-3 | 1.01e-2 | 320K | 3.9 kHz |
| ibm_marrakesh | Heron r2 | 1.27e-3 | 4.83e-3 | 1.68e-2 | 300K | 3.7 kHz |
| ibm_phoenix | Nighthawk r2 | 7.24e-4 | 3.50e-3 | 7.45e-3 | 2.0M | 109.7 kHz |
| ibm_miami | Nighthawk r1 | 8.89e-4 | 8.88e-3 | 2.01e-2 | 24K | 250 Hz |
| ibm_berlin (eu-de) | Nighthawk r1 | 7.19e-4 | 4.63e-3 | 2.00e-2 | 25K | 250 Hz |

- Typical order of magnitude: CZ error ~5e-4 to 1.3e-3 per pair, layered 2Q error ~2.5e-3 to 5e-3, readout error ~0.35–2 %. [Summary of the table above]
- ibm_boston ≈ 2.15e-3 2Q error across 100 qubits at the Jan 2026 launch. VERIFIED https://thequantuminsider.com/2026/01/13/ibm-announces-nighthawk-and-latest-heron-are-now-available/
- T1/T2 on Heron: IBM's QPU-information guide gives an example qubit on ibm_kingston with T1 ≈ 220 µs and T2 ≈ 236 µs (illustrative only). VERIFIED https://quantum.cloud.ibm.com/docs/guides/qpu-information . Device-wide medians for Heron r3 of ~270–300 µs T1 and ~330–370 µs T2 appear only in search snippets (an arXiv calibration snapshot and a LinkedIn post): **UNVERIFIED**. Read T1/T2 from `backend.properties()` or `backend.target` at run time and report the snapshot.
- Metric definitions: readout error is the mean of P(0|1) and P(1|0). 2Q error comes from RB on isolated edges. Layered error (EPLG) comes from layer fidelity on a 100-qubit chain. VERIFIED https://quantum.cloud.ibm.com/docs/guides/qpu-information

---

## 2. Qiskit / Runtime software

### 2.1 Versions (PyPI JSON, read 2026-10-17)
| Package | Latest | Released | Licence | Source |
|---|---|---|---|---|
| qiskit | **2.6.0** | 2026-10-16 | Apache-2.0 | VERIFIED https://pypi.org/pypi/qiskit/json |
| qiskit-ibm-runtime | **0.50.0** | 2026-09-24 | Apache 2.0 | VERIFIED https://pypi.org/pypi/qiskit-ibm-runtime/json |
| samplomatic (now a runtime dependency) | 0.21.0 | 2026-08-25 | — | VERIFIED https://pypi.org/pypi/samplomatic/json |
| qiskit-aer | 0.17.2 | 2025-09-17 | Apache 2.0 | VERIFIED https://pypi.org/pypi/qiskit-aer/json |
| qiskit-ibm-runtime 0.48.0 requires Qiskit ≥ 2.3.0 | — | 2026-07-14 | — | VERIFIED release notes URL above |

### 2.2 Primitives and PUBs
- An Estimator PUB is `(circuit, observables, parameter_values, precision)`. A Sampler PUB is `(circuit, parameter_values, shots)`. Arrays follow **NumPy broadcasting**, so one parametrised circuit with a `(N, n_params)` value array and one observable returns `evs` of shape `(N,)` together with `stds`. VERIFIED https://quantum.cloud.ibm.com/docs/guides/primitive-input-output
- This is the intended way to run a parameter sweep: one PUB, one transpiled ISA circuit, N bindings. The circuit is compiled once and only the parameters change [Inference consistent with the above].
- Each broadcast element counts as a circuit: "one circuit with parameters of shape (4, 1) yields 4 circuits". **Executions = circuits × shots.** Sampler jobs are capped at **10 million executions**. VERIFIED https://quantum.cloud.ibm.com/docs/guides/job-limits . So 4096 × 4096 shots = 16.8 M exceeds the cap and must be split; 4096 × 1024 = 4.19 M fits. [Arithmetic]
- Estimator `default_precision` = 0.015625 = 1/√4096, which implies ~4096 shots per element unless `default_shots` or a per-PUB precision is set. Estimator `default_shots` default is `None`. VERIFIED https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/options-estimator-options.md
- The `dry_run=True` argument to `run()` (new in 0.50) validates a job and estimates usage without executing it. Access "may be restricted". VERIFIED release notes.
- The `Executor` / `QuantumProgram` "directed execution model" is in **beta**. VERIFIED https://quantum.cloud.ibm.com/docs/en/guides/migrate-from-sampler-to-executor.md (search-result summary; page title confirmed)

### 2.3 Error suppression and mitigation, with defaults
| Item | Default | Source |
|---|---|---|
| Estimator `resilience_level` | **1** (default) = TREX measurement twirling (readout mitigation) | VERIFIED https://quantum.cloud.ibm.com/docs/guides/estimator-noise-management |
| Level 0 | no mitigation | same |
| Level 2 | level 1 + **ZNE + gate twirling** | same |
| Twirling `enable_measure` | Estimator: False at level 0, True at levels 1–2. Sampler: False | VERIFIED https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/options-twirling-options.md |
| Twirling `enable_gates` | Estimator: True only at level 2. Sampler: False | same |
| `num_randomizations` / `shots_per_randomization` | "auto": shots_per_randomization = max(64, ceil(shots/32)) (64 for PEC), num_randomizations = ceil(shots/shots_per_randomization) | same |
| Twirling `strategy` | "active-accum" | same |
| Dynamical decoupling `enable` | **False** (sequence "XX", scheduling "alap") | VERIFIED https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/options-dynamical-decoupling-options.md |
| Technique summaries (DD, Pauli twirling, TREX, ZNE "not guaranteed to produce an unbiased result", PEA, PEC unbiased) | — | VERIFIED https://quantum.cloud.ibm.com/docs/guides/error-mitigation-and-suppression-techniques |

Recommendation [Inference]: for a 2–3 qubit, shallow circuit measured on <Z_0>, run **resilience_level=0** (raw) and **1** (TREX) and report both. ZNE multiplies QPU time, and DD matters little for a circuit with almost no idle time. A noise-free reference comes from the exact simulator.

### 2.4 Transpilation to ISA circuits
- Circuits sent to an IBM backend "must adhere to the backend's ISA". `generate_preset_pass_manager` builds a staged pass manager. VERIFIED https://quantum.cloud.ibm.com/docs/guides/transpile
- Signature `generate_preset_pass_manager(optimization_level=2, backend=None, target=None, …, seed_transpiler=None, …)`. **The default optimization_level is 2.** VERIFIED https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.transpiler.generate_preset_pass_manager.md
- Observables must be mapped to the physical layout with `observable.apply_layout(isa_circuit.layout)`. **UNVERIFIED in this session** (the transpile guide I read did not cover it). It is standard in IBM tutorials, but check the API page before citing.
- Use `seed_transpiler` and an explicit `initial_layout` on the best-calibrated connected qubits, and report them [Inference].

### 2.5 Billing and time estimate for the sweep
- Usage is QPU lock time. Job mode bills per job. Batch mode bills the cumulative lock time of its jobs. Session mode bills wall-clock time while the session is active (and the Open Plan cannot use sessions). Jobs that fail on a system error are not billed. VERIFIED https://quantum.cloud.ibm.com/docs/guides/estimate-job-run-time
- IBM's estimate: `≈2 s per sub-job + (rep_delay + circuit_length) × executions`. The default `rep_delay` is 250 µs on most backends. Quick rule: `2 + 0.00035 × executions` seconds. VERIFIED same URL.
- **4096 bindings × 1024 shots = 4,194,304 executions:**
  - IBM quick rule: 2 + 0.00035 × 4.19 M ≈ **1,470 s ≈ 24.5 min**. [Arithmetic]
  - Lower bound with a tiny circuit (≈ rep_delay only): ≈ 4.19 M × 255 µs ≈ **18 min**, plus per-sub-job overhead. [Arithmetic]
  - Cross-check with MCPS (Heron ≈ 3.8 kHz): 4.19 M / 3,800 ≈ **18.4 min**. [Arithmetic from the VERIFIED computers page]
  - On Nighthawk r2 ibm_phoenix (MCPS 109.7 kHz, fast reset): ≈ **40 s**. MCPS is a throughput metric, not the billing rule, and Nighthawk is not on the Open Plan. [Arithmetic, UNVERIFIED as billed time]
  - Cost at PAYG $96/min: ≈ $1.7–2.4k. At Flex $72/min: ≈ $1.3–1.8k. [Arithmetic from VERIFIED prices]
  - TREX adds measurement-twirling calibration overhead, and ZNE multiplies executions by the number of noise factors. Neither is included above. [Inference]
- **512 × 1024 = 524,288 executions** ≈ 2 + 183 s ≈ **3.1 min**, which fits one Open Plan window. **4096 × 4096** shots = 16.8 M is above the 10 M execution limit, so split it into ≥2 jobs (≈ 70–100 min). [Arithmetic]

---

## 3. PyTorch ↔ quantum-circuit integration

| Tool | Version / licence / status | Relevant facts | Source |
|---|---|---|---|
| **qiskit-machine-learning** | 0.9.1 (2026-08-19), Apache-2.0, needs qiskit ≥ 2.0. Co-maintained by IBM and the STFC Hartree Centre since 0.7. Last commit 2026-08-18 | Provides `TorchConnector` (autograd bridge to PyTorch) and `EstimatorQNN`. Gradients include `ParamShiftEstimatorGradient`, LinComb and SPSA | VERIFIED https://pypi.org/pypi/qiskit-machine-learning/json ; https://qiskit-community.github.io/qiskit-machine-learning/ ; GitHub API https://api.github.com/repos/qiskit-community/qiskit-machine-learning |
| **PennyLane** | 0.45.1 (2026-06-26), Apache-2.0, Python ≥3.11 | `default.qubit` supports native parameter broadcasting (`supports_broadcasting=True`) and backprop/adjoint differentiation. Legacy `default.qubit.torch` was **removed in v0.39**; use `default.qubit` with the torch interface | VERIFIED https://pypi.org/pypi/pennylane/json ; https://docs.pennylane.ai/en/stable/introduction/circuits.html ; https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.default_qubit.DefaultQubit.html ; https://docs.pennylane.ai/en/stable/development/deprecations.html |
| PennyLane on GPU with torch CUDA tensors through `default.qubit` | — | Not stated on the pages I read | **UNVERIFIED** |
| **pennylane-lightning / lightning-gpu** | 0.45.0 (2026-05-12), Apache-2.0 | C++ / cuQuantum simulators. Lightning-GPU's NVIDIA cuQuantum requirement was not checked | VERIFIED version/licence https://pypi.org/pypi/pennylane-lightning/json ; GPU requirement UNVERIFIED |
| **PennyLane-Qiskit** | 0.45.0 (2026-05-12), Apache-2.0; last commit 2026-07-27 | `qml.device('qiskit.remote', wires=n, backend=backend)` runs on IBM backends through the EstimatorV2/SamplerV2 runtime primitives. Shots required (default 1024); analytic mode is not allowed. Transpile and resilience options are passed as device kwargs | VERIFIED https://docs.pennylane.ai/projects/qiskit/en/latest/devices/remote.html ; https://pypi.org/pypi/pennylane-qiskit/json |
| PennyLane-Qiskit support for the new client-side primitives in runtime 0.50 | — | Not documented | **UNVERIFIED**. Pin runtime < 0.50 or check before relying on it |
| **TorchQuantum** (MIT Han Lab) | 0.1.8 on PyPI (**2024-02-21**), MIT licence. PyPI metadata pins **qiskit < 1.0**. GitHub last push 2026-07-06 | GPU statevector simulation and "batch mode inference and training on CPU/GPU". Cite QuantumNAS (HPCA 2022) | VERIFIED https://pypi.org/pypi/torchquantum/json ; https://github.com/mit-han-lab/torchquantum ; GitHub API |

**Assessment for "millions of tiny circuits per step" [Inference, not a citation]:** a 2–3 qubit state is a 4- or 8-dim complex vector. A hand-written batched statevector in PyTorch is the simplest exact and fastest option: precompute the gate matrices as `(B,2,2)` tensors from the angles, apply them with `einsum`/`matmul` on a `(B, 2^n)` tensor, and differentiate with autograd. It avoids per-circuit Python and framework overhead, and it runs natively on CUDA/MPS. TorchQuantum implements essentially this, but its PyPI release is stale and pinned to qiskit < 1.0. PennyLane `default.qubit` broadcasting works but runs single-threaded in NumPy (a forum statement, **UNVERIFIED** as official). The Qiskit Estimator path is meant for hardware or shot-based runs, not for in-the-loop training. Recommended workflow: train with the hand-written simulator. Export the same circuit to Qiskit (`QuantumCircuit` with `Parameter`s) only for the hardware sweep, and validate it once against `qiskit.primitives.StatevectorEstimator` to show that both simulators agree to machine precision. I found no published source stating that "for 2–3 qubits a hand-written batched statevector is standard", so do not present it as such. Present it as an implementation choice.

---

## 4. Quantum-ML citations (all VERIFIED via arXiv API https://export.arxiv.org/api/query?id_list=… and Crossref https://api.crossref.org/works/DOI)

- **Fourier-series claim** (central): the abstract states "one can naturally write a quantum model as a partial Fourier series in the data, where the accessible frequencies are determined by the nature of the data encoding gates", and repeating encodings enriches the spectrum. VERIFIED https://arxiv.org/abs/2008.08605 . Note: the **journal title drops "The"**: "Effect of data encoding on the expressive power of variational quantum-machine-learning models" (PRA 103, 032430, 2021). VERIFIED https://api.crossref.org/works/10.1103/PhysRevA.103.032430
- Qiskit: the official CITATION.bib is an **arXiv @misc** entry (no journal version found). VERIFIED https://raw.githubusercontent.com/Qiskit/qiskit/main/CITATION.bib
- PennyLane: the README asks for "Bergholm et al., 2018, arXiv:1811.04968" (68 authors on arXiv v4). VERIFIED https://raw.githubusercontent.com/PennyLaneAI/pennylane/master/README.md
- TREX abstract: the readout bias is forced into "a multiplicative factor that can be measured directly and removed". VERIFIED https://arxiv.org/abs/2012.09738

```bibtex
@misc{qiskit2024,
  title         = {Quantum computing with {Q}iskit},
  author        = {Javadi-Abhari, Ali and Treinish, Matthew and Krsulich, Kevin and Wood, Christopher J. and Lishman, Jake and Gacon, Julien and Martiel, Simon and Nation, Paul D. and Bishop, Lev S. and Cross, Andrew W. and Johnson, Blake R. and Gambetta, Jay M.},
  year          = {2024},
  doi           = {10.48550/arXiv.2405.08810},
  eprint        = {2405.08810},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}

@misc{bergholm2018pennylane,
  title         = {{PennyLane}: Automatic differentiation of hybrid quantum-classical computations},
  author        = {Bergholm, Ville and Izaac, Josh and Schuld, Maria and Gogolin, Christian and Ahmed, Shahnawaz and others},
  year          = {2018},
  eprint        = {1811.04968},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.1811.04968}
}

@misc{sahin2025qiskitml,
  title         = {Qiskit Machine Learning: an open-source library for quantum machine learning tasks at scale on quantum hardware and classical simulators},
  author        = {Sahin, M. Emre and Altamura, Edoardo and Wallis, Oscar and Wood, Stephen P. and Dekusar, Anton and Millar, Declan A. and Imamichi, Takashi and Matsuo, Atsushi and Mensa, Stefano},
  year          = {2025},
  eprint        = {2505.17756},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}

@inproceedings{wang2022quantumnas,
  title     = {{QuantumNAS}: Noise-Adaptive Search for Robust Quantum Circuits},
  author    = {Wang, Hanrui and Ding, Yongshan and Gu, Jiaqi and Lin, Yujun and Pan, David Z. and Chong, Frederic T. and Han, Song},
  booktitle = {2022 IEEE International Symposium on High-Performance Computer Architecture (HPCA)},
  pages     = {692--708},
  year      = {2022},
  doi       = {10.1109/HPCA53966.2022.00057}
}
% Note: arXiv v5 also lists Zirui Li as an author; Crossref's record omits him. Check the IEEE page before submitting.

@article{perezsalinas2020datareuploading,
  title   = {Data re-uploading for a universal quantum classifier},
  author  = {P{\'e}rez-Salinas, Adri{\'a}n and Cervera-Lierta, Alba and Gil-Fuster, Elies and Latorre, Jos{\'e} I.},
  journal = {Quantum},
  volume  = {4},
  pages   = {226},
  year    = {2020},
  doi     = {10.22331/q-2020-02-06-226}
}

@article{schuld2021effect,
  title   = {Effect of data encoding on the expressive power of variational quantum-machine-learning models},
  author  = {Schuld, Maria and Sweke, Ryan and Meyer, Johannes Jakob},
  journal = {Physical Review A},
  volume  = {103},
  number  = {3},
  pages   = {032430},
  year    = {2021},
  doi     = {10.1103/PhysRevA.103.032430}
}

@article{mcclean2018barren,
  title   = {Barren plateaus in quantum neural network training landscapes},
  author  = {McClean, Jarrod R. and Boixo, Sergio and Smelyanskiy, Vadim N. and Babbush, Ryan and Neven, Hartmut},
  journal = {Nature Communications},
  volume  = {9},
  number  = {1},
  pages   = {4812},
  year    = {2018},
  doi     = {10.1038/s41467-018-07090-4}
}

@article{mitarai2018quantum,
  title   = {Quantum circuit learning},
  author  = {Mitarai, Kosuke and Negoro, Makoto and Kitagawa, Masahiro and Fujii, Keisuke},
  journal = {Physical Review A},
  volume  = {98},
  number  = {3},
  pages   = {032309},
  year    = {2018},
  doi     = {10.1103/PhysRevA.98.032309}
}

@article{schuld2019evaluating,
  title   = {Evaluating analytic gradients on quantum hardware},
  author  = {Schuld, Maria and Bergholm, Ville and Gogolin, Christian and Izaac, Josh and Killoran, Nathan},
  journal = {Physical Review A},
  volume  = {99},
  number  = {3},
  pages   = {032331},
  year    = {2019},
  doi     = {10.1103/PhysRevA.99.032331}
}

@article{kandala2017hardware,
  title   = {Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets},
  author  = {Kandala, Abhinav and Mezzacapo, Antonio and Temme, Kristan and Takita, Maika and Brink, Markus and Chow, Jerry M. and Gambetta, Jay M.},
  journal = {Nature},
  volume  = {549},
  number  = {7671},
  pages   = {242--246},
  year    = {2017},
  doi     = {10.1038/nature23879}
}

@article{temme2017error,
  title   = {Error Mitigation for Short-Depth Quantum Circuits},
  author  = {Temme, Kristan and Bravyi, Sergey and Gambetta, Jay M.},
  journal = {Physical Review Letters},
  volume  = {119},
  number  = {18},
  pages   = {180509},
  year    = {2017},
  doi     = {10.1103/PhysRevLett.119.180509}
}

@article{vandenberg2022modelfree,
  title   = {Model-free readout-error mitigation for quantum expectation values},
  author  = {van den Berg, Ewout and Minev, Zlatko K. and Temme, Kristan},
  journal = {Physical Review A},
  volume  = {105},
  number  = {3},
  pages   = {032620},
  year    = {2022},
  doi     = {10.1103/PhysRevA.105.032620}
}
```

---

## 5. Hypergradient and learned-optimizer citations (all VERIFIED)

| Paper | Venue check | Source |
|---|---|---|
| Baydin et al., hypergradient descent | ICLR 2018 (arXiv journal-ref, OpenReview id BkrsAzWAb). Abstract: updates the learning rate "using the gradient with respect to the learning rate of the update rule itself" | https://arxiv.org/abs/1703.04782 |
| Maclaurin, Duvenaud, Adams | ICML 2015, PMLR 37:2113–2122 | https://proceedings.mlr.press/v37/maclaurin15.html |
| Andrychowicz et al. | NeurIPS (NIPS) 2016, vol. 29 | https://papers.nips.cc/paper_files/paper/2016/hash/fb87582825f9d28a8d42c5e5e5e8b23d-Abstract.html |
| Metz et al. 2019 (pathologies) | ICML 2019, PMLR 97:4556–4565. Abstract: truncated backprop gives gradients "either strongly biased (for short truncations) or have exploding norm (for long truncations)" | https://proceedings.mlr.press/v97/metz19a.html ; https://arxiv.org/abs/1810.10180 |
| Metz et al. 2022 VeLO | arXiv preprint (no peer-reviewed venue found). ~4,000 TPU-months of meta-training | https://arxiv.org/abs/2211.09760 |
| Vicol, Metz, Sohl-Dickstein (PES) | ICML 2021, PMLR 139:10553–10563. PES "eliminates bias from these truncations by accumulating correction terms" | https://proceedings.mlr.press/v139/vicol21a.html |
| Wu, Ren, Liao, Grosse (short-horizon bias) | ICLR 2018 (author page). Shows meta-optimised learning rates are biased toward being too small | https://www.cs.toronto.edu/~mren/research/metaoptim/index.html ; https://arxiv.org/abs/1803.02021 |

The PES ICML 2021 Outstanding Paper award is UNVERIFIED (not checked).

```bibtex
@inproceedings{baydin2018online,
  title     = {Online Learning Rate Adaptation with Hypergradient Descent},
  author    = {Baydin, At{\i}l{\i}m G{\"u}ne{\c{s}} and Cornish, Robert and Mart{\'i}nez Rubio, David and Schmidt, Mark and Wood, Frank},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018},
  url       = {https://openreview.net/forum?id=BkrsAzWAb}
}

@inproceedings{maclaurin2015gradient,
  title     = {Gradient-based Hyperparameter Optimization through Reversible Learning},
  author    = {Maclaurin, Dougal and Duvenaud, David and Adams, Ryan},
  booktitle = {Proceedings of the 32nd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {37},
  pages     = {2113--2122},
  year      = {2015},
  publisher = {PMLR}
}

@inproceedings{andrychowicz2016learning,
  title     = {Learning to learn by gradient descent by gradient descent},
  author    = {Andrychowicz, Marcin and Denil, Misha and G{\'o}mez, Sergio and Hoffman, Matthew W. and Pfau, David and Schaul, Tom and Shillingford, Brendan and de Freitas, Nando},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {29},
  year      = {2016}
}

@inproceedings{metz2019understanding,
  title     = {Understanding and correcting pathologies in the training of learned optimizers},
  author    = {Metz, Luke and Maheswaranathan, Niru and Nixon, Jeremy and Freeman, C. Daniel and Sohl-Dickstein, Jascha},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {97},
  pages     = {4556--4565},
  year      = {2019},
  publisher = {PMLR}
}

@misc{metz2022velo,
  title         = {{VeLO}: Training Versatile Learned Optimizers by Scaling Up},
  author        = {Metz, Luke and Harrison, James and Freeman, C. Daniel and Merchant, Amil and Beyer, Lucas and Bradbury, James and Agrawal, Naman and Poole, Ben and Mordatch, Igor and Roberts, Adam and Sohl-Dickstein, Jascha},
  year          = {2022},
  eprint        = {2211.09760},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}

@inproceedings{vicol2021unbiased,
  title     = {Unbiased Gradient Estimation in Unrolled Computation Graphs with Persistent Evolution Strategies},
  author    = {Vicol, Paul and Metz, Luke and Sohl-Dickstein, Jascha},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {139},
  pages     = {10553--10563},
  year      = {2021},
  publisher = {PMLR}
}

@inproceedings{wu2018understanding,
  title     = {Understanding Short-Horizon Bias in Stochastic Meta-Optimization},
  author    = {Wu, Yuhuai and Ren, Mengye and Liao, Renjie and Grosse, Roger B.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018}
}
```
(The author page's own BibTeX uses the typo `@inproceeding`. I corrected it above.) The `primaryClass` for VeLO (cs.LG) was not checked: UNVERIFIED, so drop it if unsure.

---

## 6. UNVERIFIED items (do not state as fact without checking)
- Open Plan limit of 3 concurrent jobs; ibm_fez and ibm_marrakesh still on the Open Plan; ibm_torino retirement date.
- Device-wide median T1/T2 for Heron r3 (~270–300 µs / ~330–370 µs).
- Whether the computers-page 2Q column is "median" or "best".
- `SparsePauliOp.apply_layout` usage (standard, but not read this session).
- PennyLane `default.qubit` running on CUDA through torch tensors. lightning-gpu's cuQuantum requirement.
- PennyLane-Qiskit compatibility with the qiskit-ibm-runtime 0.50 client-side primitives.
- PES Outstanding Paper award. VeLO arXiv primary class.
- MCPS-based estimate as *billed* time on Nighthawk.

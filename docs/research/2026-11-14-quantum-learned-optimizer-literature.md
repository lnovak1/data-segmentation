# Literature base: a quantum circuit as the learned update rule of Celo2

Date: 2026-11-14. Source: two alphaXiv/arXiv searches plus page-level reads of the papers marked **read**.
Status: exploratory. The study itself has two arms only (D02); nothing here changes the protocol.

## Question

Has anyone replaced the small MLP of a per-parameter learned optimizer (Celo2-style) with a variational
quantum circuit, meta-trained it, and used it to train a classical deep network?

## Verdict

Not found. Each ingredient exists separately, but no paper in the searches combines all three of
(a) a quantum circuit as the update rule, (b) applied per parameter with gradient/momentum features,
(c) training a classical deep network. Absence in two arXiv searches is not proof of novelty: IEEE Xplore,
Scopus and Google Scholar were not searched.

## Papers

| arXiv | Paper | Optimizer | Optimizee | Qubits | Relation to the idea |
|---|---|---|---|---|---|
| 2505.00561 **read** | Chen et al. 2025, Learning to Learn with Quantum Optimization via QNNs | Quantum LSTM (6 VQCs per cell), meta-trained with BPTT in simulation | QAOA angles (2p values) for Max-Cut / SK, trained on 7 nodes, tested on 8-16 | 1 + 4p for the optimizer | Closest in spirit: quantum learned optimizer, but the optimizee is a quantum circuit with 2p parameters. QLSTM ties the classical LSTM (approx. ratio 0.97-1.00 for both). |
| 2512.05058 **read** | Lin, Hsu, Chen 2025, Meta-Learning for Quantum Optimization via Quantum Sequence Model | QK-LSTM / QLSTM / QFWP vs LSTM, BPTT, 50 epochs, T = 10 | QAOA p = 1 (2 angles), Max-Cut n = 6-9 train, 10-13 test | 4 (QLSTM, QK-LSTM), 2 (QFWP); 43 / 43 / 31 trainable parameters | Same direction as above. PennyLane 0.42 + PyTorch, 8 x V100. A quantum *kernel* inside the optimizer beat the LSTM (56 params). |
| 2511.01918 **read** | Pamuk et al. 2025, Superpositional Gradient Descent (IEEE QAI 2025) | Adam plus a hand-designed term lambda * sin(pi * theta_i) * grad_i on the first n_qubits parameters; Qiskit statevector | Small transformer; Llama-3.2-1B fine-tune on GSM8K | 4, depth 2 | Only paper with "quantum" in the update of a classical network. Not learned, not per-parameter over the whole network; +35% time per epoch; 4% lower loss after one epoch, no seeds on the LLM run. |
| 2405.11304 **read** | Liu et al. 2024, Quantum-Train | Adam on the circuit angles | Classical CNN whose M weights are *generated* from measurement probabilities | ceil(log2 M): 13 for 6,690 weights, 19 for 285,226 | Quantum circuit as weight generator, not as update rule. Accuracy drops (MNIST 98.45 -> 93.81). |
| 2602.19142 **read** | Moudgil, Knyazev, Belilovsky, ICLR 2026, Celo2 | 2-layer MLP, hidden 8, PES, 100K outer steps, K = 50, 8 parallel tasks | Meta-train: one-layer MLP on 8x8 MNIST / F-MNIST / CIFAR-10 / SVHN | - | The baseline. Meta-training: 4.5 GPU-hours on one L40S. |
| 2607.06772 **read** | Huang et al. 2026, ELO: Efficient Long-Horizon Learning for Learned Optimization | Celo2 and small_fc meta-trained with a resume buffer + expert imitation | Same tiny tasks; optimizee is a one-layer MLP of width 32 | - | Stronger classical baseline (ELO-Celo2 beats AdamW and Muon on GPT-2). Table 2: Celo2 0.187 s/step, 5h11m on an H100; runtime is CPU/data-movement bound, "nearly unchanged" on an L40S. |
| 1910.01155 read (HTML, via subagent) | Sweke et al. 2020, SGD for hybrid quantum-classical optimization | Classical SGD / Adam | Variational circuits (VQE, QAOA, classifier), 8 qubits | - | Opposite direction; context only. |
| 1907.05415 not read | Verdon et al. 2019, Learning to learn with QNNs via classical NNs | Classical RNN | QAOA / VQE initialisation | - | Opposite direction (cited by 2512.05058). |
| 2407.14761, 2501.05906 not read | L2O-g-dagger; Q-MAML | Classical learned optimizer / MAML | Variational circuits | - | Opposite direction (titles and abstracts only). |
| 2211.09760 not read here | Metz et al. 2022, VeLO | LSTM hypernetwork + MLP | Broad task set | - | Classical learned-optimizer reference; 4000 TPU-months. |

## Facts that change the compute estimate

- Celo2's meta-training optimizee is tiny: a one-layer MLP of width 32 on 8x8 images, i.e. about 2.4k
  parameters for grey images and 6.5k for RGB (own arithmetic: 64*32+32+32*10+10 and 192*32+32+32*10+10).
- Classical meta-training cost is 4.5 h (L40S, Celo2 paper), < 6 h (A100, README), 5h11m (H100, ELO Table 2),
  and is CPU-bound, so the GPU model matters little.
- The Celo2 MLP in `celo2_optax` at commit bb7fd56: 30 input features -> 8 -> 8 -> 3, 347 parameters
  (counted from `init_meta_params`).
- Both quantum learned-optimizer papers use 4 qubits with PennyLane simulation and BPTT; none uses PES.

## What a reviewer will ask

1. Why should a circuit beat an 8-unit MLP? In 2505.00561 the QLSTM only ties the LSTM. A parameter-matched
   classical control is required.
2. The circuit is simulated, so no quantum speed-up can be claimed; only "a quantum-circuit function class
   works as an update rule".
3. Compare against ELO-Celo2, not only Celo2.

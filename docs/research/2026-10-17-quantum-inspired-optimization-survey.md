# Quantum-inspired post-processing of a frozen Celo2 update: literature survey

**Collected:** 2026-10-17, for the third arm of the study (Celo2 + a quantum module).

**Tags:**
- **[V]** checked on a source page.
- **[S]** search snippet only.
- **[K]** prior knowledge, to be checked before citing.
- **[R]** our own reasoning or derivation.

**Do not cite anything tagged [S] or [K] without opening the source.**

## 0. Framing

- The setting:
  - g_t is the minibatch gradient.
  - u_t = Celo2(g_t; s_t) is the frozen update, after Newton–Schulz and RMS normalisation, so it has unit RMS per tensor.
  - The baseline step is θ_{t+1} = θ_t − η_t(u_t + αθ_t).
- **Any module Q acting after Celo2 must preserve RMS, or match it to the baseline.** Otherwise "quantum" silently changes the effective learning rate. Reviewers check this first. [R]
- **The defensible framing** is "quantum statistical mechanics → a classical algorithm", tested against thermal/classical controls with matched noise RMS and compute. It is **not** quantum computing, and it makes no claim of quantum advantage. [R]

## 1. Quantum-inspired classical optimisers

### Foundations of quantum annealing

- **Kadowaki & Nishimori 1998**, *Quantum annealing in the transverse Ising model*, PRE 58:5355, arXiv:cond-mat/9804280. [V]
  - This is where quantum annealing (QA) starts: the transverse field Γ plays the role that temperature plays in classical annealing.
  - QA reached the ground state more often than thermal annealing.
- **Santoro, Martoňák, Tosatti, Car 2002**, *Theory of Quantum Annealing of an Ising Spin Glass*, Science 295:2427, arXiv:cond-mat/0205280. [V]
  - Simulated QA (classical quantum Monte Carlo) was faster than classical annealing on a 2-D spin glass.
  - The authors explain the speed-up by Landau–Zener tunnelling.

### Quantum fluctuations applied to neural networks

- **Ohzeki, Okada, Terabe, Taguchi 2018**, *Optimization of neural networks via finite-value quantum fluctuations*, Sci. Rep. 8:9950, arXiv:1807.00414. [V] **This is the closest deep-learning precedent.**
  - It uses M Suzuki–Trotter replicas on a ring, coupled by −ηρ(2w_k − w_{k−1} − w_{k+1}).
  - The coupling has its own Adam-style moments ("quantum Adam").
  - The fluctuation ρ stays finite until the end of training, which the authors argue biases training towards flat minima.
  - Experiments are tiny (MNIST, Olivetti, a small autoencoder) and the results are shown only in figures. The authors call it a proof of concept.
- **Baldassi & Zecchina 2018**, *Efficiency of quantum vs. classical annealing in nonconvex learning problems*, PNAS 115:1457, arXiv:1706.08470. [V]
  - On binary-weight networks, simulated QA reaches the rare dense regions of solutions, while thermal annealing gets trapped.
- **Baldassi et al. 2016**, *Unreasonable effectiveness of learning neural networks*, PNAS 113:E7655, arXiv:1605.06444. [V]
  - Introduces robust ensembles and replicated SGD, and links them to EASGD.
- **Pittorino et al. 2021**, *Entropic gradient descent algorithms and wide flat minima*, ICLR 2021, arXiv:2006.07897. [V]
  - Entropy-SGD and Replicated-SGD improve generalisation on ResNet and EfficientNet, so replica methods do scale to real CNNs.

### Quantum Hamiltonian Descent and tunnelling

- **Leng, Hickman, Li, Wu 2023**, *Quantum Hamiltonian Descent* (QHD), arXiv:2303.01471. [V]
  - The Hamiltonian is H(t) = e^{φ_t}(−½Δ) + e^{χ_t} f(x), where the ratio e^{φ_t}/e^{χ_t} → 0, so the kinetic term fades out over time.
  - Training passes through three phases: kinetic, then global search, then descent.
  - On D-Wave hardware it beat gradient solvers on problems of up to 75 dimensions.
  - **Classical simulation suffers the curse of dimensionality** (the authors' 2-D and 5-D experiments). QHD itself is therefore impossible at 14M parameters.
- **Leng et al. 2025**, *QHD for Non-smooth Optimization*, arXiv:2503.15878. [V]
  - A discrete-time QHD built with product formulae, with convergence rates. It has no neural-network experiments.
- **Liu, Su, Li 2023**, *On Quantum Speedups for Nonconvex Optimization via Quantum Tunneling Walks*, Quantum 7:1030, arXiv:2209.14501. [V]
  - Tunnelling beats SGD when barriers are **high but thin** and the minima are flat.
  - This gives a falsifiable signature: a quantum walk depends on width·√height, while thermal hopping depends on height alone.
- **Verdon, Pye, Broughton 2018**, *A Universal Training Algorithm for Quantum Deep Learning* (Baqprop, QDD, MoMGrad), arXiv:1806.09729. [V]
  - It needs quantum hardware, or a simulation whose cost grows exponentially.

### Population and gradient-free methods

- **Han & Kim 2002**, *Quantum-inspired evolutionary algorithm*, IEEE TEVC 6(6):580. [V]
  - Q-bit individuals updated by rotation gates. It targets combinatorial problems and does not use gradients.

### Cautionary examples (what not to do)

- **Pamuk et al. 2025**, *Superpositional Gradient Descent*, IEEE QAI 2025, arXiv:2511.01918. [V]
  - Q_i = sin(πθ_i)·g_i, applied to 4 indices only.
  - Reports one epoch, with no seeds and no noise control.
- **Sajjad & AL Sobhi 2026**, *QIASO*, AIMS Math. 11(1):243, DOI 10.3934/math.2026010. [V]
  - Gradient-free, MNIST only, with results in figures only.
- **"QIGD":** no paper with this name was found. Do not cite it.

### Other quantum-inspired training work

- de Souza et al., *Quantum Walk to Train a Classical ANN*, arXiv:2109.00128. [S]
- Ledinauskas & Anisimovas 2023, imaginary-time evolution, SciPost Phys. 15:229. [S]
  - Used only for neural quantum states.

### Assessment of this family [R]

- **Principled mappings:**
  - **Path-integral Trotter replicas.** The quantum partition function is exactly a classical ring of replicas with a harmonic coupling.
  - **The semiclassical zero-point spread of QHD.**
- **Not principled:** single-parameter "amplitude/phase/interference" rules such as sin(πθ).

## 2. Quantum circuits inside optimisers, and quantum learned optimisers

### Classical meta-learners for quantum circuits

- **Verdon et al. 2019**, *Learning to learn with quantum neural networks via classical neural networks*, arXiv:1907.05415. [V]
  - The direction is the reverse of ours: a classical RNN meta-learns parameters for a quantum circuit (QAOA/VQE).
  - Scale: tens of parameters.
- **Wilson et al. 2021**, *Optimizing quantum heuristics with meta-learning*, Quantum Mach. Intell., arXiv:1908.03185. [V/S]
  - An LSTM meta-learner for QAOA and VQE.

### Quantum learned optimisers

- **Chen, Matsuyama, Huang 2025**, QLSTM as an optimiser for QAOA, arXiv:2505.00561. [V]
- **Lin, Hsu, Chen 2025**, QK-LSTM learned optimiser, arXiv:2512.05058. [V]
  - Has 43 parameters; tested on Max-Cut with n = 10–13.

### Quantum circuits that generate classical weights

- **Liu et al., Quantum-Train**, arXiv:2405.11304; Quantum Mach. Intell. 2025. [V/S]
  - A QNN generates M classical weights from ⌈log₂M⌉ qubits.
- **Liu et al., QPA**, ICLR 2025, arXiv:2410.09846. [V]
  - Generates LoRA parameters with a QNN.
- **Chen et al., QuanTA**, NeurIPS 2024, arXiv:2406.00132. [V]
  - A classical adaptation shaped like a quantum circuit, with theorems.

### Optimisation on quantum states

- **Stokes et al. 2020**, *Quantum Natural Gradient*, Quantum 4:269, arXiv:1909.02108. [V]
  - Defined only for quantum states.

### Gap and assessment

- **Gap:** no paper uses a VQC as a learning-rate controller, or to post-process the update, of a classical deep network. This was checked with an extended search; absence is not proof.
- **Assessment [R]:**
  - Learned quantum optimisers work on fewer than about 100 parameters.
  - Reaching 14M parameters would need something like Quantum-Train with 24 qubits (2^24 amplitudes ≈ 128 MiB). That is a second learner to train, which conflicts with a frozen Celo2.
  - Mention this family in related work only.

## 3. Quantum methods in medical image segmentation

- **Konar et al. 2021**, QFS-Net (qutrit-inspired, brain tumours), IEEE TNNLS, DOI 10.1109/TNNLS.2021.3077188, arXiv:2009.06767. [V]
- Konar et al., QIS-Net (Appl. Soft Comput. 2020) and 3D-QNet (IEEE TNNLS). [S]
- **Jain & Kalev 2026**, *QuFeX / Qu-Net*, Quantum Sci. Technol. 11:015017, arXiv:2501.13165. [V]
  - A quantum module at the U-Net bottleneck.
- Others [S]: arXiv:2512.02302 (UNet++ for breast cells), HQ-UNet arXiv:2604.27206, QPSO-Otsu, PSO-UNet arXiv:2503.19152.
- **Dental:** nothing found.
- **No paper applies a quantum-inspired optimiser to UNet training, and none involves learned optimisers.** This is a real gap: it makes the work novel, but there is no precedent to lean on.

## 4. Classical baselines and controls reviewers will demand

**Noise injection**
- **Neelakantan et al. 2015**, *Adding Gradient Noise Improves Learning for Very Deep Networks*, arXiv:1511.06807. [V]
  - Noise variance σ_t² = η/(1+t)^0.55.
- **Welling & Teh 2011**, SGLD, ICML 2011, pp. 681–688. [V]
  - The thermal control.
- **Orvieto et al. 2022**, *Anticorrelated Noise Injection* (Anti-PGD), ICML 2022, PMLR 162:17094, arXiv:2202.02831. [V]
- **Khan et al. 2018**, Vadam, ICML 2018, PMLR 80:2611, arXiv:1806.04854. [V]

**Flat minima and local entropy**
- **Chaudhari et al. 2017**, Entropy-SGD, ICLR 2017, arXiv:1611.01838. [V]
- **Chaudhari, Oberman, Osher, Soatto, Carlier 2018**, *Deep Relaxation*, arXiv:1704.04932. [V]
  - Local entropy solves a viscous Hamilton–Jacobi equation.
  - Through Cole–Hopf, this becomes imaginary-time Schrödinger evolution of a free particle. [R/K]
- **Foret et al. 2021**, SAM, ICLR 2021, arXiv:2010.01412. [V]

**Replica coupling**
- **Zhang, Choromanska, LeCun 2015**, EASGD, NeurIPS 2015, arXiv:1412.6651. [V]
  - The classical twin of Trotter replicas.

**Sign masking**
- **Liang et al. 2026**, *Cautious Optimizers*, ICLR 2026, arXiv:2411.16085. [V]
  - Any "interference" rule between u_t and g is essentially this sign mask.

**Annealing and semiclassics**
- **Kirkpatrick, Gelatt, Vecchi 1983**, *Optimization by Simulated Annealing*, Science 220:671. [K]
- **Heller 1975**, *Time-dependent approach to semiclassical dynamics*, J. Chem. Phys. 62:1544. [V]
  - Gaussian wave packets.

## 5. Candidate designs

### Design B (recommended): zero-point fluctuations from semiclassical QHD

**Derivation [R].**
- Near a minimum, write f ≈ ½h_i x_i² for each coordinate i.
- The instantaneous ground state of QHD is Gaussian, with σ_i² = (ħ/2)√(r_t/h_i), where r_t = e^{φ_t−χ_t} → 0.
- The noise spread therefore scales as follows:
  - **quantum (zero-point):** h^{−1/4}
  - **thermal (Langevin, σ² = T/h):** h^{−1/2}
  - **isotropic:** h^0
- **The exponent p is the single quantum-specific ingredient.**

**Rule.**
- Keep a mean buffer μ, updated as μ_{t+1} = μ_t − η_t(u_t + αμ_t), where u_t is computed at θ_t.
- Set the weights to θ_{t+1} = μ_{t+1} + ε_{t+1}, where ε_{t+1,i} = κ_t · RMS_tensor(μ) · ĥ_i^{−p} / RMS_tensor(ĥ^{−p}) · ξ_i and ξ_i ~ N(0, 1).
- The curvature proxy ĥ is either Celo2's RMS accumulator (empirical Fisher, a weak proxy) or a Hutchinson diagonal refreshed every K steps.
- Anneal κ_t = κ_0(1 + t/T_0)^{−1/2}.
- Read out the result at μ, without noise.

**Equivalence.** In update space this is anticorrelated noise (Anti-PGD) with curvature-shaped covariance. Say so explicitly in the article.

**Controls, with the same per-tensor RMS(ε_t) at every step:**
- p = ½ (thermal);
- p = 0 (isotropic);
- ε = 0 (plain Celo2);
- optionally, i.i.d. noise added to u_t instead of to the weights.

**Cost.** One extra buffer (~56 MB). Optionally one Hessian–vector product every K steps.

**Caveat.** This captures the harmonic limit (zero-point spread), not tunnelling. If p = ¼ does not beat the controls, that is still a publishable negative result.

### Design A: Suzuki–Trotter replica coupling (simulated quantum annealing)

**Rule.**
- Run M replicas on a ring. Each replica has its own Celo2 state and its own minibatch stream; the Celo2 weights are frozen and shared.
- The coupling is c^{(k)} = 2θ^{(k)} − θ^{(k−1)} − θ^{(k+1)}, normalised by Adam-style moments (Ohzeki's "quantum Adam").
- The update becomes ũ^{(k)} = u^{(k)} + ρ_t ĉ^{(k)}.
- ρ_t rises to a finite final value: less quantum means a stiffer ring.
- Read out the centroid, then recalibrate the BatchNorm statistics.

**Controls.**
- ρ = 0: M independent runs with the same readout. This control is critical.
- Constant ρ: EASGD / replicated SGD.
- Compute-matched single-replica Celo2.

**Cost.** M× the compute, plus M× (parameters + Celo2 state) in memory.

**Caveat.** Mathematically this is replicated SGD/EASGD on a ring. The quantum content is only the interpretation and the annealing direction.

### Design C: WKB tunnelling line-jumps vs Metropolis

**Rule.**
- Every K steps, probe n points along the Celo2 direction.
- Compute the barrier height ΔV and width w along that line.
- Jump with probability P_Q = exp(−(2/ħ_t)·w·√(2ΔV)).
- The control is the Metropolis rule exp(−ΔV/T_t), calibrated to the same acceptance rate.

**Cost.** About 4–16% extra forward-only passes.

**Caveat.** This is the most heuristic of the three. A 1-D barrier in a 14M-dimensional space is crude, and if the loss is monotone along u_t this collapses into a line search.

## 6. Bottom line [R]

- **Defensible:**
  - quantum statistical mechanics turned into a classical algorithm;
  - a quantum-vs-thermal ablation with matched RMS and compute;
  - ≥ 5 seeds;
  - a flatness diagnostic (the Hutchinson trace of H).
- **Not defensible:**
  - claims of quantum advantage;
  - a VQC post-processor at 14M parameters;
  - "superposition" or "interference" used to relabel sign masks or sin(θ) terms.

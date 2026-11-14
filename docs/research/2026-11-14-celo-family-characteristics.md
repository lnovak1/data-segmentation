# The Celo family of learned optimizers: Celo, Celo2 and ELO-Celo2

**Written:** 2026-11-14, for the article and the thesis. It gathers in one place what each optimizer is, how it
was meta-trained, what its authors measured, what its code does, and how this study uses it.

**How to read the tags.** Every claim carries its source:

- **[paper]** stated in the paper named in that section;
- **[code]** read in the source at the commit named in §7;
- **[measured]** computed in this repository (the file is named);
- **[derived]** our own reasoning from the code, not stated by the authors. Check it before it goes into the
  article as a fact.

Earlier notes this file builds on, not repeats: `2026-10-17-celo2-facts-and-bibliography.md` (verified
bibliography, BibTeX, the Muon comparison) and `../findings/2026-11-01-celo2-vs-adamw-update.md` (what one Celo2
update does next to one AdamW update, with numbers).

## 1. The lineage at a glance

| | Celo (2025) | Celo2 (2026) | ELO-Celo2 (2026) |
|---|---|---|---|
| Paper | Moudgil, Knyazev, Lajoie, Belilovsky. TMLR 2025, arXiv 2501.12670 | Moudgil, Knyazev, Belilovsky. ICLR 2026, arXiv 2602.19142 | Huang, Thérien, Harrison, Belilovsky. Preprint, arXiv 2607.06772 |
| What is learned | a per-parameter MLP update rule **and** an LSTM learning-rate scheduler | the per-parameter MLP update rule only | the same MLP as Celo2, with other weights |
| Step size | predicted by the learned scheduler; no learning rate to tune | a learning rate and schedule set by the user | as Celo2 |
| Hand-designed parts | none (fully learned) | Newton–Schulz orthogonalisation, RMS normalisation of the step, AdamW for 1-D parameters, decoupled weight decay | as Celo2, plus gradient clipping at evaluation |
| What is new | task augmentation; simple design; two-stage meta-training | drops the scheduler; normalises the output; adds orthogonalisation | a meta-training algorithm (resume buffer, expert supervision); the architecture is untouched |
| Meta-training tasks | image-classification MLPs on 8×8 MNIST, Fashion-MNIST, CIFAR-10, SVHN | the same four | the same four (one-layer MLP of width 32) |
| Meta-training cost | 24 GPU-hours, one RTX 8000 | 4.5 GPU-hours, one L40S | 6 h 25 min, one H100 |
| Largest task evaluated | small and medium tasks (17 of them); the Celo2 paper says Celo "fails to generalize to large-scale tasks" | GPT-3 XL, 1.3 B parameters | GPT-3 XL, 1.3 B parameters |
| Code | github.com/amoudgl/celo | github.com/amoudgl/celo2 (`celo2_optax.py`) | github.com/xiaol827/ELO (JAX), github.com/Belilovsky-Lab/pylo (PyTorch) |
| Weights | — | Hugging Face `amoudgl/celo2`, `theta.state` | Hugging Face `DiamondXL/elo-celo2`, `model.safetensors` |

All three rows of "what is learned" share one idea: a tiny network, applied to every parameter element with the
same weights, turns gradient statistics into an update. The network is *meta-trained* once by its authors on
small problems and then used, frozen, on any problem.

## 2. Celo (the predecessor)

Source: arXiv 2501.12670v2 [paper].

- **Name.** "Compute-efficient learned optimizer".
- **Architecture.** A per-parameter MLP (the "Adafactor MLP" of Metz et al. 2022a) outputs a direction d and a
  magnitude m; the update of a tensor p is Δp = λ₁ · d · e^(λ₂·m) · ‖p‖₂, with λ₁ = λ₂ = 0.001. A global LSTM
  scheduler reads loss and training-progress features and outputs one scalar η_t = α · e^(o_t) that scales
  every update. So Celo needs no learning rate, schedule or weight decay from the user.
- **Three ingredients it credits for meta-generalisation.** (1) Task augmentation: the optimizee's weights are
  re-parameterised by a random scale τ, sampled log-uniformly in [0.001, 1000], which changes the training
  dynamics without changing the function. (2) A simple design: one learned scheduler plus one learned update
  rule, with no per-tensor features in the scheduler. (3) Two-stage meta-training: learn the update rule, then
  freeze it and learn the scheduler.
- **Meta-training.** Persistent Evolution Strategies (PES; Vicol et al. 2021), unroll length log-uniform in
  [100, 2000], truncation 50, perturbation standard deviation 0.01, mean inner loss as the meta-objective,
  100,000 outer iterations, AdamW as meta-optimizer over 3 seeds and 5 outer learning rates. Each job finished
  within 24 hours on one RTX 8000.
- **Evaluation.** 17 out-of-distribution tasks, 3 seeds each, scored by the inter-quartile mean (IQM) of the
  final loss normalised by a tuned Adam baseline and by the optimality gap, both from Agarwal et al. 2021. Celo
  scores IQM 1.20 with optimality gap 0.01 and is reported to outperform 15 hand-designed optimizers and VeLO on
  that set. Ablations: without the scheduler IQM 0.99; single-stage training 0.89; a linear instead of
  exponential scheduler output 1.07.
- **Limitations the authors state.** A small, fixed meta-training set; not "the most-performant optimizer for
  all kinds of large-scale workloads"; the effect of the meta-training distribution is not analysed.
- **Why Celo2 moved on.** "Since Celo learns the scheduler as well as the update rule, it fails to generalize to
  large-scale tasks" (Celo2 paper, §3).

## 3. Celo2

Sources: arXiv 2602.19142v1 [paper]; `celo2_optax.py` at commit `bb7fd56` [code].

### 3.1 The update in one line

For a parameter tensor p with gradient g, learning rate η_t and weight decay α (Algorithm 1 of the paper):

    features F  ←  accumulators(g), p                     per element
    Δ           ←  MLP(F)                                 per element, the same 347 weights everywhere
    Δ           ←  NewtonSchulz₅(Δ)                       over the last two axes
    Δ           ←  Δ / RMS(Δ)                             over the last two axes
    p           ←  p − η_t · Δ − η_t · α · p              decoupled weight decay

One-dimensional parameters (biases, normalisation scales and shifts) and embeddings do not go through this rule:
the authors' usage sends them to AdamW with β = (0.9, 0.95) at `mult_1d` × η_t [code: README]. The paper gives no
value for `mult_1d`.

### 3.2 State kept per parameter [code]

| Accumulator | Decays | Size |
|---|---|---|
| Momentum m | 0.9, 0.99, 0.999 | 3 × the parameter |
| Second moment (RMS) | 0.95 | 1 × the parameter |
| Adafactor row and column second moments | 0.9, 0.99, 0.999 | 3 × (rows + columns); small |
| Step counter | — | one integer |

The gradient is clipped element-wise to ±1000 before any accumulator sees it. None of the accumulators is
bias-corrected by default (`bias_correction=False`), so they start near zero.

### 3.3 The 30 input features [code]

Fourteen groups, in the order the code builds them. A one-dimensional tensor produces only groups 0–8 (15
inputs); the study never uses that path, because 1-D parameters go to AdamW.

| # | Feature | Inputs |
|---|---|---|
| 0 | gradient g | 1 |
| 1 | g clipped to ±0.1 | 1 |
| 2 | parameter value p | 1 |
| 3 | momenta m | 3 |
| 4 | second moment v | 1 |
| 5 | m / √(v + 1e-8) (Adam's direction, three momenta) | 3 |
| 6 | 1 / √(v + 1e-8) | 1 |
| 7 | Adafactor-normalised gradient | 3 |
| 8 | g / √(v + 1e-8) | 1 |
| 9 | Adafactor row statistic, tiled | 3 |
| 10 | Adafactor column statistic, tiled | 3 |
| 11 | 1 / √(row + 1e-8) | 3 |
| 12 | 1 / √(column + 1e-8) | 3 |
| 13 | momenta scaled by the Adafactor row and column factors | 3 |
| | **Total** | **30** |

Each feature is divided by its root mean square over the last two axes of the tensor before it enters the MLP
(`normalize_input`). There are **no training-progress features**: Celo2 does not know how far training is.

### 3.4 The network [code]

- A first layer split by feature group (one (inputs, 8) weight per group, summed), a hidden layer 8 → 8, an
  output layer 8 → 3, ReLU between them.
- **347 weights:** 30 × 8 + 8 = 248, 8 × 8 + 8 = 72, 8 × 3 + 3 = 27 [measured: `init_meta_params`].
- Three outputs, one used. Output 0 is the direction. Output 1 is a magnitude whose multiplier is e^(m · 0) = 1,
  because `exp_mult = 0`. Output 2 is never read. The paper's ablation agrees: predicting the direction alone
  (validation loss 3.812) beats direction with magnitude (3.900) [paper, Table 1e].
- Hidden size 8 was chosen by ablation: 4 → 4.128, **8 → 3.812**, 16 → 3.857, 32 → 3.869 [paper, Table 1a].

### 3.5 Orthogonalisation [code]

- Five Newton–Schulz iterations with the quintic coefficients (3.4445, −4.7750, 2.0315), the ones Muon uses.
- It acts on the **last two axes**; leading axes are batched. A Flax convolution kernel is (kh, kw, in, out), so
  each of the kh · kw taps has its own in × out matrix orthogonalised. A PyTorch kernel is (out, in, kh, kw) and
  would need a permutation; the README lists this as a sharp edge.
- The matrix is first divided by its Frobenius norm; a tall matrix is transposed for the iteration and
  transposed back.
- It is not learned, but the MLP was meta-trained *with* it in place. The paper shows that adding it only at
  test time already helps and that meta-training with it helps more [paper, Fig. 4].
- **Celo2-base** is the variant without orthogonalisation and without AdamW for 1-D parameters: the learned rule
  on every parameter. It is lighter and somewhat worse [paper, §5].

### 3.6 Output normalisation [paper, code]

The step is divided by its own RMS over the last two axes, so every kernel tap's update has RMS exactly 1 and
the learning rate alone sets its size. The authors call the result a "fully-normalized learned update rule" and
credit it for generalisation to large tasks. Among the variants they tried, this one is best: raw output 3.961,
rolling RMS 3.860, rolling RMS with clip 3.999, RMS with clip 4.084, **RMS of the current step 3.812** [paper,
Table 2]. `rmsmult` (default 1) rescales the result; the paper's comparison with Muon uses 0.2.

Consequences we measured on a toy kernel [measured: `findings/2026-11-01-celo2-vs-adamw-update.md`]:

- The step's RMS is 1 whatever the gradient's scale **and** whatever its consistency. Adam's direction has RMS
  about 0.23 for pure-noise gradients, so at the same learning rate Celo2 moves about 4.3 times further there.
- With a zero gradient Adam stops; Celo2 still takes a full-size step, because the network also sees the
  parameter and its output is then normalised.
- So the two optimizers must be compared at each one's own best learning rate, never at a shared one.

### 3.7 What the user must still choose

The learning rate and its schedule, the weight decay, the 1-D multiplier `mult_1d`, the AdamW betas for 1-D
parameters, `orthogonalize`, `rmsmult`, and which parameters go to which branch. Celo2 is a learned *update
rule*, not a hyperparameter-free optimizer; the paper says so: decoupling the step size "does result in an extra
tunable knob".

### 3.8 Meta-training [paper; `config.json` of the weight repository]

- **Tasks:** four image classifiers, each an MLP on 8×8 images of MNIST, Fashion-MNIST, CIFAR-10 and SVHN. The
  ELO paper describes the optimizee as a one-layer MLP of width 32. That is about 2,400 parameters for the
  grey-level datasets and 6,500 for the colour ones [derived: 64·32+32+32·10+10 and 192·32+32+32·10+10].
- **Estimator:** PES with truncation K = 50; unroll length log-uniform in [100, 2000]; the meta-objective is the
  mean inner loss over the unroll.
- **Budget:** 100,000 outer iterations, 8 parallel tasks, outer learning rate 5e-5, task augmentation over
  [1e-3, 1e3], `step_mult` 1e-3, no weight decay; 4.5 GPU-hours on one L40S (the README: under 6 hours on one
  A100; the ELO paper re-ran it in 5 h 11 min on one H100 and notes the run is CPU-bound).
- **Checkpoint selection:** the released checkpoint is the one that did best on the LM-30M language-model task,
  not the one with the lowest meta-training loss [code: README, "Sharp edges"]. So LM-30M is not a held-out task
  for the released weights.
- **Ablations that mattered:** task augmentation (4.417 without, 3.812 with); RMS decay 0.95 (0.9 → 3.922,
  0.99 → 3.865, 0.999 → 3.893); RMS normalisation in both meta-training and testing (3.812; neither 3.961;
  testing only 3.992) [paper, Table 1].

### 3.9 What the paper evaluates [paper]

| Task | Size | Result as stated |
|---|---|---|
| LM-30M, FineWeb-Edu, 600 M tokens | 30 M | lower validation loss than tuned AdamW and VeLO (figure) |
| GPT-2, FineWeb, 2.5 B tokens | 124 M | lower validation loss than AdamW and VeLO (figure); against Muon: 3.356 (Celo2, RMS × 0.2), 3.356 (Muon), 3.368 (default Celo2) |
| GPT-3 XL, FineWeb, 10 B tokens | 1.3 B | stable, competitive with AdamW; VeLO fails to generalise |
| ViT on ImageNet, 50,000 steps, batch 512 | — | reaches VeLO's final loss in about half the steps; all optimizers overfit near 66% test accuracy |
| PPO on three Atari games | — | on par with tuned AdamW; VeLO stagnates |

- **Protocol:** seven learning rates log-spaced in [1e-5, 1e-3]; weight decay in {0, 0.1, 10}; linear warm-up
  over 5% of the steps and cosine decay to zero. Selected rates: 4.64e-4 (LM-30M), 2e-4 (GPT-2), 2e-5 (GPT-3),
  each with weight decay 0.1 [paper, Table 4]. AdamW's selected rates are 10 to 43 times higher on the same
  tasks (0.0198, 0.0048, 0.0002).
- **Cost stated:** about 1.3 × the runtime of Adam, from the orthogonalisation; memory about 5 × the parameters
  against 3 × for Adam.
- **Not evaluated:** convolutional networks, fine-tuning from pretrained weights, segmentation, or any dense
  prediction task. The paper trains from scratch throughout. Fine-tuning and segmentation are the gap this study
  fills. Convolutional networks are no longer a gap in the literature: the ELO paper later trained ResNet-50
  from scratch with Celo2 (§4.2).
- **Limitations stated:** runtime and memory overhead; the schedule is not learned; low-precision arithmetic is
  left for future work.

### 3.10 Cost measured in this study [measured]

On the ResNet18-UNet (14,328,209 parameters, 14,316,624 of them in the 31 tensors Celo2 updates), RTX 5070,
float32, deterministic ops (`paper/analysis/out/cost.csv`):

| | Celo2 | AdamW | Ratio |
|---|---|---|---|
| One optimizer update | 76.8 ms | 2.0 ms | 38 × |
| Optimizer state | 219.6 MiB (4.02 × the parameters) | 109.3 MiB (2.00 ×) | 2.0 × |
| Peak device memory of the update | 1,417 MiB | 467 MiB | 3.0 × |
| One 12,500-step run | 183.7 min | 170.6 min | 1.077 × |

The update alone is 38 times slower, but a whole training step is only 7.7% slower, because the forward and
backward passes dominate. The paper's "1.3 ×" is for its own tasks; ours is lower.

### 3.11 Behaviours found by reading the code [code, derived]

- **Factored statistics use other axes than the orthogonalisation.** Normalisation and orthogonalisation use
  the last two axes; `factored_dims` picks the two *largest*. On this model they agree for ordinary 3×3 and 1×1
  kernels and disagree for the 7×7 stem (kernel width × out) and the segmentation head (kernel width × in). The
  effect has not been measured.
- **Scale invariance.** Because inputs and output are RMS-normalised, multiplying all gradients of a tensor by a
  constant changes the update only through the ε terms (1e-8, 1e-9) and the ±0.1 and ±1000 clips.
- **No dependence on training progress,** so the same weights serve any training length; the schedule carries
  all of it.

## 4. ELO-Celo2

Sources: arXiv 2607.06772v5 [paper]; github.com/xiaol827/ELO at `f6744c9` and github.com/Belilovsky-Lab/pylo at
`d05c6c1` [code].

### 4.1 What ELO changes: the meta-training, nothing else

ELO ("Efficient Long-hOrizon learning") is a meta-training algorithm. Applied to Celo2's architecture it gives
ELO-Celo2. Its two parts [paper]:

1. **Resume buffer.** Ordinary meta-training restarts every inner problem from a random initialisation, so most
   compute goes to the early, easy steps. ELO stores inner-problem states (with their PES state) and resumes
   from them with probability P_B = 0.8, moving compute to the late, hard part of long unrolls. Used alone it
   destabilises meta-training.
2. **Progressive expert supervision.** An expert optimizer supervises the learned one: pure imitation first,
   then imitation alternating with the usual objective, then the usual objective alone. Direction and magnitude
   are supervised separately, weighted 0.7 and 0.3. The best expert depends on the architecture: Adam for the
   element-wise `small_fc`, **Muon for Celo2**.

Unchanged: the four tiny tasks, PES with truncation 50, 100,000 outer steps, task augmentation over
[0.001, 1000]. Cost: 0.231 s per outer step, 6 h 25 min on one H100, 23.8% more than their Celo2 run (0.187 s,
5 h 11 min) [paper, Table 2].

### 4.2 What the ELO paper reports [paper]

Top-1 accuracy, trained from scratch for 50,000 steps at batch 2048, mean ± standard deviation over 3 seeds:

| | ResNet-50, ImageNet-1K | ViT-B/16, ImageNet-1K | Average of six columns |
|---|---|---|---|
| AdamW | 75.81 ± 0.07 | 74.03 ± 0.11 | 72.90 |
| Celo2 | 75.76 ± 0.11 | 75.86 ± 0.05 | 73.64 |
| ELO-Celo2 | **76.11 ± 0.09** | **76.42 ± 0.28** | **74.24** |

- The ResNet-50 column is the only convolutional result for Celo2 or ELO-Celo2 (the Celo paper's evaluation
  set has small ConvNets, for Celo). There Celo2 does not beat AdamW (75.76 against 75.81) while ELO-Celo2
  does, by 0.30 points. **The article must not say that Celo2 was never run on a convolutional network.**
- Language models: ELO-Celo2 has the lowest validation loss on GPT-2 at 30 M and 124 M, below Muon; on GPT-3
  1.3 B Muon is best and ELO-Celo2 is ahead of Celo2 (figures only, no table).
- Learned optimizers needed **stronger data augmentation** than AdamW on ImageNet: under AdamW's tuned
  augmentation they overfit [paper, Fig. 6].
- Stated limitations: meta-trained on four tiny tasks only; generalises across model scales "less well" than
  strong hand-designed optimizers; all results are from training from scratch.

### 4.3 The recipe its authors evaluate it with [code: README commands]

`celo2_optax.py` in the ELO repository is byte-identical to the pinned one [measured: `diff`], so ELO-Celo2 at
training time is Celo2's forward pass with other weights and other settings:

| Setting | Celo2 arm (D13) | ELO-Celo2 arm (D40) | ELO meta-training |
|---|---|---|---|
| Weights | `amoudgl/celo2` | `DiamondXL/elo-celo2` | — |
| Element-wise gradient clip | ±1000, kernels only | ±1000, every parameter | ±1000 |
| Global-norm gradient clip | none | 1.0 | 1.0 |
| Bias-corrected features | no | yes | yes |
| 1-D parameters | AdamW (0.9, 0.95), bias-corrected, at 1 × η | AdamW (0.9, 0.95), bias-corrected, at **20 ×** η | Adam (0.9, 0.95), bias-corrected, at 20 × η |
| Weight decay | 0.1 | 0.1 | 0 |
| Learning rate in the paper | — | 3.16e-5 (ViT-B/16), 3.16e-4 (GPT-2 124M) | 0.001 |

Two things worth knowing:

- The recipe matches what the weights were meta-trained with. The config file
  (`config/learned_optimizer/elo_celo2.py`) defaults `bias_correction` and `adam_bias_correction` to False, with
  the comment "official celo2 meta-training: False", but the README's meta-training command sets both to True,
  as its two evaluation commands do. So ELO-Celo2 was meta-trained with clipping, bias correction and the 20×
  rate, and the official Celo2 without them.
- In the JAX code the 1-D Adam shares the Celo2 accumulators (momentum decay 0.9, RMS decay 0.95). That is
  numerically the same as a separate Adam with β = (0.9, 0.95), which is how this study builds it [derived].

### 4.4 How the three settings act [derived]

- **Bias correction** multiplies each accumulator by 1 / (1 − βᵗ). Every feature is then RMS-normalised, which
  cancels a constant factor, so the correction acts only where an ε is added before normalising:
  1/√(v + 1e-8), m/√(v + 1e-8) and the factored counterparts. It matters when v is not much larger than 1e-8:
  in the first steps and for small gradients.
- **Global-norm clipping to 1.0** makes gradients small on a large network. With 14.3 million parameters, a
  gradient of norm 1 has elements of typical size 1/√(14.3e6) ≈ 2.6e-4, so g² ≈ 7e-8 and the uncorrected second
  moment after one step is 0.05 · g² ≈ 3.5e-9, below the ε of 1e-8. So on this model the clip and the bias
  correction interact, and the ε terms are in play. This is a regime the Celo2 arm (no clip) is not in.
- **The 20× multiplier** applies to 11,585 of the 14,328,209 parameters (0.08%): BatchNorm scales and shifts
  and the head's bias. With bias-corrected Adam the first step of each is exactly 20 · η_t in size
  [measured: `tests/unit/test_elo_celo2.py`].

### 4.5 The weights [measured]

- `model.safetensors`, 2,596 bytes, 19 float32 tensors, 347 values; revision
  `3bb134297a0d48ef0c31546219cf1beff50b9866`; SHA-256
  `e2d9b3ed9a7454247aaeabe927ae4414904900baf44713a6ee8c6b730399f2cd`; Apache-2.0.
- **Names.** PyLO's converter writes `w0__i` → `w0.i`, `b0` → `b0`, `w(j+1)` → `dense_w.j`, `b(j+1)` →
  `dense_b.j`, copying each (in, out) tensor without transposing. `segstudy.optim.elo_celo2` applies the inverse.
- **A check that could not be made.** `DiamondXL/celo2`, which PyLO loads as "Celo2", is **not** the official
  `amoudgl/celo2` checkpoint under another name: the two files share no value, and the PyLO one has larger norms (1.5 to 10 times,
  depending on the tensor). It is presumably the ELO group's own Celo2 run (their Table 2 times one). So there is no
  second file to verify the name mapping numerically; it rests on the authors' converter.
- **Checkpoint averaging.** The paper's evaluations average the checkpoints of outer steps 97,500–100,000 ("soup").
  The model card is empty and does not say whether the published file is that average.
- **PyLO's defaults are not the paper's recipe.** `ELO_CELO2_naive` defaults to `adam_lr_mult = 1.0` and has no
  bias correction of the features; it clips to the global norm first and element-wise second (the JAX code does
  the reverse; the order matters only above ±1000).

## 5. How this study uses them

Same data, model, 12,500-step budget, schedule and weight decay for every arm; each arm's peak learning rate is
chosen by the same screen on fold 0 (D10).

| | AdamW | Celo2 | ELO-Celo2 |
|---|---|---|---|
| Status | primary arm, finished | primary arm, finished | added arm (D39), not yet run |
| Module | `optim/adamw.py` | `optim/celo2.py` | `optim/elo_celo2.py` |
| Selected learning rate | 1e-4 (D25) | 1e-5 (D24) | to be selected |
| Fold-0 validation micro Dice at that rate | 0.8715 | 0.8679 | — |
| Test micro Dice, mean ± sd over 5 folds | 0.8648 ± 0.0022 | 0.8616 ± 0.0019 | — |

- **Primary result:** Celo2 − AdamW = −0.0032 test micro Dice, 95% interval −0.0058 to −0.0005, paired by fold
  (`reports/coco_person/primary.csv`). Ensembles: −0.0019, bootstrap interval −0.0039 to +0.00002.
- **Celo2's best learning rate was the lowest of the grid** (1e-5; 3e-6 was run as the rule requires and scored
  lower), and its score fell at every step up the grid. The paper's selected rates for training from scratch are
  2e-5 to 4.6e-4. Fine-tuning a pretrained encoder with unit-RMS steps wants a much smaller rate.

## 6. For the article

**Safe to write** (each has a source above):

- Celo2 is a learned update rule: a 347-weight MLP applied to every element of every weight matrix, followed by
  Newton–Schulz orthogonalisation and RMS normalisation; one-dimensional parameters are updated by AdamW.
- Its weights were meta-trained by its authors in 4.5 GPU-hours on four 8×8 image-classification tasks with
  small MLPs, and are used here unchanged.
- Its authors evaluate it on language models up to 1.3 billion parameters, a Vision Transformer and
  reinforcement learning, all trained from scratch. Fine-tuning and segmentation are in none of the three
  papers. A convolutional network (ResNet-50, from scratch) appears only in the ELO paper.
- The learning rate, schedule and weight decay remain the user's to tune.
- ELO-Celo2 is the same update rule with weights obtained by a different meta-training algorithm; its paper
  reports gains over Celo2 on ImageNet (ResNet-50, ViT-B/16) and on GPT-2 and GPT-3 pre-training.

**Do not write:**

- "Hyperparameter-free" or "no tuning": true of Celo, not of Celo2.
- That Celo2 is "a learned Muon": the paper never says it, and Muon orthogonalises the momentum while Celo2
  orthogonalises the MLP's output.
- That ELO-Celo2 differs from Celo2 "only in its weights" *in this study*: the arms also differ in clipping,
  bias correction and the 1-D rate (§4.3).
- That any difference here is caused by the learned MLP: without a Muon or Celo2-base arm, the learned part and
  the orthogonalisation cannot be separated.
- That the 1.3 × runtime of the paper holds here: this study measured 1.077 × per run.

## 7. Sources and versions

| What | Where | Version read |
|---|---|---|
| Celo paper | arXiv 2501.12670 | v2, 19 Jun 2025 |
| Celo2 paper | arXiv 2602.19142 | v1, 22 Feb 2026 |
| ELO paper | arXiv 2607.06772 | v5, 10 Oct 2026 |
| Celo2 code | github.com/amoudgl/celo2, `celo2_optax.py` | commit `bb7fd56` (pinned in `pyproject.toml`) |
| Celo2 weights | Hugging Face `amoudgl/celo2`, `theta.state` | revision `cc0e7927…`, SHA-256 `3cc2eb5f…9159` |
| ELO code (JAX) | github.com/xiaol827/ELO | commit `f6744c9acd19974467ae7eeb5e49ff339aebfe42`, Apache-2.0 |
| ELO code (PyTorch) | github.com/Belilovsky-Lab/pylo | commit `d05c6c1e4f4d7c46a91828a0826c2699bfe48211` |
| ELO-Celo2 weights | Hugging Face `DiamondXL/elo-celo2`, `model.safetensors` | revision `3bb13429…`, SHA-256 `e2d9b3ed…f2cd` |

The Celo and ELO papers were read through the alphaXiv connector's page extraction, which returns the pages most
relevant to the questions asked, not always the whole paper. Numbers quoted from figures-only results are marked
"(figure)". Before a number from §2, §3.9 or §4.2 is printed in the article, check it against the PDF.

```bibtex
@article{huang2026elo,
  title   = {Efficient Long-Horizon Learning for Learned Optimization},
  author  = {Huang, Xiaolong and Th{\'e}rien, Benjamin and Harrison, James and Belilovsky, Eugene},
  journal = {arXiv preprint arXiv:2607.06772},
  year    = {2026}
}
```

The BibTeX of Celo, Celo2, PyLO and Muon is in `2026-10-17-celo2-facts-and-bibliography.md` §7.

## 8. Open questions

1. Is the published ELO-Celo2 file the average of the last checkpoints? (Ask the authors or compare with a
   re-run.)
2. Why does `DiamondXL/celo2` differ from `amoudgl/celo2`? Which one do the ELO paper's "Celo2" rows use?
3. How much of an ELO-Celo2 − Celo2 difference here would come from the recipe (clip, bias correction, 20×)
   and how much from the weights? A fourth run set, ELO weights under Celo2's recipe, would answer it.
4. Does the factored-axis mismatch on the stem and the head (§3.11) matter?

# Can Quant-ELO-Celo2 be meta-trained and run on the training PC? (2026-11-16)

A throwaway test before any real run of the Quant-ELO-Celo2 arm (ELO-Celo2 with a simulated 4-qubit layer in
its update network). Two questions: does the ELO authors' meta-training code run on the study's PC, and how
long would it take; and does the quantum update fit on the study's real model. Both answers are yes. Nothing
of the test is kept except this note; its folder on the PC (`~/segstudy/metatrain-spike/`) is outside the
study's checkout and can be deleted.

Short answer:

| Question | Answer |
|---|---|
| Does ELO's meta-training run on the PC? | Yes, with the README's install unchanged plus one missing package |
| Time for the authors' 100,000 outer steps | about 10 h for ELO-Celo2 as published; about 11.6 h with the quantum layer |
| Does the quantum update fit on the real model? | Yes; one update takes 189 ms against 39 ms for ELO-Celo2 |
| Same update in both environments? | Yes: largest difference 2 × 10⁻¹⁴ in float64 |

## 1. What ran

| | |
|---|---|
| Machine | the training PC: RTX 5070 (12 GB), Ryzen 7 9700X, WSL2 Ubuntu 24.04, NVIDIA driver 617.14; job queue empty, GPU idle |
| ELO code | github.com/xiaol827/ELO at `f6744c9`, not edited |
| Environment | the README's install script: Python 3.11.18, `jax[cuda12]==0.9.0`, the bundled `learned_optimization` |
| Study code | branch `feat/quant-elo-celo2` at `b18cb71`, copied to the PC as a git bundle (not pushed) |
| Runs | (a) ELO-Celo2, the README's meta-training command with `--num_outer_steps 2000`; (b) the quantum variant, the same command for 400 steps; (c) the update benchmark on the real model |

## 2. The meta-training environment

**JAX and CUDA.** `jax[cuda12]==0.9.0`, exactly as the README installs it, sees the RTX 5070 and computes on
it. The study's own JAX (0.12, CUDA 13) was not needed, so the meta-training runs in the authors' environment
without changes to it.

**Install.** The README's script works as written, with two additions:

- `importlib_resources` is not installed by the script but is needed by TensorFlow Datasets when it prepares
  a dataset (`ModuleNotFoundError: No module named 'importlib_resources'`); `uv pip install
  importlib_resources` fixes it.
- The dataset command of the README, `python -m big_vision.tools.download_tfds_datasets …`, has to be run
  from the folder `big_vision/` of the checkout, not from its root.

The script installs two packages from the head of their git repositories. On this day they resolved to optax
`a0355e2` and SOAP_JAX `a7c92f1`; other versions of note: Haiku 0.0.17, Flax 0.12.2, NumPy 2.4.6, TensorFlow
2.20.0, W&B 0.31.0. The four datasets (MNIST, Fashion-MNIST, CIFAR-10, SVHN) take 3.3 GB with their downloads;
the environment and the datasets together take 22 GB.

**The pinned `celo2-optax`.** `uv pip install "celo2-optax @ git+https://github.com/amoudgl/celo2@bb7fd56…"`
installs one package and changes nothing else in that environment. ELO's own copy of the file
(`src/learned_optimizers/celo2_optax.py`) is identical to the pinned one, text for text.

**Weights & Biases.** Not needed. With `WANDB_MODE=offline` the code runs without an account (the placeholder
entity `<NEED>` in `src/meta_train.py:157–190` is never sent anywhere). The environment variable `SCRATCH`
must be set: checkpoints go to `$SCRATCH/checkpoints/` (`src/helpers.py:270`).

## 3. Speed

| Run | Outer steps per second, after compilation | 100,000 steps |
|---|---|---|
| ELO-Celo2 as published | 2.74 (1,512 steps in 552 s) | about 10.1 h |
| Quantum variant | 2.39 (122 steps in 51 s) | about 11.6 h |

Before the first step, compilation took about 1.5 min for ELO-Celo2 and 2.5 min for the quantum variant. The authors report about
6.5 h on an H100. The GPU was at 45 to 70% use and held 11.3 GB, which is JAX reserving the card in advance,
not what the run needs. The quantum figure comes from a short run; the estimate can be off by an hour or so.

## 4. The loss in these short runs

Finite at every step in both runs. Not decreasing, and that says little: 2,000 steps are 2% of the schedule
and fall inside the 5,000-step learning-rate warm-up.

| Run | Meta-training loss, first steps | last steps |
|---|---|---|
| ELO-Celo2, 2,000 steps | 1.93 (steps 1–200) | 2.00 (steps 1,801–2,000) |
| Quantum variant, 400 steps | 2.000 (steps 1–100) | 1.984 (steps 301–400) |

One consequence for the real run: the meta-training loss of ELO is a blend of an imitation term (follow the
expert optimizer) and the task loss, and the blend changes during the run (`expert_wd_sp=7000`,
`expert_wd_ep=70000` in the README command). Its value at one step is therefore not comparable with its value
much later, so "the loss went down" is not a clean test of whether meta-training worked. The quantities that
are comparable over the run are logged separately (the task loss of the inner problems, `mean_loss`, and the
two imitation terms). There is also no published loss curve of the authors' own run to compare with.

*Correction, 2026-11-17:* the objective that is optimised is that blend, but the value the package logs as
"meta loss" is not: in the real run it equals the mean task loss of the four tasks at every step, so it is
comparable over the run (`docs/findings/2026-11-17-quant-elo-celo2-metatraining.md`, section 2).

## 5. Checkpoints

Read from the code and confirmed on disk:

- Every `save_iter = 500` outer steps (`config/meta_train/meta_train_base.py:4`), and at step 2,
  `save_checkpoint` (`src/helpers.py:265–311`) writes `$SCRATCH/checkpoints/<run id>_<name>/global_step<N>.pickle`.
- The file is a Python pickle of the weights tree, `{"ff_mod_stack": {"~": {19 tensors}}}`, 347 values, 2.5 kB.
- Only the newest file stays on disk: `save_checkpoint` deletes the older ones with `n_to_keep=1`, whatever
  `checkpoints_to_keep` says (`src/helpers.py:300–308`). The authors keep theirs on W&B. Offline, W&B only
  makes a link to the file, and the link is dead once the file is deleted.
- The authors' average of the last checkpoints (`build_checkpoint_soup`, `src/helpers.py:458–520`) downloads
  the files of steps 97,500 to 100,000 from W&B and takes their plain mean (`_average_pickled_pytrees`,
  `src/helpers.py:431–455`). That is six files: 97,500, 98,000, …, 100,000.

So an offline run must copy each checkpoint as it is written. The study's wrapper does that (below), and its
own averaging is the same plain mean.

## 6. Adding an optimizer class without editing the checkout

The class is chosen by `learned_optimizer_args.class_` of the configuration, looked up in a table written
inside the function `build_learned_optimizer` (`src/learned_optimizers/__init__.py:21–35`). The table cannot
be extended from outside, and `--optimizer` only names the run (`src/main.py:364`). The smallest way that
leaves the checkout untouched is to start `src/main.py` from a small wrapper script that replaces that
function, once it is imported, by one that also knows the new class. `metatrain/main_quant.py` does this; it
also copies every checkpoint into a `kept/` folder and writes the logged metrics to a text file, because
W&B's offline file is binary and W&B 0.31 no longer has a Python reader for it.

Checked by hand in the meta-training environment:

- `Quant_ELO_Celo2LOpt().init(key)` has 347 values, with `q_scale`, `q_offset`, `q_theta` and no `w1`;
- the optimizer it builds applies `QuantCelo2Transformation`;
- a plain `ELO_Celo2LOpt` built afterwards still uses the authors' `Celo2Transformation`;
- 400 outer steps through the wrapper: no error, finite loss, `global_step2.pickle` and
  `global_step400.pickle` in `kept/`, 400 rows in the metrics file; `git status` of the checkout is clean.

## 7. The same weights give the same update in both environments

The checkpoint of step 400 was converted to the study's weight file (SHA-256 `a1d812fc…70a2`).
`python -m quantlo.crosscheck write` then computed three updates of four tensors from it in float64 on the
CPU, once in the meta-training environment (JAX 0.9.0, Linux) and once in the study's (JAX 0.12.0.1, macOS).
The largest absolute difference is 2.1 × 10⁻¹⁴; the tolerance set for the real run is 10⁻⁹.

## 8. Cost of the quantum update on the real model

`python -m segstudy.bench --tree model` in a scratch clone of the branch on the PC, with the study's
environment: 200 timed updates of the whole ResNet18-UNet parameter tree after 20 untimed ones, each arm in
its own process. The quantum arm used untrained weights (`python -m quantlo.checkpoint init`); the time does
not depend on their values. The two ELO arms were measured twice, with the same result to within 0.3 ms.

| Arm | One update (ms, mean ± sd) | Optimizer state | Peak device memory |
|---|---|---|---|
| Celo2 | 37.8 ± 12.9 | 219.6 MB | 2,344 MB |
| ELO-Celo2 | 38.8 ± 9.5 | 219.6 MB | 2,344 MB |
| Quant-ELO-Celo2 | 189.0 ± 2.4 | 219.6 MB | 2,344 MB |

- **It fits.** The update runs on the full model with no change to the code. The fallback the design allowed
  (processing each tensor in pieces) is not needed.
- **It is about five times slower per update**: 150 ms more. Over the 12,500 steps of one training run that is
  about 31 min more, on top of the 185 min an ELO-Celo2 run took.
- The optimizer state is the same size because the circuit keeps nothing between steps.
- The peak memory is the same for the three arms, so it is set by something they share (most likely the
  model's initialisation in the same process), and only bounds the update's own need from above.

One thing does not match earlier records: the benchmark job of the report (`d2951e82`) measured 83.1 ms for
Celo2 and 91.7 ms for ELO-Celo2, about twice today's figures for the same code and model. The cause was not
looked for. The comparison above is within one session, so it does not depend on it; the absolute times do.

## 9. What this does not show

- That the quantum network can be meta-trained to a useful optimizer. 400 steps show that the machinery runs.
- Anything about segmentation quality.
- The memory of a full training step (model and optimizer together); the first screen run will show it.

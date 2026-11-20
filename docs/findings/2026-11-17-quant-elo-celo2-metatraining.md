# The meta-training of Quant-ELO-Celo2 (2026-11-17)

The update network of Quant-ELO-Celo2 (ELO-Celo2 with a simulated 4-qubit layer, D43) was meta-trained once,
with the ELO authors' code and settings, on the study's PC. This note records what ran, how the loss behaved,
which weight file the study uses and why, and what the run does not show. The machine-readable record is
`metatrain/runs/quant_elo_celo2/record.json`; the loss table is `loss.csv` beside it.

Short answer:

| Question | Answer |
|---|---|
| Did the run complete? | Yes: 100,000 outer steps in 11 h 34 min, no interruption, no error, no non-finite loss |
| Did the network learn? | Yes: on the four meta-training tasks it reaches about the same loss as the authors' published ELO-Celo2, and the same network before meta-training learns nothing (accuracy 0.17 against 0.70) |
| Which weights does the study use? | The mean of the last six checkpoints (`averaged.msgpack`, SHA-256 `5df17eb2…28d6`), as the authors do |
| Same update in both environments? | Yes: largest difference 9 × 10⁻¹⁵ in float64 (tolerance 10⁻⁹) |
| Does this say anything about segmentation? | No |

## 1. What ran

| | |
|---|---|
| Machine | the training PC: RTX 5070 (12 GB), Ryzen 7 9700X, WSL2 Ubuntu 24.04, NVIDIA driver 617.14; job queue empty |
| ELO code | github.com/xiaol827/ELO at `f6744c9`, not edited |
| Study code | a clean clone of branch `feat/quant-elo-celo2` at `3a241ea` |
| Environment | built by `metatrain/setup.sh`: Python 3.11, `jax[cuda12]==0.9.0`; versions in `metatrain/requirements.lock.txt` |
| Command | `bash metatrain/run_quant.sh 100000 quant_elo_celo2`: the README's ELO-Celo2 command with the quantum network (the differences are listed in `metatrain/README.md`) |
| Tasks | four classifiers with one hidden layer of 32 units on MNIST, Fashion-MNIST, CIFAR-10 and SVHN at 8 × 8 pixels, batch 64 |
| Seed | 0, the package's default (the README command sets none) |
| Start, end | 2026-11-16 21:49 to 2026-11-17 09:22 (local time) |

One run, started once. It took 0.415 s per outer step (2.40 steps per second) after 2.3 min of compilation; the
test of 2026-11-16 had predicted 11.6 h. The loss was finite at each of the 100,000 steps. A checkpoint was
kept at step 2 and at every 500 steps: 201 files.

## 2. The loss during the run

Means over the outer steps of each row (`loss.csv` has them per 100 steps, and per task):

| Outer steps | Task loss ("meta loss") | Direction-imitation term | Weight of the expert | Learning rate |
|---|---|---|---|---|
| 1 – 1,000 | 1.902 | 1.000 | 1.00 | 1.0 × 10⁻⁵ |
| 1,001 – 5,000 | 1.919 | 0.841 | 1.00 | 6.0 × 10⁻⁵ |
| 5,001 – 10,000 | 1.878 | 0.642 | 0.99 | 1.0 × 10⁻⁴ |
| 10,001 – 20,000 | 1.862 | 0.530 | 0.87 | 9.7 × 10⁻⁵ |
| 20,001 – 30,000 | 1.839 | 0.469 | 0.71 | 8.9 × 10⁻⁵ |
| 30,001 – 40,000 | 1.842 | 0.450 | 0.56 | 7.7 × 10⁻⁵ |
| 40,001 – 50,000 | 1.839 | 0.483 | 0.40 | 6.3 × 10⁻⁵ |
| 50,001 – 60,000 | 1.821 | 0.520 | 0.24 | 4.7 × 10⁻⁵ |
| 60,001 – 70,000 | 1.817 | 0.555 | 0.08 | 3.3 × 10⁻⁵ |
| 70,001 – 80,000 | 1.805 | 0.572 | 0.00 | 2.1 × 10⁻⁵ |
| 80,001 – 90,000 | 1.818 | 0.571 | 0.00 | 1.3 × 10⁻⁵ |
| 90,001 – 97,500 | 1.816 | 0.581 | 0.00 | 1.0 × 10⁻⁵ |
| 97,501 – 100,000 | 1.782 | 0.580 | 0.00 | 1.0 × 10⁻⁵ |

- **The task loss** went from 1.90 to about 1.80, slowly and with noise. It is the loss of the four small
  classifiers during short stretches of their training, with the network's weights perturbed by the gradient
  estimator and the tasks rescaled at random (`task_aug_scale_range`), so its absolute level is not the loss
  a trained classifier reaches (that is in section 3).
- **The direction-imitation term** (the package's cosine loss between the network's update and that of the
  expert, Muon; logged as `imt_cosine_loss`, it starts at 1.0 with untrained weights and is lower the closer
  the two directions are) fell from 1.00 to 0.45 while the expert weighed most, then rose to 0.58 as the expert's weight went to
  zero at step 70,000 and the network was trained on the task loss alone. That is the schedule the authors
  set, doing what it is meant to do.

**A correction to the note of 2026-11-16.** That note said the logged meta-training loss is a blend of the
imitation terms and the task loss, and therefore not comparable between early and late steps. The objective
that is optimised is such a blend; the value the package logs as "meta loss" is not. In this run it equals
the mean of the four tasks' task loss at every step (largest difference 2 × 10⁻⁷), so it is comparable over
the run. The stop condition written for the run before this was known (watch the imitation term; stop only
on a non-finite loss) was therefore stricter in what it watched than it needed to be. By the plan's original
condition (the loss at step 20,000 below its value at step 1,000) the run also passes: 1.86 against 1.90.

## 3. The two weight files, and how good they are

`metatrain/export_theta.py` wrote two files from the kept checkpoints:

| File | From | SHA-256 |
|---|---|---|
| `averaged.msgpack` | the mean of the checkpoints of steps 97,500, 98,000, …, 100,000 (six files), the authors' rule | `5df17eb2397e827cf608c035b5ca3f39aec1e703a7f18d455fada2bd191b28d6` |
| `last.msgpack` | the checkpoint of step 100,000 | `5ad6aedd74e70b56fb86584d6a07f319499333dce0a87a368148334eb608382b` |

**Evaluation.** The loss of section 2 cannot rank two weight files, so both were evaluated with the
package's own benchmark mode (`metatrain/eval_all.sh`): each of the four meta-training tasks is trained from
scratch for 2,000 steps (the length of an inner problem in meta-training) with the optimizer the weights
define, the settings of the meta-training command, batch 64, seeds 0, 1 and 2, the same for every file. The
authors' published ELO-Celo2 weights went through the same command as a reference. Means over the three
seeds; the test figures are on 10,000 test images at the end of the run:

| Task | Averaged: test loss / accuracy | Last: test loss / accuracy | Published ELO-Celo2: test loss / accuracy |
|---|---|---|---|
| MNIST | 0.343 / 0.894 | 0.342 / 0.894 | 0.296 / 0.907 |
| Fashion-MNIST | 0.546 / 0.801 | 0.549 / 0.801 | 0.525 / 0.808 |
| CIFAR-10 | 1.520 / 0.466 | 1.518 / 0.465 | 1.571 / 0.449 |
| SVHN | 1.175 / 0.652 | 1.187 / 0.649 | 1.302 / 0.616 |
| **Mean of the four** | **0.896 / 0.703** | 0.899 / 0.702 | 0.923 / 0.695 |
| Training loss, last 100 steps (mean of the four) | 0.861 | 0.864 | 0.879 |
| Training loss, mean over the 2,000 steps (mean of the four) | 1.080 | 1.081 | 1.065 |

- **Averaged against last.** The rule fixed before the run: the averaged file is used unless its loss is not
  finite or more than 2% above the last checkpoint's. It is 0.4% *below* on the training loss and 0.3% below
  on the test loss, so **the study uses `averaged.msgpack`**. The two files are nearly the same optimizer.
- **Against the published ELO-Celo2.** On the tasks both were meta-trained on, the quantum network is about
  as good an optimizer as the authors' classical one: a little better on CIFAR-10 and SVHN, a little worse on
  MNIST and Fashion-MNIST, and 3% lower in mean test loss (lower in each of the three seeds: 0.894, 0.886,
  0.909 against 0.912, 0.923, 0.936). It is not better on every quantity: the training loss averaged over the
  whole 2,000 steps, which is the closest of these to what meta-training minimises, is 1.4% *higher* for the
  quantum network (1.080 against 1.065), so it ends lower but gets there more slowly. Together this is the
  evidence that the meta-training worked. It is not a result of the study: three seeds, no interval, tasks
  the networks were trained on, and the two sets of weights come from different meta-training runs (D44).

**How far the weights moved.** Between the checkpoint of step 2 and that of step 100,000, no value of the
network changed by more than 0.29. The circuit's trainable angles (`q_theta`, drawn at random from [−π, π])
moved by 0.04 rad on average and 0.11 rad at most; the input scales and offsets of the circuit by at most
0.21 and 0.23; the weights of the classical first layer by 0.02 to 0.07 on average. So the meta-trained
circuit is, gate for gate, close to the random circuit it started as, and what was learned is a small
adjustment of all 347 values. That adjustment changed the behaviour clearly (the direction-imitation term
went from 1.00 to 0.45, section 2), and the floor below shows how much. How far the authors' published
weights are from their own start is not known.

**The floor: the same network before meta-training** (added 2026-11-19). The checkpoint of step 2, which is
the random initialisation after two outer steps at a learning rate still near zero, went through the same
command, the same tasks and the same three seeds:

| Task | Untrained (step 2): test loss / accuracy | Meta-trained (averaged): test loss / accuracy |
|---|---|---|
| MNIST | 2.288 / 0.144 | 0.343 / 0.894 |
| Fashion-MNIST | 2.237 / 0.188 | 0.546 / 0.801 |
| CIFAR-10 | 93.96 / 0.132 | 1.520 / 0.466 |
| SVHN | 2.257 / 0.199 | 1.175 / 0.652 |
| Mean accuracy of the four | 0.166 | 0.703 |

With the untrained network nothing is learned: three tasks stay at the loss of a classifier that guesses
(ln 10 = 2.30) and CIFAR-10 diverges, in every seed. The recipe around the network (the clipping, the
orthogonalisation, the unit-RMS step, AdamW on the 1-D parameters) does not make an optimizer on its own;
what does is the meta-training, small as its change of the 347 values is.

## 4. The same weights give the same update in both environments

`python -m quantlo.crosscheck` computed three updates of four tensors from each file in float64 on the CPU,
once in the meta-training environment (JAX 0.9.0, Linux) and once in the study's (JAX 0.12.0.1, macOS):

| File | Largest absolute difference | Tolerance |
|---|---|---|
| `averaged.msgpack` | 9.1 × 10⁻¹⁵ | 10⁻⁹ |
| `last.msgpack` | 9.8 × 10⁻¹⁵ | 10⁻⁹ |

The float32 difference was not recorded: the tool refuses to run without float64, by design. The design of
the arm asked for that number as a record only (the check that gates the file is the float64 one above); it
is a known omission (D45). The comparison tool was made stricter after this run: it now also refuses a value
that is not finite and tensors of different shapes. Both files pass the stricter check with the same figures.

## 5. What is kept, and where

Everything a later release of the weights needs is kept in two places: on the training PC
(`~/segstudy/metatrain/release/`) and, off the PC, in the author's working copy
(`metatrain/runs/quant_elo_celo2/archive/`, not committed). The SHA-256 of each archive is in `record.json`.

| Archive | Holds |
|---|---|
| `quant_elo_celo2_metatraining_2026-11-17.tar.gz` (12 MB) | the 201 kept checkpoints, the final state of the meta-trainer, both weight files, `starts.txt`, the run log, the package versions, the setup log |
| `quant_elo_celo2_metrics.jsonl.gz` (101 MB) | every logged quantity of every outer step |
| `quant_elo_celo2_eval_2026-11-17.tar.gz` | the 36 evaluation runs and their summary, the cross-check files, `loss.csv` |
| `quant_elo_celo2_eval_floor_2026-11-19.tar.gz` | the 12 evaluation runs of the untrained checkpoint and the summary with them |

The originals stay on the PC under `~/segstudy/metatrain/` (`scratch/`, `runs/`). Nothing has been published.

## 6. What this does not show, and what was not done

- **Anything about segmentation.** The evaluation of section 3 is on the meta-training tasks. Whether the
  optimizer transfers to the study's task is what the arm's runs are for.
- **One meta-training run.** How much the result varies from run to run is not measured.
- **No classical control.** ELO-Celo2 was not meta-trained here; the reference of section 3 is the authors'
  published file, which also differs by machine, software versions and run (D44).
- **The evaluation has three seeds and no interval.** It was sized to choose between two files and to see
  that the meta-training worked, not to rank the quantum network against the classical one.
- **The absolute times of the update on the real model** still disagree between the two measurements noted
  on 2026-11-16 (39 ms in a scratch session, 92 ms in the report's benchmark job for ELO-Celo2); not looked
  into here.

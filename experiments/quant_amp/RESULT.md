# Quant-Amp-ELO-Celo2: result of the exploratory test (2026-12-02)

An exploratory test of the author, kept apart from the study (decision D51). It is **not** in the article and
no segmentation run was made. This note says what was run, what came out, and what the result can and cannot
say.

Where the numbers come from: this test's numbers are in `runs/quant_amp_elo_celo2/record.json` or are printed
by `report.py` from the files of that folder. The numbers of Quant-ELO-Celo2 and of the published ELO-Celo2
were **not run again**: their means are in the study's `metatrain/runs/quant_elo_celo2/record.json`, and their
values per task and per seed were read from the archive of the evaluation runs of November (the author's
working copy, not committed; its SHA-256 are in that record). The segmentation result of Quant-ELO-Celo2 is in
`docs/findings/2026-11-19-quant-elo-celo2-result.md`.

## What was run

The update network of ELO-Celo2 with its second hidden layer (72 values, ReLU) replaced by one circuit on four
qubits, defined and executed by PennyLane (`default.qubit`, exact expectation values):

    0: ─╭|Ψ⟩──H──RY(θ0)─╭●───────╭X─┤ <Z0> <Z0Z1>
    1: ─├|Ψ⟩──H──RY(θ1)─╰X─╭●────│──┤ <Z1> <Z1Z2>
    2: ─├|Ψ⟩──H──RY(θ2)────╰X─╭●─│──┤ <Z2> <Z2Z3>
    3: ─╰|Ψ⟩──H──RY(θ3)───────╰X─╰●─┤ <Z3> <Z3Z0>

The eight inputs and a constant 1 are loaded as amplitudes (|Ψ⟩), then a Hadamard on each qubit, one layer of
four trainable rotations, the ring of CNOTs, and eight expectation values. The layer has **4** trainable values
and the network **279** (ELO-Celo2 and Quant-ELO-Celo2: 347).

The network was meta-trained once, from a random initialisation, with the code and the ELO-Celo2 command of the
ELO authors (commit `f6744c9`, as for Quant-ELO-Celo2): 100,000 outer steps on the four classification tasks
of 8 × 8 images, on the RTX 5070.

| | |
|---|---|
| Outer steps | 100,000 of 100,000, no interruption |
| Non-finite values in the log | none (all 100,000 lines read) |
| Time | 14 h 23 min; 0.517 s per outer step without the compilation (Quant-ELO-Celo2: 11 h 34 min, 0.415 s) |
| Meta-training loss, steps 1 to 1,000 | 1.8954 |
| Meta-training loss, steps 97,501 to 100,000 | 1.7813 |
| Largest change of an angle θ over meta-training | 0.165 rad |
| Largest change of any value of the network | 0.305 |

The record of Quant-ELO-Celo2 gives 1.9018 and 1.7821 for the same two windows. The means over 100 outer steps
scatter between about 1.55 and 2.2 (the curve below), so these figures do not separate the two runs.

![Meta-training loss, means over windows of 100 outer steps](runs/quant_amp_elo_celo2/curve.png)

## Result on the four meta-training tasks

Each task trained for 2,000 steps with the meta-trained optimizer, seeds 0, 1 and 2; means over the four tasks
and the three seeds (`report.py table`). The last three rows are the numbers the study recorded in November.

| Weights | Train loss, last 100 steps | Mean train loss | Test loss | Test accuracy |
|---|---|---|---|---|
| Quant-Amp-ELO-Celo2, averaged (this test) | 0.8939 | 1.0986 | 0.9291 | 0.6924 |
| Quant-Amp-ELO-Celo2, last (this test) | 0.8941 | 1.0980 | 0.9264 | 0.6945 |
| Quant-Amp-ELO-Celo2, untrained (this test) | 2.3613 | 2.0095 | 2.4439 | 0.4922 |
| Quant-ELO-Celo2, averaged (recorded 2026-11, not re-run) | 0.8607 | 1.0802 | 0.8960 | 0.7031 |
| ELO-Celo2, published weights (recorded 2026-11, not re-run) | 0.8788 | 1.0651 | 0.9234 | 0.6947 |
| Quant-ELO-Celo2, untrained (recorded 2026-11, not re-run) | 24.9873 | 10.7816 | 25.1842 | 0.1659 |

The weights used are **averaged**, by the study's rule (averaged, unless its loss is not finite or more than 2%
above that of last): its training loss of the last 100 steps equals that of last to 0.02%, and its test loss is
0.3% above.

Final test accuracy per task, with the range over the three seeds of the mean of the tasks
(`report.py by-task`):

| Weights | cifar10 | fashionmnist | mnist | svhn | Mean of tasks | Range of that mean over seeds |
|---|---|---|---|---|---|---|
| Quant-Amp-ELO-Celo2, averaged (this test) | 0.4552 | 0.7968 | 0.8904 | 0.6271 | 0.6924 | 0.6884 to 0.6954 (3 seeds) |
| Quant-Amp-ELO-Celo2, last (this test) | 0.4561 | 0.7972 | 0.8894 | 0.6353 | 0.6945 | 0.6924 to 0.6958 (3 seeds) |
| Quant-Amp-ELO-Celo2, untrained (this test) | 0.2645 | 0.7124 | 0.8262 | 0.1655 | 0.4922 | 0.4768 to 0.5054 (3 seeds) |
| Quant-ELO-Celo2, averaged (archived runs of 2026-11) | 0.4657 | 0.8012 | 0.8942 | 0.6515 | 0.7031 | 0.6982 to 0.7073 (3 seeds) |
| ELO-Celo2, published weights (archived runs of 2026-11) | 0.4489 | 0.8077 | 0.9066 | 0.6157 | 0.6947 | 0.6894 to 0.6980 (3 seeds) |
| Quant-ELO-Celo2, untrained (archived runs of 2026-11) | 0.1322 | 0.1884 | 0.1443 | 0.1985 | 0.1659 | 0.1611 to 0.1684 (3 seeds) |

**The seeds are the same problems as in November.** For each task and seed, the training loss at step 0,
before any update, equals that of the archived runs in 12 of 12 cases, so a difference "with seed k" compares
the same initial weights and the same batches. This holds for the evaluation above, made after a correction:
in a first evaluation the seeds were not the same problems (see the last section).

## What the numbers show

- **The meta-training changed the optimizer.** Before meta-training this network reached a test accuracy of
  0.4922; after it, 0.6924.
- **Against Quant-ELO-Celo2 (three rounds of angle rotations, 72 values in the layer): lower.** Test accuracy
  0.6924 against 0.7031, a difference of −0.0107. The mean of the tasks is lower with each of the three seeds
  (−0.0084, −0.0141, −0.0097) and the mean of the seeds is lower on each of the four tasks; of the 12
  task-and-seed cells, 11 are lower and 1 is higher. The test loss and both training losses are higher as
  well.
- **Against the published ELO-Celo2 (the classical layer, 72 values): slightly lower in accuracy, higher
  training loss.** Test accuracy 0.6924 against 0.6947, a difference of −0.0024; the mean of the tasks is
  lower with each of the three seeds, by little (−0.0026, −0.0036, −0.0009), and of the 12 task-and-seed
  cells 6 are higher and 6 lower. It is higher on CIFAR-10 and SVHN and lower on MNIST and Fashion-MNIST. Its
  training losses are higher (0.8939 against 0.8788 for the last 100 steps, 1.0986 against 1.0651 over the
  whole run).
- **The two untrained networks are not the same floor.** This network before meta-training scored 0.4922,
  the Quant-ELO-Celo2 network before meta-training 0.1659. The test does not say why; the gain from
  meta-training of the two is therefore not comparable.

## What the result can and cannot say

- The circuit has 4 trainable values where the layer it replaces has 72: the comparison with Quant-ELO-Celo2
  and ELO-Celo2 is not matched in parameters.
- With the loading fixed, the eight outputs are a fixed quadratic function of the normalised input, turned by
  four angles; there is no trainable encoding.
- **The three seeds are seeds of the evaluation, not of the meta-training.** They change the initial weights
  and the batches of the task being trained. Each optimizer was meta-trained once, so every difference above is
  a difference between two single sets of weights; how much another meta-training run would change them was
  not measured. Within this test, the averaged and the last weights of the same run, which differ by at most
  0.003 in any value, differ by 0.0021 in accuracy: that is the size of the whole difference to ELO-Celo2 and a
  fifth of the difference to Quant-ELO-Celo2.
- The evaluation is on the four tasks the optimizer was meta-trained on: it shows whether the meta-training
  worked, not how the optimizer does on segmentation. For Quant-ELO-Celo2 the same check was favourable (0.7031
  against 0.6947 for ELO-Celo2) and its segmentation result was 0.0044 Dice below ELO-Celo2.
- Simulation only. Loading 16 amplitudes on quantum hardware needs a state-preparation circuit of its own.
- The ELO code is the pinned `f6744c9`, as for Quant-ELO-Celo2, without the fix of the gradient estimator of
  `5af631c`.
- The rows of November ran in the first meta-training environment and this test in the second (the same
  packages plus PennyLane).

## What a next step would cost (not started; the author's decision)

Taking this optimizer to segmentation means the study's protocol: a learning-rate screen on fold 0 (six runs),
five cross-validation runs and one evaluation on the test set. A Quant-ELO-Celo2 run took 216 minutes (the
article's cost table, `paper/analysis/out/cost.csv` of the main checkout); the time of a run with this circuit
was **not measured**. Before the first run it needs: the layer inside the study's environment (JAX 0.12, where
PennyLane 0.45.1 worked in a sketch with a one-line shim), a new arm with its own tests, and a measurement of
the update time on the 14.3 million parameters of the segmentation model.

## A correction made after the first evaluation

A first set of 36 evaluation runs (kept as `eval_first_unpaired.tar.gz`, not used) gave almost the same means
(test accuracy 0.6929 for averaged, 0.6951 for last, 0.4959 for untrained), but its seeds were not the same
problems as November's: the training loss at step 0 differed in all 12 cases. The cause was in this test's
code. PennyLane's simulator device, when no seed is given, seeds itself from NumPy's global random generator,
which draws one number from it when the layer is imported and so shifts the random stream of the program that
loads it. The device now has its own seed (`src/quantamp/layer.py`, with a test that importing and running the
layer leaves the global generator untouched); the outputs of the layer are unchanged. The evaluation was then
run again, and the result above is that second evaluation.

The same draw happened in the meta-training run, whose "seed 0" is therefore not the random stream of
Quant-ELO-Celo2's seed 0. The run is valid; this is one more difference between two single runs. **For a
segmentation run the correction matters more:** the study pairs its optimizers by fold, with the same initial
decoder weights, batches and augmentations, and an optimizer that shifts the random stream would break that
pairing.

## Files

| File | What it is |
|---|---|
| `runs/quant_amp_elo_celo2/record.json` | the run: machine, commits, command, times, weights and their SHA-256, evaluation |
| `runs/quant_amp_elo_celo2/starts.txt` | written by `run_amp.sh` at the start |
| `runs/quant_amp_elo_celo2/metrics_windows.jsonl` | the log as means over 100 outer steps (`report.py windows`) |
| `runs/quant_amp_elo_celo2/curve.png` | the meta-training loss (`report.py curve`) |
| `runs/quant_amp_elo_celo2/eval_summary.json`, `eval.tar.gz` | the summary and the 36 evaluation runs |
| `runs/quant_amp_elo_celo2/eval_first_unpaired.tar.gz` | the first 36 evaluation runs, whose seeds were not November's (not used) |
| `runs/quant_amp_elo_celo2/weights/` | the three weight files; **not committed** (the repository ignores `weights/`, and the weights are not published) |

Outside the repository, in the author's working copy: `metatrain/runs/quant_amp_elo_celo2/archive/` holds the
weights and the full log of the run (582 MB unpacked), with their SHA-256.

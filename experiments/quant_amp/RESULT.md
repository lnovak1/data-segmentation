# Quant-Amp-ELO-Celo2: result of the exploratory test (2026-12-02)

An exploratory test of the author, kept apart from the study (decision D51). It is **not** in the article and
no segmentation run was made. This note says what was run, what came out, and what the result can and cannot
say. Every number below is in `runs/quant_amp_elo_celo2/record.json` or is printed by `report.py` from the
files of that folder.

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
| Time | 14 h 23 min, 0.518 s per outer step (Quant-ELO-Celo2: 11 h 34 min, 0.415 s) |
| Meta-training loss, steps 1 to 1,000 | 1.8954 (Quant-ELO-Celo2: 1.9018) |
| Meta-training loss, steps 97,501 to 100,000 | 1.7813 (Quant-ELO-Celo2: 1.7821) |
| Largest change of an angle θ over meta-training | 0.165 rad |
| Largest change of any value of the network | 0.305 |

![Meta-training loss, means over windows of 100 outer steps](runs/quant_amp_elo_celo2/curve.png)

## Result on the four meta-training tasks

Each task trained for 2,000 steps with the meta-trained optimizer, seeds 0, 1 and 2; means over the four tasks
and the three seeds (`report.py table`). The last three rows were **not run again**: they are the numbers the
study recorded in November.

| Weights | Train loss, last 100 steps | Mean train loss | Test loss | Test accuracy |
|---|---|---|---|---|
| Quant-Amp-ELO-Celo2, averaged (this test) | 0.8900 | 1.0954 | 0.9279 | 0.6929 |
| Quant-Amp-ELO-Celo2, last (this test) | 0.8871 | 1.0943 | 0.9216 | 0.6951 |
| Quant-Amp-ELO-Celo2, untrained (this test) | 2.0458 | 1.9226 | 2.1384 | 0.4959 |
| Quant-ELO-Celo2, averaged (recorded 2026-11, not re-run) | 0.8607 | 1.0802 | 0.8960 | 0.7031 |
| ELO-Celo2, published weights (recorded 2026-11, not re-run) | 0.8788 | 1.0651 | 0.9234 | 0.6947 |
| Quant-ELO-Celo2, untrained (recorded 2026-11, not re-run) | 24.9873 | 10.7816 | 25.1842 | 0.1659 |

The weights used are **averaged**, by the study's rule (averaged, unless its loss is not finite or more than 2%
above that of last): its training loss of the last 100 steps is 0.3% above that of last, its test loss 0.7%.

Final test accuracy per task, with the range over the three seeds of the mean of the tasks
(`report.py by-task`; the rows of November are read from the archived runs of that month):

| Weights | cifar10 | fashionmnist | mnist | svhn | Mean of tasks | Range of that mean over seeds |
|---|---|---|---|---|---|---|
| Quant-Amp-ELO-Celo2, averaged (this test) | 0.4529 | 0.7968 | 0.8913 | 0.6305 | 0.6929 | 0.6926 to 0.6932 (3 seeds) |
| Quant-Amp-ELO-Celo2, last (this test) | 0.4566 | 0.7973 | 0.8909 | 0.6357 | 0.6951 | 0.6928 to 0.6970 (3 seeds) |
| Quant-Amp-ELO-Celo2, untrained (this test) | 0.2656 | 0.7144 | 0.8301 | 0.1734 | 0.4959 | 0.4846 to 0.5065 (3 seeds) |
| Quant-ELO-Celo2, averaged (archived runs of 2026-11) | 0.4657 | 0.8012 | 0.8942 | 0.6515 | 0.7031 | 0.6982 to 0.7073 (3 seeds) |
| ELO-Celo2, published weights (archived runs of 2026-11) | 0.4489 | 0.8077 | 0.9066 | 0.6157 | 0.6947 | 0.6894 to 0.6980 (3 seeds) |
| Quant-ELO-Celo2, untrained (archived runs of 2026-11) | 0.1322 | 0.1884 | 0.1443 | 0.1985 | 0.1659 | 0.1611 to 0.1684 (3 seeds) |

## What the numbers show

- **The meta-training changed the optimizer.** Before meta-training this network reached a test accuracy of
  0.4959; after it, 0.6929.
- **Against Quant-ELO-Celo2 (three rounds of angle rotations, 72 values in the layer): lower.** Test accuracy
  0.6929 against 0.7031, a difference of −0.0103. It is lower on each of the four tasks and with each of the
  three seeds (−0.0112, −0.0141, −0.0054), and the two ranges over seeds do not overlap. The test loss and both
  training losses are higher as well.
- **Against the published ELO-Celo2 (the classical layer, 72 values): about the same accuracy, higher training
  loss.** Test accuracy 0.6929 against 0.6947, a difference of −0.0019, with one seed above and two below
  (−0.0054, −0.0036, +0.0034), and a range over seeds that lies inside that of ELO-Celo2. It is higher on
  CIFAR-10 and SVHN and lower on MNIST and Fashion-MNIST. Its training losses are higher (0.8900 against
  0.8788 for the last 100 steps, 1.0954 against 1.0651 over the whole run).
- **The two untrained networks are not the same floor.** This network before meta-training scored 0.4959,
  the Quant-ELO-Celo2 network before meta-training 0.1659. The test does not say why; the gain from
  meta-training of the two is therefore not comparable.

## What the result can and cannot say

- The circuit has 4 trainable values where the layer it replaces has 72: the comparison with Quant-ELO-Celo2
  and ELO-Celo2 is not matched in parameters.
- With the loading fixed, the eight outputs are a fixed quadratic function of the normalised input, turned by
  four angles; there is no trainable encoding.
- One meta-training run, evaluated on the four tasks it was trained on, with three seeds: it shows whether the
  meta-training worked, not how the optimizer does on segmentation. For Quant-ELO-Celo2 the same check was
  favourable (0.7031 against 0.6947 for ELO-Celo2) and its segmentation result was 0.0044 Dice below ELO-Celo2.
- Simulation only. Loading 16 amplitudes on quantum hardware needs a state-preparation circuit of its own.
- The ELO code is the pinned `f6744c9`, as for Quant-ELO-Celo2, without the fix of the gradient estimator of
  `5af631c`.
- The rows of November ran in the first meta-training environment and this test in the second (the same
  packages plus PennyLane); they were not run again here.

## What a next step would cost (not started; the author's decision)

Taking this optimizer to segmentation means the study's protocol: a learning-rate screen on fold 0 (six runs),
five cross-validation runs and one evaluation on the test set. A Quant-ELO-Celo2 run took 216 minutes; the time
of a run with this circuit was **not measured**. Before the first run it needs: the layer inside the study's
environment (JAX 0.12, where PennyLane 0.45.1 worked in a sketch with a one-line shim), a new arm with its own
tests, and a measurement of the update time on the 14.3 million parameters of the segmentation model.

## Files

| File | What it is |
|---|---|
| `runs/quant_amp_elo_celo2/record.json` | the run: machine, commits, command, times, weights and their SHA-256, evaluation |
| `runs/quant_amp_elo_celo2/starts.txt` | written by `run_amp.sh` at the start |
| `runs/quant_amp_elo_celo2/metrics_windows.jsonl` | the log as means over 100 outer steps (the full log, 582 MB, is on the training PC) |
| `runs/quant_amp_elo_celo2/curve.png` | the meta-training loss (`report.py curve`) |
| `runs/quant_amp_elo_celo2/eval_summary.json`, `eval.tar.gz` | the summary and the 36 evaluation runs |
| `runs/quant_amp_elo_celo2/weights/` | the three weight files; **not committed** (the repository ignores `weights/`, and the weights are not published) |

# Quant-Amp-ELO-Celo2: amplitude loading, run by PennyLane

It began as an **exploratory test, kept apart from the study** (decision D51 in `docs/decisions.md`). Since
2026-12-02 its optimizer is **the fifth arm of the study** (`quant_amp_elo_celo2`, decisions D54 to D56): it went
through the same screen, cross-validation and single test evaluation as the other four, it is in the report
(`reports/coco_person/`) and in the six-page article (`paper_6p/`, D58), but not in the full article (`paper/`).
Its test result: 0.0040 Dice below ELO-Celo2, 95% interval [−0.0064, −0.0017], so no gain (D58).

The package `quantamp` lives in the repository's `src/quantamp/`, used by this environment and by the study's,
and the study's side is `src/segstudy/optim/quant_amp_elo_celo2.py`. This folder keeps the meta-training
scripts, the records of the run and the result on the meta-training tasks.

## What it tests

The author's hypothesis: in ELO-Celo2's update network, the quantum layer should receive its eight inputs
**at once**, loaded as amplitudes, then pass a **Hadamard** and **one** layer of trainable rotations, instead of
receiving them in sequence over three re-uploading rounds as in Quant-ELO-Celo2. The circuit is **defined and
executed by PennyLane**.

```
0: ─╭|Ψ⟩──H──RY(θ0)─╭●───────╭X─┤ <Z0> <Z0Z1>
1: ─├|Ψ⟩──H──RY(θ1)─╰X─╭●────│──┤ <Z1> <Z1Z2>
2: ─├|Ψ⟩──H──RY(θ2)────╰X─╭●─│──┤ <Z2> <Z2Z3>
3: ─╰|Ψ⟩──H──RY(θ3)───────╰X─╰●─┤ <Z3> <Z3Z0>
```

- **|Ψ⟩**: the 16 amplitudes of the four qubits are `[h0 … h7, 1, 0, 0, 0, 0, 0, 0, 0]`, normalised. The
  constant 1 keeps the size of h (otherwise h and 10·h give the same state) and makes h = 0, which the ReLU
  before the layer produces, a valid state.
- **H** on each qubit, then **R_Y(θq)**: 4 trainable values. Then the ring of CNOTs of Quant-ELO-Celo2.
- **Read-out**: ⟨Z⟩ of each qubit and ⟨ZZ⟩ of each neighbouring pair, exact (no shots), 8 values in [−1, 1].
- The update network has 248 + 4 + 27 = **279** values (347 for ELO-Celo2 and Quant-ELO-Celo2).

## Files

| Where | What |
|---|---|
| `../../src/quantamp/layer.py` | The circuit as a PennyLane QNode, and the layer that applies it to every parameter entry. |
| `../../src/quantamp/transformation.py` | ELO-Celo2's update network with that layer (a copy of the reference's forward pass, checked bit for bit). |
| `../../src/quantamp/checkpoint.py` | Initial weights, the check that a weight tree is this network's, the mean of checkpoints. |
| `tests/` | The circuit against explicit 16 × 16 matrices; the network; the weights; the commands against the study's. |
| `metatrain/env.sh`, `setup.sh` | The second environment on the PC: the first one's packages plus PennyLane. |
| `metatrain/run_amp.sh`, `main_amp.py`, `amp_lopt.py` | Meta-training: the study's command for Quant-ELO-Celo2 with the new optimizer class. |
| `metatrain/export_theta.py`, `eval_checkpoint.sh`, `eval_all.sh` | Weights from checkpoints; the evaluation on the four meta-training tasks. |
| `runs/` | The records copied back from the PC. |

Read from the study and never edited: `metatrain/main_quant.py` (kept checkpoints, metrics file),
`metatrain/run_quant.sh` and `metatrain/eval_checkpoint.sh` (the commands, compared by `tests/test_commands.py`),
`metatrain/eval_summary.py`, `metatrain/runs/quant_elo_celo2/record.json` (the numbers compared with).

## How to run

On the Mac (tests):

```bash
cd experiments/quant_amp && uv sync && uv run pytest
```

On the training PC, in a clean clone of the branch, with the study's job queue empty and the first meta-training
environment in `~/segstudy/metatrain` (which is only read):

```bash
bash experiments/quant_amp/metatrain/setup.sh                 # the second environment, ~/segstudy/metatrain-amp
bash experiments/quant_amp/metatrain/run_amp.sh 200 smoke     # smoke run: time per outer step
bash experiments/quant_amp/metatrain/run_amp.sh               # 100,000 outer steps, inside tmux
```

Then, in that environment (`source experiments/quant_amp/metatrain/env.sh`):

```bash
KEPT=~/segstudy/metatrain-amp/scratch/checkpoints/*_Quant_Amp_ELO_Celo2LOpt_quant_amp_elo_celo2/kept
python experiments/quant_amp/metatrain/export_theta.py W/averaged.pickle $KEPT/global_step{97500,98000,98500,99000,99500,100000}.pickle
python experiments/quant_amp/metatrain/export_theta.py W/last.pickle $KEPT/global_step100000.pickle
python experiments/quant_amp/metatrain/export_theta.py W/untrained.pickle $KEPT/global_step<first kept>.pickle
bash experiments/quant_amp/metatrain/eval_all.sh W
python metatrain/eval_summary.py ~/segstudy/metatrain-amp/runs/eval eval_summary.json
```

## What the result can and cannot say

- The circuit has 4 trainable values where the layer it replaces has 72: the comparison with Quant-ELO-Celo2
  and ELO-Celo2 is not matched in parameters.
- With the loading fixed, the eight outputs are a fixed quadratic function of the normalised input, turned by
  four angles; there is no trainable encoding.
- One meta-training run, evaluated on the four tasks it was trained on: it shows whether the meta-training
  worked, not how the optimizer does on segmentation.
- Simulation only. Loading 16 amplitudes on quantum hardware needs a state-preparation circuit of its own.
- The ELO code is the pinned f6744c9, as for Quant-ELO-Celo2, without the PES fix of 5af631c (D50).

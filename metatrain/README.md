# Meta-training Quant-ELO-Celo2

The update network of Quant-ELO-Celo2 has a quantum layer where ELO-Celo2 has a classical one, so it cannot use
ELO-Celo2's published weights: its 347 values have to be learned again. This folder does that with **the ELO
authors' own code and settings** (github.com/xiaol827/ELO at commit `f6744c9`), so that the only thing that
differs from how ELO-Celo2's weights were made is the network.

Meta-training does not use the study's data. The network learns to optimise four tiny image classifiers
(MNIST, Fashion-MNIST, CIFAR-10, SVHN at 8 × 8 pixels), as ELO-Celo2 did. Segmenting people with a U-Net is
then a task it has never seen, for both.

Nothing here runs in the study's Python environment. The ELO code needs its own (Python 3.11, JAX 0.9 with
CUDA 12, TensorFlow for the data), built by `setup.sh` outside the repository.

## Files

| File | What it is |
|---|---|
| `setup.sh` | Builds the environment: the ELO checkout at the pinned commit, its packages, the four datasets. Run once. |
| `env.sh` | The folders and variables of a run; sourced by the two scripts. |
| `run_quant.sh` | The meta-training command of the ELO README, with the quantum network. |
| `main_quant.py` | Starts the authors' `src/main.py` unchanged and adds, from outside, what a command line cannot: the new optimizer class, checkpoints that stay on disk, the metrics as a text file. |
| `quant_lopt.py` | `Quant_ELO_Celo2LOpt`: the authors' `ELO_Celo2LOpt` with the network replaced by `quantlo.transformation.QuantCelo2Transformation`. |
| `export_theta.py` | Turns checkpoints into the study's weight file (the mean of several, or one). |
| `eval_checkpoint.sh`, `eval_all.sh`, `eval_summary.py` | Evaluate weights with the package's own benchmark mode: train each of the four meta-training tasks for 2,000 steps, three seeds, for the averaged file, the last checkpoint and the authors' published ELO-Celo2 weights (a reference); then summarise. |
| `requirements.lock.txt` | The package versions that ran, for the record and as constraints of `setup.sh`. |

The network itself is in `src/quantlo/` (package `quantlo`), shared with the study: the meta-training
environment imports it through `PYTHONPATH`.

## How to run

On the training PC, in a clean checkout of this repository, with the study's job queue empty:

```bash
bash metatrain/setup.sh                      # about 15 min the first time; 16 GB in ~/segstudy/metatrain
bash metatrain/run_quant.sh 200 smoke        # smoke run under its own name: a few minutes
bash metatrain/run_quant.sh                  # the real run: 100,000 outer steps, about 12 h on an RTX 5070
```

The real run is started inside `tmux` with its output in a log file. If it is interrupted, the same command
continues from the last checkpoint (one is written every 500 outer steps).

A run leaves, under `~/segstudy/metatrain/`:

| Where | What |
|---|---|
| `scratch/checkpoints/<run id>_Quant_ELO_Celo2LOpt_quant_elo_celo2/kept/` | `global_step<N>.pickle`, the weights every 500 outer steps |
| `runs/quant_elo_celo2/metrics.jsonl` | every logged quantity of every outer step (loss, learning rate, timings) |
| `runs/quant_elo_celo2/starts.txt` | when the run was started, from which commits |
| `wandb/` | the offline Weights & Biases files (not used by the study) |

Then, in the same environment (`source metatrain/env.sh`):

```bash
KEPT=~/segstudy/metatrain/scratch/checkpoints/*_Quant_ELO_Celo2LOpt_quant_elo_celo2/kept
python metatrain/export_theta.py averaged.msgpack $KEPT/global_step{97500,98000,98500,99000,99500,100000}.pickle
python metatrain/export_theta.py last.msgpack     $KEPT/global_step100000.pickle
```

The mean of the checkpoints of steps 97,500 to 100,000 is what the ELO authors use for ELO-Celo2
("checkpoint soup"). Before a weight file is used by the study it must pass the cross-environment check
(`python -m quantlo.crosscheck`, see that module).

To choose between the two files and to see that the meta-training worked (about 25 min on the PC):

```bash
bash metatrain/eval_all.sh WEIGHTS_DIR       # WEIGHTS_DIR: averaged.msgpack, last.msgpack, elo_celo2_published.pickle
python metatrain/eval_summary.py ~/segstudy/metatrain/runs/eval summary.json
```

The averaged file is used unless its loss is not finite or more than 2% above the last checkpoint's.

## What differs from the authors' procedure

Everything else is theirs: the code, the configuration files, every value of the command.

| Difference | Why |
|---|---|
| The network: `Quant_ELO_Celo2LOpt` | The subject of the study. |
| Started through `main_quant.py`; the checkout is not edited | The authors' table of optimizer classes cannot be extended from a command line. |
| `WANDB_MODE=offline`; checkpoints copied to `kept/` | The authors store checkpoints on Weights & Biases and delete them locally. |
| Packages the README takes from the head of a git repository (optax, SOAP_JAX) are pinned to the commits of 2026-11-16 | So that a later install is the same. |
| `importlib_resources` is installed | The README's install lacks it; the dataset download fails without it. |
| `celo2-optax` at the commit the study pins is installed | `quantlo` imports it. ELO's own copy of that file is identical. |
| One GPU of 12 GB (RTX 5070) instead of an H100 | The hardware of the study. The run takes longer; nothing else changes. |

## What is committed, and what is not

Committed: this folder, and for each real run `runs/<name>/record.json` and `runs/<name>/loss.csv` (written
by hand from the run's outputs). The run of the study is `runs/quant_elo_celo2/`; what it found is in
`docs/findings/2026-11-17-quant-elo-celo2-metatraining.md`. The final weight file is committed with the arm
(`src/segstudy/optim/data/quant_elo_celo2_theta.msgpack`).

Not committed: the ELO checkout, the environment, the datasets, checkpoints, logs. They are in
`~/segstudy/metatrain/` on the training PC (`METATRAIN_HOME`).

The findings behind these choices are in `docs/findings/2026-11-16-elo-metatraining-spike.md`.

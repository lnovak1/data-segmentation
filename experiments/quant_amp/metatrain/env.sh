# Environment of the Quant-Amp-ELO-Celo2 runs. Source it (`source experiments/quant_amp/metatrain/env.sh`).
#
# Two homes, so that the first meta-training environment is never modified:
#   BASE_HOME       the environment of Quant-ELO-Celo2 (default ~/segstudy/metatrain): the ELO checkout and the
#                   four datasets are READ from it, nothing is written there;
#   METATRAIN_HOME  this test's own (default ~/segstudy/metatrain-amp): its Python environment (with
#                   PennyLane), its checkpoints, W&B files and run outputs.

METATRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder
export EXPERIMENT_DIR="$(dirname "$METATRAIN_DIR")"              # experiments/quant_amp
export STUDY_REPO="$(cd "$EXPERIMENT_DIR/../.." && pwd)"         # the repository root
export BASE_HOME="${BASE_HOME:-$HOME/segstudy/metatrain}"
export METATRAIN_HOME="${METATRAIN_HOME:-$HOME/segstudy/metatrain-amp}"
export ELO_DIR="$BASE_HOME/ELO"
export PATH="$HOME/.local/bin:$PATH"                             # uv

export TFDS_DATA_DIR="$BASE_HOME/tensorflow_datasets"            # the four small datasets (read only)
export SCRATCH="$METATRAIN_HOME/scratch"                         # ELO writes its checkpoints under $SCRATCH
export WANDB_DIR="$METATRAIN_HOME/wandb"
export WANDB_MODE=offline                                        # no account, nothing leaves the machine
export MASTER_NODE="$HOSTNAME" MASTER_PORT=12345                # read by ELO's multi-host code; one host here
export PYTHONPATH="$STUDY_REPO/src${PYTHONPATH:+:$PYTHONPATH}"   # the package `quantamp` (src/quantamp)

if [ -f "$METATRAIN_HOME/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$METATRAIN_HOME/.venv/bin/activate"
fi

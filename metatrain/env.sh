# Environment of the meta-training runs. Source it (`source metatrain/env.sh`); setup.sh and run_quant.sh do.
#
# METATRAIN_HOME holds everything that is not committed: the ELO checkout, its Python environment, the
# datasets and the run outputs. It defaults to ~/segstudy/metatrain, outside the study's checkout.

METATRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder
export STUDY_REPO="$(dirname "$METATRAIN_DIR")"
export METATRAIN_HOME="${METATRAIN_HOME:-$HOME/segstudy/metatrain}"
export ELO_DIR="$METATRAIN_HOME/ELO"
export PATH="$HOME/.local/bin:$PATH"                             # uv

export TFDS_DATA_DIR="$METATRAIN_HOME/tensorflow_datasets"       # the four small datasets
export SCRATCH="$METATRAIN_HOME/scratch"                         # ELO writes its checkpoints under $SCRATCH
export WANDB_DIR="$METATRAIN_HOME/wandb"
export WANDB_MODE=offline                                        # no account, nothing leaves the machine
export MASTER_NODE="$HOSTNAME" MASTER_PORT=12345                 # read by ELO's multi-host code; one host here
export PYTHONPATH="$STUDY_REPO/src${PYTHONPATH:+:$PYTHONPATH}"   # the package `quantlo`

if [ -f "$METATRAIN_HOME/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$METATRAIN_HOME/.venv/bin/activate"
fi

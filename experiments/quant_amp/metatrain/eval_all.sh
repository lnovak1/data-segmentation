#!/usr/bin/env bash
# Evaluate the weights of the meta-training run on the four meta-training tasks: eval_checkpoint.sh for every
# task, three seeds and three sets of weights (the same seeds as Quant-ELO-Celo2's evaluation).
#
#   bash experiments/quant_amp/metatrain/eval_all.sh WEIGHTS_DIR
#
# WEIGHTS_DIR holds averaged.pickle, last.pickle and untrained.pickle (written by export_theta.py; untrained is
# the first kept checkpoint, this network's floor). The numbers of Quant-ELO-Celo2 and of the published
# ELO-Celo2 are not re-run: they are reused as recorded. Results:
# $METATRAIN_HOME/runs/eval/<averaged|last|untrained>/<task>_seed<seed>.jsonl; summarise them with the study's
# metatrain/eval_summary.py.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS="$(realpath "$1")"

for seed in 0 1 2; do
  for task in mlp-w32-d1_mnist-8x8x1 mlp-w32-d1_fashionmnist-8x8x1 mlp-w32-d1_cifar10-8x8x3 mlp-w32-d1_svhn-8x8x3; do
    for weights in averaged last untrained; do
      bash "$HERE/eval_checkpoint.sh" "$WEIGHTS/$weights.pickle" "$task" "$seed" "$weights"
    done
  done
done
echo "ALL EVALUATIONS DONE"

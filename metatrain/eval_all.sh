#!/usr/bin/env bash
# Evaluate the weights of a meta-training run on the four meta-training tasks: eval_checkpoint.sh for every
# task, three seeds and three sets of weights (the same seeds for all of them).
#
#   bash metatrain/eval_all.sh WEIGHTS_DIR
#
# WEIGHTS_DIR holds averaged.msgpack and last.msgpack (written by export_theta.py) and
# elo_celo2_published.pickle (the authors' published ELO-Celo2 weights as a weights tree; the reference).
# Results: $METATRAIN_HOME/runs/eval/<averaged|last|elo_celo2_published>/<task>_seed<seed>.jsonl; summarise
# them with eval_summary.py.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS="$(realpath "$1")"

for seed in 0 1 2; do
  for task in mlp-w32-d1_mnist-8x8x1 mlp-w32-d1_fashionmnist-8x8x1 mlp-w32-d1_cifar10-8x8x3 mlp-w32-d1_svhn-8x8x3; do
    bash "$HERE/eval_checkpoint.sh" Quant_ELO_Celo2LOpt "$WEIGHTS/averaged.msgpack" "$task" "$seed" averaged
    bash "$HERE/eval_checkpoint.sh" Quant_ELO_Celo2LOpt "$WEIGHTS/last.msgpack" "$task" "$seed" last
    bash "$HERE/eval_checkpoint.sh" ELO_Celo2LOpt "$WEIGHTS/elo_celo2_published.pickle" "$task" "$seed" elo_celo2_published
  done
done
echo "ALL EVALUATIONS DONE"

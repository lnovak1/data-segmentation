#!/usr/bin/env bash
# Train one of the four meta-training tasks with a meta-trained optimizer, using the ELO package's own
# benchmark mode (`--run_type benchmark` of its src/main.py).
#
#   bash metatrain/eval_checkpoint.sh CLASS CHECKPOINT TASK SEED NAME [INNER_STEPS]
#
#   CLASS       Quant_ELO_Celo2LOpt (the quantum network) or ELO_Celo2LOpt (the authors' network)
#   CHECKPOINT  a kept `global_step<N>.pickle`, or a pickle of an averaged weights tree
#   TASK        e.g. mlp-w32-d1_mnist-8x8x1
#   SEED        seed of the task's initial weights and of the batches
#   NAME        label of the weights; the metrics go to $METATRAIN_HOME/runs/eval/NAME/<TASK>_seed<SEED>.jsonl
#   INNER_STEPS default 2000, the length of an inner problem in meta-training (constant_2000)
#
# What it is for: (1) choosing between the averaged and the last checkpoint; (2) a reference for how well the
# meta-training went, by running the authors' published ELO-Celo2 weights through the same command.
#
# The optimizer's settings are those of the meta-training command (run_quant.sh), with meta_train=False (no
# expert, as in the authors' own evaluations). The task is the plain one: no task augmentation, which only
# the meta-training applies. `--optimizer ELO_Celo2LOpt` is given for both classes because the benchmark mode
# only treats names of the package's own list as learned optimizers; the class that is built is CLASS.
# `ovr_test_batch_size=10000` is the test batch the package itself uses for Fashion-MNIST, CIFAR-10 and SVHN;
# it has to be given because the package has no entry for plain MNIST ("Unknown task"). The data settings
# (config/data/light_aug.py) are those of the meta-training command.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

CLASS="$1"
CHECKPOINT="$(realpath "$2")"
TASK="$3"
SEED="$4"
NAME="$5"
STEPS="${6:-2000}"

OUT_DIR="$METATRAIN_HOME/runs/eval/$NAME"
mkdir -p "$OUT_DIR"
export METRICS_FILE="$OUT_DIR/${TASK}_seed${SEED}.jsonl"
rm -f "$METRICS_FILE"

cd "$ELO_DIR"
OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0 python "$METATRAIN_DIR/main_quant.py" \
--config config/meta_test/meta_test_base.py,\
config/learned_optimizer/elo_celo2.py,\
config/data/light_aug.py \
--cfg_options \
ovr_test_batch_size=10000 \
learned_optimizer_args.class_="$CLASS" \
learned_optimizer_args.kwargs.meta_train=False \
learned_optimizer_args.kwargs.peak_lr=0.001 \
learned_optimizer_args.kwargs.init_lr=0.001 \
learned_optimizer_args.kwargs.end_lr=0.001 \
learned_optimizer_args.kwargs.warmup_fraction=0.0 \
learned_optimizer_args.kwargs.adam_lr_mult=20 \
learned_optimizer_args.kwargs.weight_decay=0.0 \
learned_optimizer_args.kwargs.adam_bias_correction=True \
learned_optimizer_args.kwargs.bias_correction=True \
learned_optimizer_args.kwargs.clip_grad=True \
learned_optimizer_args.kwargs.clip_norm=1.0 \
--optimizer ELO_Celo2LOpt \
--test_checkpoint "$CHECKPOINT" \
--task "$TASK" \
--num_inner_steps "$STEPS" \
--num_runs 1 \
--seed "$SEED" \
--local_batch_size 64 \
--needs_state \
--test_interval 100 \
--test_project quant-elo-celo2-eval \
--name_suffix "_eval_${NAME}" \
--image_dtype float32

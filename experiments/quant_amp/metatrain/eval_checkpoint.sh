#!/usr/bin/env bash
# Train one of the four meta-training tasks with Quant-Amp-ELO-Celo2's weights, using the ELO package's own
# benchmark mode (`--run_type benchmark` of its src/main.py).
#
#   bash experiments/quant_amp/metatrain/eval_checkpoint.sh CHECKPOINT TASK SEED NAME [INNER_STEPS]
#
#   CHECKPOINT  a kept `global_step<N>.pickle`, or a pickle written by export_theta.py
#   TASK        e.g. mlp-w32-d1_mnist-8x8x1
#   SEED        seed of the task's initial weights and of the batches
#   NAME        label of the weights; the metrics go to $METATRAIN_HOME/runs/eval/NAME/<TASK>_seed<SEED>.jsonl
#   INNER_STEPS default 2000, the length of an inner problem in meta-training (constant_2000)
#
# The command is the study's metatrain/eval_checkpoint.sh (how Quant-ELO-Celo2 was evaluated); the explanation
# of every setting is there. tests/test_commands.py checks that it differs only in the script started
# (main_amp.py), the class (always Quant_Amp_ELO_Celo2LOpt) and the W&B project name.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

CHECKPOINT="$(realpath "$1")"
TASK="$2"
SEED="$3"
NAME="$4"
STEPS="${5:-2000}"

OUT_DIR="$METATRAIN_HOME/runs/eval/$NAME"
mkdir -p "$OUT_DIR"
export METRICS_FILE="$OUT_DIR/${TASK}_seed${SEED}.jsonl"
rm -f "$METRICS_FILE"

cd "$ELO_DIR"
OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0 python "$METATRAIN_DIR/main_amp.py" \
--config config/meta_test/meta_test_base.py,\
config/learned_optimizer/elo_celo2.py,\
config/data/light_aug.py \
--cfg_options \
ovr_test_batch_size=10000 \
learned_optimizer_args.class_=Quant_Amp_ELO_Celo2LOpt \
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
--test_project quant-amp-elo-celo2-eval \
--name_suffix "_eval_${NAME}" \
--image_dtype float32

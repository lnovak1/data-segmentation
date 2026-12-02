#!/usr/bin/env bash
# Meta-train Quant-Amp-ELO-Celo2 with the ELO authors' code and settings.
#
#   bash experiments/quant_amp/metatrain/run_amp.sh [OUTER_STEPS] [NAME]   # defaults: 100000, quant_amp_elo_celo2
#
# This is the study's metatrain/run_quant.sh (the command that meta-trained Quant-ELO-Celo2, itself the ELO
# README's command for ELO-Celo2), argument for argument. tests/test_commands.py checks that the command below
# differs from that one only in:
#   * the script that is started: main_amp.py instead of main_quant.py;
#   * the optimizer class: Quant_Amp_ELO_Celo2LOpt instead of Quant_ELO_Celo2LOpt (twice);
# and env.sh, which puts the outputs under this test's own home ($METATRAIN_HOME) and reads the ELO checkout
# and the datasets from the first environment ($BASE_HOME).
# With --auto_resume (the README's), starting the script again continues from the last checkpoint.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

STEPS="${1:-100000}"
NAME="${2:-quant_amp_elo_celo2}"
RUN_DIR="$METATRAIN_HOME/runs/$NAME"
mkdir -p "$RUN_DIR"
export METRICS_FILE="$RUN_DIR/metrics.jsonl"

{
  echo "started        $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "outer steps    $STEPS"
  echo "study commit   $(git -C "$STUDY_REPO" rev-parse HEAD) $(git -C "$STUDY_REPO" status --porcelain | grep -q . && echo '(DIRTY)' || echo '(clean)')"
  echo "ELO commit     $(git -C "$ELO_DIR" rev-parse HEAD)"
  echo "python         $(command -v python)"
} >> "$RUN_DIR/starts.txt"

cd "$ELO_DIR"
OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0 python "$METATRAIN_DIR/main_amp.py" \
--config config/meta_train/meta_train_base.py,\
config/learned_optimizer/elo_celo2.py,\
config/inner_length_schedule/constant_2000.py,\
config/gradient_estimators/pes_elo.py,\
config/truncated_step/lopt_elo.py,\
config/data/light_aug.py,\
config/schedule/warmup_cosine_decay.py,\
config/optimizer/adamw.py,\
config/gradient_transform/before/clip_by_global_norm.py,\
config/gradient_transform/after/none.py \
--cfg_options \
learned_optimizer_args.class_=Quant_Amp_ELO_Celo2LOpt \
task_aug_scale_range=[0.001,1000] \
gradient_transform_before_optim.0.kwargs.max_norm=1.0 \
learned_optimizer_args.kwargs.peak_lr=0.001 \
learned_optimizer_args.kwargs.init_lr=0.001 \
learned_optimizer_args.kwargs.end_lr=0.001 \
learned_optimizer_args.kwargs.warmup_fraction=0.0 \
learned_optimizer_args.kwargs.adam_lr_mult=20 \
learned_optimizer_args.kwargs.weight_decay=0.0 \
learned_optimizer_args.kwargs.expert_lr_max=3.16e-3 \
learned_optimizer_args.kwargs.expert_lr_min=3.16e-3 \
learned_optimizer_args.kwargs.muon_expert_adamlr_scaler=0.3 \
learned_optimizer_args.kwargs.expert_optim=muon \
learned_optimizer_args.kwargs.adam_bias_correction=True \
learned_optimizer_args.kwargs.bias_correction=True \
learned_optimizer_args.kwargs.clip_grad=True \
learned_optimizer_args.kwargs.clip_norm=1.0 \
schedule.kwargs.peak_value=1e-4 \
schedule.kwargs.end_value=1e-5 \
schedule.kwargs.decay_steps=95000 \
schedule.kwargs.warmup_steps=5000 \
inner_problem_length_schedule.sample_choice=uniform \
gradient_estimator_args.kwargs.steps_per_jit=10 \
gradient_estimator_args.kwargs.truncation_length=50 \
gradient_estimator_args.kwargs.expert_wd_sp=7000 \
gradient_estimator_args.kwargs.expert_wd_ep=70000 \
gradient_estimator_args.kwargs.expert_traj_wmin=0.0 \
gradient_estimator_args.kwargs.expert_dirloss_weight=0.7 \
gradient_estimator_args.kwargs.expert_magloss_weight=0.3 \
gradient_estimator_args.kwargs.expert_dirloss_wmin=0.3 \
gradient_estimator_args.kwargs.expert_magloss_wmin=0.0 \
truncated_step_args.kwargs.buffer_cfg.thred=0.5 \
truncated_step_args.kwargs.buffer_cfg.min_thred=0.5 \
truncated_step_args.kwargs.buffer_cfg.buffer_size=1 \
--num_tasks 8 \
--num_outer_steps "$STEPS" \
--local_batch_size 64 64 64 64 \
--train_project ELO-Celo2-meta-train \
--optimizer Quant_Amp_ELO_Celo2LOpt \
--needs_state \
--name_suffix "$NAME" \
--prefetch_batches 20 \
--task "mlp-w32-d1_mnist-8x8x1,mlp-w32-d1_fashionmnist-8x8x1,mlp-w32-d1_cifar10-8x8x3,mlp-w32-d1_svhn-8x8x3" \
--use_task_augmentation \
--auto_resume \
--image_dtype float32

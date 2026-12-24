#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export DATA_DIR="${DATA_DIR:-data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50}"
# export INIT_LORA_WEIGHTS="${INIT_LORA_WEIGHTS:-outputs/sweeps/mvaa_task3_from_sam3/rank16_lr_2e-4/best_lora_weights.pt}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/self_training/mvaa_task3_tta_union_s03_fixmatch095_top50/rank16_lr_2e-4_lb_1_ulb_3_run1}"
export LR="${LR:-2e-4}"
export RANK="${RANK:-16}"
export PSEUDO_LOSS_WEIGHT="${PSEUDO_LOSS_WEIGHT:-0.5}"
export SOURCE_BALANCED_BATCH="${SOURCE_BALANCED_BATCH:-1}"
export LABELED_PER_BATCH="${LABELED_PER_BATCH:-2}"
export PSEUDO_PER_BATCH="${PSEUDO_PER_BATCH:-2}"
export SOURCE_BALANCED_EPOCH_MODE="${SOURCE_BALANCED_EPOCH_MODE:-labeled}"

exec "${SCRIPT_DIR}/train_mvaa_task3_lora.sh" "$@"

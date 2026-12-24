#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TTA="${TTA:-all-flips}"
export SWEEP_ROOT="${SWEEP_ROOT:-outputs/self_training/mvaa_task3_tta_union_s03_fixmatch095_top50/rank16_lr_2e-4_lb_3_ulb_1}"
tta_label="${TTA//-/_}"
export OUTPUT_CSV="${OUTPUT_CSV:-${SWEEP_ROOT}/valid_dice_all_best_tta_${tta_label}.csv}"

exec "${SCRIPT_DIR}/eval_valid_dice.sh" "$@"

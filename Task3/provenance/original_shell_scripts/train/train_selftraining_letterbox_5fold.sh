#!/usr/bin/env bash
# Fresh SAM3 LoRA training with existing pseudo labels and aspect-ratio-preserving inputs.
# Pseudo-label files are reused as-is; no pseudo-label generation is performed here.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# This is the newest existing five-fold pseudo-label dataset (689 pseudo images).
export FOLD_DATA_ROOT="${FOLD_DATA_ROOT:-data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50_selftraining5fold_lambda_0.5_ensemble_5fold}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/self_training/mvaa_task3_tta_union_s03_fixmatch095_top50_selftraining5fold_lambda_0.5_ensemble_5fold_letterbox}"
export RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"

# Fresh LoRA run: do not accidentally initialize from a previous stretch-trained LoRA.
unset INIT_LORA_WEIGHTS
export IMAGE_PREPROCESS="letterbox"
export LR="${LR:-2e-4}"
export RANK="${RANK:-16}"
export EPOCHS="${EPOCHS:-100}"
export PSEUDO_LOSS_WEIGHT="${PSEUDO_LOSS_WEIGHT:-0.5}"
export SOURCE_BALANCED_BATCH="${SOURCE_BALANCED_BATCH:-1}"
export LABELED_PER_BATCH="${LABELED_PER_BATCH:-2}"
export PSEUDO_PER_BATCH="${PSEUDO_PER_BATCH:-2}"
export SOURCE_BALANCED_EPOCH_MODE="${SOURCE_BALANCED_EPOCH_MODE:-labeled}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export MAX_GRAD_NORM="${MAX_GRAD_NORM:-10}"
export TRAIN_SEGMENTATION_HEAD="${TRAIN_SEGMENTATION_HEAD:-1}"
export SEGMENTATION_HEAD_LR="${SEGMENTATION_HEAD_LR:-1e-5}"
# The validation folds are small; evaluate every epoch so unstable fold3 does
# not lose its best checkpoint between 5-epoch evaluations.
export HARD_DICE_INTERVAL="${HARD_DICE_INTERVAL:-1}"

echo "Letterbox fresh self-training: pseudo labels are reused from ${FOLD_DATA_ROOT}"
echo "Geometry: 512x288 -> 1008x567 + vertical padding -> 1008x1008"
echo "No INIT_LORA_WEIGHTS: each fold starts from the SAM3 base model"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "DRY_RUN=1: no training process will be started."
  printf 'FOLDS=%q CUDA_VISIBLE_DEVICES=%q OUTPUT_ROOT=%q IMAGE_PREPROCESS=%q NUM_WORKERS=%q MAX_GRAD_NORM=%q %q' \
    "${FOLDS:-0 1 2 3 4}" "${CUDA_VISIBLE_DEVICES:-0}" "${OUTPUT_ROOT}" \
    "${IMAGE_PREPROCESS}" "${NUM_WORKERS}" "${MAX_GRAD_NORM}" \
    "${SCRIPT_DIR}/train_selftraining_5fold.sh"
  if [ "$#" -gt 0 ]; then
    printf ' %q' "$@"
  fi
  printf '\n'
  exit 0
fi

exec "${SCRIPT_DIR}/train_selftraining_5fold.sh" "$@"

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

FOLD_OUTPUT_ROOT="${FOLD_OUTPUT_ROOT:-outputs/self_training/mvaa_task3_tta_union_s03_fixmatch095_top50_5fold}"
RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"
FOLDS="${FOLDS:-0 1 2 3 4}"
WEIGHT_NAME="${WEIGHT_NAME:-best_lora_weights.pt}"

weights=()
for fold in ${FOLDS}; do
  weight_path="${FOLD_OUTPUT_ROOT}/fold${fold}/${RUN_NAME}/${WEIGHT_NAME}"
  if [ ! -f "${weight_path}" ]; then
    echo "Missing fold${fold} weight: ${weight_path}" >&2
    exit 1
  fi
  weights+=("${weight_path}")
done

export WEIGHTS="${weights[*]}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/pred/pred_masks_sam3_5fold_union_tta}"
export DETAILS_NAME="${DETAILS_NAME:-prediction_details_5fold.json}"
export MANIFEST_NAME="${MANIFEST_NAME:-predictions.json}"

echo "5-fold ensemble weights:"
printf '  %s\n' "${weights[@]}"

exec "${SCRIPT_DIR}/predict_t3_vid_val_union_tta.sh" "$@"

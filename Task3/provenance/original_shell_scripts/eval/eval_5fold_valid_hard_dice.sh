#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"

FOLD_DATA_ROOT="${FOLD_DATA_ROOT:-data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50_5fold}"
FOLD_OUTPUT_ROOT="${FOLD_OUTPUT_ROOT:-outputs/self_training/mvaa_task3_tta_union_s03_fixmatch095_top50_5fold}"
RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"
FOLDS="${FOLDS:-0 1 2 3 4}"
WEIGHT_NAMES="${WEIGHT_NAMES:-best_lora_weights.pt best_ema_lora_weights.pt best_hard_lora_weights.pt best_hard_ema_lora_weights.pt}"

SELECT="${SELECT:-union}"
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.3}"
MASK_THRESHOLD="${MASK_THRESHOLD:-0.40}"
NMS_IOU="${NMS_IOU:-0.5}"
MAX_MASKS="${MAX_MASKS:-100}"
TTA="${TTA:-none}"
RESOLUTION="${RESOLUTION:-1008}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
DEVICE="${DEVICE:-auto}"
NUM_WORKERS="${NUM_WORKERS:-2}"
OUTPUT_BASENAME="${OUTPUT_BASENAME:-valid_hard_dice}"

for fold in ${FOLDS}; do
  val_data_dir="${FOLD_DATA_ROOT}/fold${fold}/valid"
  run_dir="${FOLD_OUTPUT_ROOT}/fold${fold}/${RUN_NAME}"

  if [ ! -d "${val_data_dir}" ]; then
    echo "Missing fold${fold} valid data: ${val_data_dir}" >&2
    exit 1
  fi
  if [ ! -d "${run_dir}" ]; then
    echo "Missing fold${fold} run dir: ${run_dir}" >&2
    exit 1
  fi

  weights=()
  for weight_name in ${WEIGHT_NAMES}; do
    weight_path="${run_dir}/${weight_name}"
    if [ -f "${weight_path}" ]; then
      weights+=("${weight_path}")
    else
      echo "Skipping missing weight: ${weight_path}" >&2
    fi
  done
  if [ "${#weights[@]}" -eq 0 ]; then
    echo "No weights found for fold${fold}" >&2
    exit 1
  fi

  echo "============================================================"
  echo "Evaluating fold${fold} valid hard Dice"
  echo "Valid data: ${val_data_dir}"
  echo "Run dir: ${run_dir}"
  echo "TTA: ${TTA}"
  echo "Select: ${SELECT} | score>=${SCORE_THRESHOLD} | mask>=${MASK_THRESHOLD}"
  printf '  weight: %s\n' "${weights[@]}"
  echo "============================================================"

  "${PYTHON_BIN}" infer_valid_dice.py \
    --val-data-dir "${val_data_dir}" \
    --weights "${weights[@]}" \
    --output-csv "${run_dir}/${OUTPUT_BASENAME}.csv" \
    --output-json "${run_dir}/${OUTPUT_BASENAME}.json" \
    --per-image-json "${run_dir}/${OUTPUT_BASENAME}_per_image.json" \
    --resolution "${RESOLUTION}" \
    --select "${SELECT}" \
    --score-threshold "${SCORE_THRESHOLD}" \
    --mask-threshold "${MASK_THRESHOLD}" \
    --nms-iou "${NMS_IOU}" \
    --max-masks "${MAX_MASKS}" \
    --tta "${TTA}" \
    --device "${DEVICE}" \
    --amp-dtype "${AMP_DTYPE}" \
    --num-workers "${NUM_WORKERS}" \
    "$@"
done

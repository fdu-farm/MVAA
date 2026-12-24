#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"

FOLD_OUTPUT_ROOT="${FOLD_OUTPUT_ROOT:-outputs/self_training/mvaa_task3_tta_union_s03_fixmatch095_top50_5fold_lambda_0.5}"
RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"
FOLDS="${FOLDS:-0 1 2 3 4}"
WEIGHT_NAME="${WEIGHT_NAME:-best_hard_lora_weights.pt}"

IMAGES_DIR="${IMAGES_DIR:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/images}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/pred/ssl/tta}"

PROMPT="${PROMPT:-mitral valve}"
PRE_RESIZE_SIZE="${PRE_RESIZE_SIZE:-512x288}"
OUTPUT_SIZE="${OUTPUT_SIZE:-}"
RESOLUTION="${RESOLUTION:-1008}"
IMAGE_PREPROCESS="${IMAGE_PREPROCESS:-auto}"
BATCH_SIZE="${BATCH_SIZE:-}"
NUM_WORKERS="${NUM_WORKERS:-2}"
DEVICE="${DEVICE:-auto}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

SELECT="${SELECT:-union}"
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.3}"
SELECTION_MASK_THRESHOLD="${SELECTION_MASK_THRESHOLD:-}"
NMS_IOU="${NMS_IOU:-0.5}"
MAX_MASKS="${MAX_MASKS:-100}"
TTA="${TTA:-all-flips}"
THRESHOLDS="${THRESHOLDS:-0.45 0.5 0.25}"
LAMBDA_LABEL="${LAMBDA_LABEL:-0.5}"

if [ -z "${OUTPUT_DIR_TEMPLATE:-}" ]; then
  OUTPUT_DIR_TEMPLATE="${OUTPUT_ROOT}/pred_masks_sam3_5fold_union_${SCORE_THRESHOLD}_lambda_${LAMBDA_LABEL}_thre_{threshold_g}_tta"
fi
MANIFEST_NAME="${MANIFEST_NAME:-predictions.json}"
DETAILS_NAME="${DETAILS_NAME:-prediction_details_5fold_tta.json}"
MASK_SUFFIX="${MASK_SUFFIX:-_label_bin}"
LIMIT="${LIMIT:-}"
NO_AMP="${NO_AMP:-0}"
NO_RECURSIVE="${NO_RECURSIVE:-0}"
CRF="${CRF:-0}"

if [ ! -d "${IMAGES_DIR}" ]; then
  echo "Missing images dir: ${IMAGES_DIR}" >&2
  exit 1
fi

weights=()
for fold in ${FOLDS}; do
  weight_path="${FOLD_OUTPUT_ROOT}/fold${fold}/${RUN_NAME}/${WEIGHT_NAME}"
  if [ ! -f "${weight_path}" ]; then
    echo "Missing fold${fold} weight: ${weight_path}" >&2
    exit 1
  fi
  weights+=("${weight_path}")
done

read -r -a threshold_args <<< "${THRESHOLDS}"

extra_args=()
if [ -n "${BATCH_SIZE}" ]; then
  extra_args+=(--batch-size "${BATCH_SIZE}")
fi
if [ -n "${OUTPUT_SIZE}" ]; then
  extra_args+=(--output-size "${OUTPUT_SIZE}")
fi
if [ -n "${LIMIT}" ]; then
  extra_args+=(--limit "${LIMIT}")
fi
if [ -n "${SELECTION_MASK_THRESHOLD}" ]; then
  extra_args+=(--selection-mask-threshold "${SELECTION_MASK_THRESHOLD}")
fi
if [ "${NO_AMP}" = "1" ]; then
  extra_args+=(--no-amp)
fi
if [ "${NO_RECURSIVE}" = "1" ]; then
  extra_args+=(--no-recursive)
fi
if [ "${CRF}" = "1" ]; then
  extra_args+=(--crf)
fi

LOG_PATH="${LOG_PATH:-${OUTPUT_ROOT}/pred_masks_sam3_5fold_union_${SCORE_THRESHOLD}_lambda_${LAMBDA_LABEL}_multithreshold_tta.log}"
mkdir -p "$(dirname "${LOG_PATH}")"

{
  echo "============================================================"
  echo "MVAA Task3 t3_vid val 5-fold ensemble multi-threshold inference"
  echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "Python: ${PYTHON_BIN}"
  echo "Images dir: ${IMAGES_DIR}"
  echo "Output dir template: ${OUTPUT_DIR_TEMPLATE}"
  echo "Weight name per fold: ${WEIGHT_NAME}"
  echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
  echo "Device: ${DEVICE}"
  echo "Prompt: ${PROMPT}"
  echo "Resize: input -> ${PRE_RESIZE_SIZE} -> ${RESOLUTION}x${RESOLUTION} (${IMAGE_PREPROCESS}) -> ${OUTPUT_SIZE:-input size}"
  echo "Select: ${SELECT} | score>=${SCORE_THRESHOLD} | final thresholds=${THRESHOLDS}"
  echo "Selection mask threshold: ${SELECTION_MASK_THRESHOLD:-first threshold}"
  echo "TTA: ${TTA}"
  echo "AMP dtype: ${AMP_DTYPE}"
  printf '  weight: %s\n' "${weights[@]}"
  echo "Extra args: ${extra_args[*]:-none}"
  echo "Extra CLI args: $*"
  echo "============================================================"
} | tee "${LOG_PATH}"

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" predict_t3_vid_val_multithreshold.py \
  --images-dir "${IMAGES_DIR}" \
  --output-dir-template "${OUTPUT_DIR_TEMPLATE}" \
  --thresholds "${threshold_args[@]}" \
  --weights "${weights[@]}" \
  --prompt "${PROMPT}" \
  --pre-resize-size "${PRE_RESIZE_SIZE}" \
  --resolution "${RESOLUTION}" \
  --image-preprocess "${IMAGE_PREPROCESS}" \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" \
  --amp-dtype "${AMP_DTYPE}" \
  --select "${SELECT}" \
  --score-threshold "${SCORE_THRESHOLD}" \
  --nms-iou "${NMS_IOU}" \
  --max-masks "${MAX_MASKS}" \
  --tta "${TTA}" \
  --manifest-name "${MANIFEST_NAME}" \
  --details-name "${DETAILS_NAME}" \
  --mask-suffix "${MASK_SUFFIX}" \
  "${extra_args[@]}" \
  "$@" 2>&1 | tee -a "${LOG_PATH}"

echo "Prediction finished: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${LOG_PATH}"

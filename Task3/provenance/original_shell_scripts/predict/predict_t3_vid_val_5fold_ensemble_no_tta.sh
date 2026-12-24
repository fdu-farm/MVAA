#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"

FOLD_OUTPUT_ROOT="${FOLD_OUTPUT_ROOT:-outputs/self_training/mvaa_task3_tta_union_s03_fixmatch095_top50_5fold}"
RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"
FOLDS="${FOLDS:-0 1 2 3 4}"
WEIGHT_NAME="${WEIGHT_NAME:-best_hard_lora_weights.pt}"

IMAGES_DIR="${IMAGES_DIR:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/images_512x288}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/pred/pred_masks_sam3_5fold_union_no_tta_512x288}"

PROMPT="${PROMPT:-mitral valve}"
PRE_RESIZE_SIZE="${PRE_RESIZE_SIZE:-512x288}"
OUTPUT_SIZE="${OUTPUT_SIZE:-}"
RESOLUTION="${RESOLUTION:-1008}"
BATCH_SIZE="${BATCH_SIZE:-}"
NUM_WORKERS="${NUM_WORKERS:-2}"
DEVICE="${DEVICE:-auto}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

SELECT="${SELECT:-union}"
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.30}"
MASK_THRESHOLD="${MASK_THRESHOLD:-0.40}"
NMS_IOU="${NMS_IOU:-0.5}"
MAX_MASKS="${MAX_MASKS:-100}"
TTA="${TTA:-none}"

MANIFEST_NAME="${MANIFEST_NAME:-predictions.json}"
DETAILS_NAME="${DETAILS_NAME:-prediction_details_5fold_no_tta.json}"
MASK_SUFFIX="${MASK_SUFFIX:-_label_bin}"
LIMIT="${LIMIT:-}"
NO_AMP="${NO_AMP:-0}"
NO_RECURSIVE="${NO_RECURSIVE:-0}"

if [ ! -d "${IMAGES_DIR}" ]; then
  echo "Missing images dir: ${IMAGES_DIR}" >&2
  exit 1
fi

weights=()
for fold in ${FOLDS}; do
  weight_path="${FOLD_OUTPUT_ROOT}/fold${fold}/${RUN_NAME}/${WEIGHT_NAME}"
  if [ ! -f "${weight_path}" ]; then
    echo "Missing fold${fold} weight: ${weight_path}" >&2
    echo "Override with WEIGHT_NAME=best_lora_weights.pt if hard-best checkpoints are not ready." >&2
    exit 1
  fi
  weights+=("${weight_path}")
done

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
if [ "${NO_AMP}" = "1" ]; then
  extra_args+=(--no-amp)
fi
if [ "${NO_RECURSIVE}" = "1" ]; then
  extra_args+=(--no-recursive)
fi

mkdir -p "${OUTPUT_DIR}"

echo "============================================================"
echo "MVAA Task3 t3_vid val 5-fold ensemble inference"
echo "Images dir: ${IMAGES_DIR}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Weight name per fold: ${WEIGHT_NAME}"
echo "TTA: ${TTA}"
echo "Resize: input -> ${PRE_RESIZE_SIZE} -> ${RESOLUTION}x${RESOLUTION} -> ${OUTPUT_SIZE:-input size}"
echo "Select: ${SELECT} | score>=${SCORE_THRESHOLD} | mask>=${MASK_THRESHOLD}"
printf '  weight: %s\n' "${weights[@]}"
echo "============================================================"

"${PYTHON_BIN}" predict_t3_vid_val.py \
  --images-dir "${IMAGES_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --weights "${weights[@]}" \
  --prompt "${PROMPT}" \
  --pre-resize-size "${PRE_RESIZE_SIZE}" \
  --resolution "${RESOLUTION}" \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" \
  --amp-dtype "${AMP_DTYPE}" \
  --select "${SELECT}" \
  --score-threshold "${SCORE_THRESHOLD}" \
  --mask-threshold "${MASK_THRESHOLD}" \
  --nms-iou "${NMS_IOU}" \
  --max-masks "${MAX_MASKS}" \
  --tta "${TTA}" \
  --manifest-name "${MANIFEST_NAME}" \
  --details-name "${DETAILS_NAME}" \
  --mask-suffix "${MASK_SUFFIX}" \
  "${extra_args[@]}" \
  "$@"

echo "Output dir: ${OUTPUT_DIR}"

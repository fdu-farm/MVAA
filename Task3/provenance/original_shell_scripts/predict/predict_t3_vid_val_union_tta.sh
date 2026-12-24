#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

PYTHON_BIN="${PYTHON_BIN:-python}"

IMAGES_DIR="${IMAGES_DIR:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/images}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/pred/pred_masks_sam3_union_tta}"

WEIGHTS="${WEIGHTS:-outputs/sweeps/mvaa_task3_from_sam3/rank16_lr_2e-4/best_lora_weights.pt}"
CONFIG="${CONFIG:-}"

PROMPT="${PROMPT:-mitral valve}"
PRE_RESIZE_SIZE="${PRE_RESIZE_SIZE:-512x288}"
RESOLUTION="${RESOLUTION:-1008}"
BATCH_SIZE="${BATCH_SIZE:-}"
NUM_WORKERS="${NUM_WORKERS:-2}"
DEVICE="${DEVICE:-auto}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

SELECT="${SELECT:-union}"
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.3}"
MASK_THRESHOLD="${MASK_THRESHOLD:-0.40}"
NMS_IOU="${NMS_IOU:-0.5}"
MAX_MASKS="${MAX_MASKS:-100}"
TTA="${TTA:-all-flips}"

MANIFEST_NAME="${MANIFEST_NAME:-predictions.json}"
DETAILS_NAME="${DETAILS_NAME:-prediction_details.json}"
MASK_SUFFIX="${MASK_SUFFIX:-_label_bin}"
LIMIT="${LIMIT:-}"
NO_AMP="${NO_AMP:-0}"
NO_RECURSIVE="${NO_RECURSIVE:-0}"

if [ ! -d "${IMAGES_DIR}" ]; then
  echo "Missing images dir: ${IMAGES_DIR}" >&2
  exit 1
fi
read -r -a WEIGHT_ARGS <<< "${WEIGHTS}"
for weight_path in "${WEIGHT_ARGS[@]}"; do
  if [ ! -f "${weight_path}" ]; then
    echo "Missing weights: ${weight_path}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_DIR}"

extra_args=()
if [ -n "${CONFIG}" ]; then
  extra_args+=(--config "${CONFIG}")
fi
if [ -n "${BATCH_SIZE}" ]; then
  extra_args+=(--batch-size "${BATCH_SIZE}")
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

LOG_PATH="${LOG_PATH:-${OUTPUT_DIR}/predict.log}"
{
  echo "============================================================"
  echo "MVAA Task3 t3_vid val SAM3 LoRA inference"
  echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "Python: ${PYTHON_BIN}"
  echo "Images dir: ${IMAGES_DIR}"
  echo "Output dir: ${OUTPUT_DIR}"
  echo "Weights: ${WEIGHT_ARGS[*]}"
  echo "Config: ${CONFIG:-run_config.yaml next to weights}"
  echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
  echo "Device: ${DEVICE}"
  echo "Prompt: ${PROMPT}"
  echo "Resize: original -> ${PRE_RESIZE_SIZE} -> ${RESOLUTION}x${RESOLUTION} -> original"
  echo "Select: ${SELECT}"
  echo "Score threshold: ${SCORE_THRESHOLD}"
  echo "Mask threshold: ${MASK_THRESHOLD}"
  echo "TTA: ${TTA}"
  echo "AMP dtype: ${AMP_DTYPE}"
  echo "Manifest: ${MANIFEST_NAME}"
  echo "Details: ${DETAILS_NAME}"
  echo "Extra args: ${extra_args[*]:-none}"
  echo "Extra CLI args: $*"
  echo "============================================================"
} | tee "${LOG_PATH}"

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" predict_t3_vid_val.py \
  --images-dir "${IMAGES_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --weights "${WEIGHT_ARGS[@]}" \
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
  "$@" 2>&1 | tee -a "${LOG_PATH}"

echo "Prediction finished: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${LOG_PATH}"
echo "Output dir: ${OUTPUT_DIR}"

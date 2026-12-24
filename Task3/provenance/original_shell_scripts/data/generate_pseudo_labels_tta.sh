#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON_BIN="${PYTHON_BIN:-python}"

UNLABELED_IMAGES_DIR="${UNLABELED_IMAGES_DIR:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/Task3/Res-512/ssl/120/unlabeled/images}"
LABELED_DATA_DIR="${LABELED_DATA_DIR:-data/mvaa_task3_512}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/pseudo_labels/mvaa_task3_tta_union_s03_fixmatch095_top50}"
DATA_OUT_DIR="${DATA_OUT_DIR:-data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50}"

WEIGHTS="${WEIGHTS:-outputs/sweeps/mvaa_task3_from_sam3/rank16_lr_2e-4/best_lora_weights.pt}"
CONFIG="${CONFIG:-}"
PROMPT="${PROMPT:-mitral valve}"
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

KEEP_FRACTION="${KEEP_FRACTION:-0.5}"
FIXMATCH_FOREGROUND_THRESHOLD="${FIXMATCH_FOREGROUND_THRESHOLD:-0.95}"
FIXMATCH_BACKGROUND_THRESHOLD="${FIXMATCH_BACKGROUND_THRESHOLD:-0.05}"
BBOX_THRESHOLD="${BBOX_THRESHOLD:-0.40}"
MIN_AREA="${MIN_AREA:-16}"

LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-0}"
LINK_IMAGES="${LINK_IMAGES:-0}"
INCLUDE_EMPTY_PSEUDO_IMAGES="${INCLUDE_EMPTY_PSEUDO_IMAGES:-0}"
NO_AMP="${NO_AMP:-0}"
NO_RECURSIVE="${NO_RECURSIVE:-0}"

if [ ! -d "${UNLABELED_IMAGES_DIR}" ]; then
  echo "Missing unlabeled images dir: ${UNLABELED_IMAGES_DIR}" >&2
  exit 1
fi
if [ ! -d "${LABELED_DATA_DIR}" ]; then
  echo "Missing labeled data dir: ${LABELED_DATA_DIR}" >&2
  exit 1
fi
if [ ! -f "${WEIGHTS}" ]; then
  echo "Missing weights: ${WEIGHTS}" >&2
  exit 1
fi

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
if [ "${OVERWRITE}" = "1" ]; then
  extra_args+=(--overwrite)
fi
if [ "${LINK_IMAGES}" = "1" ]; then
  extra_args+=(--link-images)
fi
if [ "${INCLUDE_EMPTY_PSEUDO_IMAGES}" = "1" ]; then
  extra_args+=(--include-empty-pseudo-images)
fi
if [ "${NO_AMP}" = "1" ]; then
  extra_args+=(--no-amp)
fi
if [ "${NO_RECURSIVE}" = "1" ]; then
  extra_args+=(--no-recursive)
fi

LOG_PATH="${LOG_PATH:-${OUTPUT_ROOT}_generate.log}"
mkdir -p "$(dirname "${LOG_PATH}")"
{
  echo "============================================================"
  echo "MVAA Task3 TTA pseudo-label generation"
  echo "Start time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "Python: ${PYTHON_BIN}"
  echo "Unlabeled images: ${UNLABELED_IMAGES_DIR}"
  echo "Labeled data: ${LABELED_DATA_DIR}"
  echo "Output root: ${OUTPUT_ROOT}"
  echo "Data out dir: ${DATA_OUT_DIR}"
  echo "Weights: ${WEIGHTS}"
  echo "Config: ${CONFIG:-run_config.yaml next to weights}"
  echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
  echo "Device: ${DEVICE}"
  echo "TTA: ${TTA}"
  echo "Select: ${SELECT}"
  echo "Score threshold: ${SCORE_THRESHOLD}"
  echo "Mask threshold: ${MASK_THRESHOLD}"
  echo "Entropy keep fraction: ${KEEP_FRACTION}"
  echo "FixMatch foreground threshold: ${FIXMATCH_FOREGROUND_THRESHOLD}"
  echo "FixMatch background threshold: ${FIXMATCH_BACKGROUND_THRESHOLD}"
  echo "BBox threshold: ${BBOX_THRESHOLD}"
  echo "Min area: ${MIN_AREA}"
  echo "Extra args: ${extra_args[*]:-none}"
  echo "Extra CLI args: $*"
  echo "============================================================"
} | tee "${LOG_PATH}"

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" generate_pseudo_labels_tta.py \
  --unlabeled-images-dir "${UNLABELED_IMAGES_DIR}" \
  --labeled-data-dir "${LABELED_DATA_DIR}" \
  --output-root "${OUTPUT_ROOT}" \
  --data-out-dir "${DATA_OUT_DIR}" \
  --weights "${WEIGHTS}" \
  --prompt "${PROMPT}" \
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
  --keep-fraction "${KEEP_FRACTION}" \
  --fixmatch-foreground-threshold "${FIXMATCH_FOREGROUND_THRESHOLD}" \
  --fixmatch-background-threshold "${FIXMATCH_BACKGROUND_THRESHOLD}" \
  --bbox-threshold "${BBOX_THRESHOLD}" \
  --min-area "${MIN_AREA}" \
  "${extra_args[@]}" \
  "$@" 2>&1 | tee -a "${LOG_PATH}"

echo "Pseudo-label generation finished: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${LOG_PATH}"
echo "Data out dir: ${DATA_OUT_DIR}"

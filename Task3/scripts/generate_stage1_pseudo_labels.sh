#!/usr/bin/env bash
# Ensemble the five stage-1 teachers and produce the exact stage-2 pseudo-label recipe.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
FOLDS="${FOLDS:-0 1 2 3 4}"
DEVICE="${DEVICE:-auto}"
STAGE1_OUTPUT_ROOT="${STAGE1_OUTPUT_ROOT:-${REPO_ROOT}/outputs/stage1_supervised}"
RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"
WEIGHT_NAME="${WEIGHT_NAME:-best_hard_lora_weights.pt}"

: "${UNLABELED_IMAGES_DIR:?Set UNLABELED_IMAGES_DIR.}"
: "${LABELED_DATA_DIR:?Set LABELED_DATA_DIR to the Stage-1 COCO labelled data.}"
: "${PSEUDO_OUTPUT_ROOT:?Set PSEUDO_OUTPUT_ROOT for probabilities/metadata.}"
: "${SELFTRAIN_SOURCE_DIR:?Set SELFTRAIN_SOURCE_DIR for the merged COCO data.}"

weights=()
for fold in ${FOLDS}; do
  weight="${STAGE1_OUTPUT_ROOT}/fold${fold}/${RUN_NAME}/${WEIGHT_NAME}"
  [[ -f "${weight}" ]] || { echo "Missing stage-1 weight: ${weight}" >&2; exit 1; }
  weights+=("${weight}")
done

args=(
  --unlabeled-images-dir "${UNLABELED_IMAGES_DIR}"
  --labeled-data-dir "${LABELED_DATA_DIR}"
  --output-root "${PSEUDO_OUTPUT_ROOT}"
  --data-out-dir "${SELFTRAIN_SOURCE_DIR}"
  --weights "${weights[@]}"
  --config "${STAGE1_OUTPUT_ROOT}/fold0/${RUN_NAME}/run_config.yaml"
  --prompt "${PROMPT:-mitral valve}"
  --resolution "${RESOLUTION:-1008}"
  --num-workers "${NUM_WORKERS:-2}"
  --device "${DEVICE}"
  --amp-dtype "${AMP_DTYPE:-bf16}"
  --select union
  --score-threshold "${SCORE_THRESHOLD:-0.3}"
  --mask-threshold "${MASK_THRESHOLD:-0.40}"
  --nms-iou "${NMS_IOU:-0.5}"
  --max-masks "${MAX_MASKS:-100}"
  --tta all-flips
  --keep-fraction "${KEEP_FRACTION:-0.5}"
  --fixmatch-foreground-threshold "${FIXMATCH_FOREGROUND_THRESHOLD:-0.95}"
  --fixmatch-background-threshold "${FIXMATCH_BACKGROUND_THRESHOLD:-0.05}"
  --bbox-threshold "${BBOX_THRESHOLD:-0.40}"
  --min-area "${MIN_AREA:-16}"
)
[[ "${OVERWRITE:-0}" == "1" ]] && args+=(--overwrite)
[[ "${LINK_IMAGES:-0}" == "1" ]] && args+=(--link-images)
[[ "${INCLUDE_EMPTY_PSEUDO_IMAGES:-0}" == "1" ]] && args+=(--include-empty-pseudo-images)

"${PYTHON_BIN}" "${REPO_ROOT}/training/generate_pseudo_labels_tta.py" "${args[@]}" "$@"

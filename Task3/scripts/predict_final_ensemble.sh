#!/usr/bin/env bash
# Optional reproduction of the final Docker Task-3 ensemble inference.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
WEIGHT_ROOT="${WEIGHT_ROOT:-${REPO_ROOT}/outputs/stage2_final_lambda_0.5}"
RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/work/final_inference_config.yaml}"

: "${SAM3_CHECKPOINT:?Set SAM3_CHECKPOINT to the offline sam3.pt base checkpoint.}"
: "${INPUT_IMAGES_DIR:?Set INPUT_IMAGES_DIR.}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR.}"

weights=()
for fold in 0 1 2 3 4; do
  weight="${WEIGHT_ROOT}/fold${fold}/${RUN_NAME}/best_hard_lora_weights.pt"
  [[ -f "${weight}" ]] || { echo "Missing stage-2 weight: ${weight}" >&2; exit 1; }
  weights+=("${weight}")
done

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/render_config.py" \
  --input "${REPO_ROOT}/configs/stage2_final_fold0.yaml" \
  --output "${CONFIG_PATH}" \
  --checkpoint "${SAM3_CHECKPOINT}"

"${PYTHON_BIN}" "${REPO_ROOT}/inference/final_docker/predict_t3_vid_val.py" \
  --images-dir "${INPUT_IMAGES_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --weights "${weights[@]}" \
  --config "${CONFIG_PATH}" \
  --manifest-name task3_predictions.json \
  --details-name task3_prediction_details.json \
  --prompt "${PROMPT:-mitral valve}" \
  --resolution "${RESOLUTION:-1008}" \
  --pre-resize-size "${PRE_RESIZE_SIZE:-512x288}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --device "${DEVICE:-cuda}" \
  --amp-dtype fp16 \
  --select union \
  --score-threshold "${SCORE_THRESHOLD:-0.35}" \
  --mask-threshold "${MASK_THRESHOLD:-0.35}" \
  --nms-iou "${NMS_IOU:-0.50}" \
  --max-masks "${MAX_MASKS:-100}" \
  --tta all-flips \
  --mask-suffix _pred \
  "$@"

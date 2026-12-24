#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${MVAA_INPUT_DIR:-/input}"
OUTPUT_DIR="${MVAA_OUTPUT_DIR:-/output}"
TASK_OUTPUT_DIR="${OUTPUT_DIR}/t3_vid"

resolve_images_dir() {
  local candidate
  for candidate in \
    "${INPUT_DIR}/t3_vid/images" \
    "${INPUT_DIR}/t3_vid" \
    "${INPUT_DIR}/task3/images" \
    "${INPUT_DIR}/task3" \
    "${INPUT_DIR}/images" \
    "${INPUT_DIR}"; do
    if [[ ! -d "${candidate}" ]]; then
      continue
    fi
    if [[ -n "$(find "${candidate}" -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.bmp' -o -iname '*.tif' -o -iname '*.tiff' \) -print -quit)" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

IMAGES_DIR="$(resolve_images_dir)" || {
  echo "No Task 3 image inputs found below ${INPUT_DIR}" >&2
  exit 1
}

mkdir -p "${TASK_OUTPUT_DIR}"

weights=(
  /workspace/models/task3/weights/fold_0/best_hard_lora_weights.pt
  /workspace/models/task3/weights/fold_1/best_hard_lora_weights.pt
  /workspace/models/task3/weights/fold_2/best_hard_lora_weights.pt
  /workspace/models/task3/weights/fold_3/best_hard_lora_weights.pt
  /workspace/models/task3/weights/fold_4/best_hard_lora_weights.pt
)

# The stored config specifies the same SAM3/LoRA topology for every fold. Its
# checkpoint_path has been rewritten to the packaged offline base checkpoint.
cd /workspace/src/task3
python predict_t3_vid_val.py \
  --images-dir "${IMAGES_DIR}" \
  --output-dir "${TASK_OUTPUT_DIR}" \
  --weights "${weights[@]}" \
  --config /workspace/models/task3/configs/fold_0/run_config.yaml \
  --manifest-name task3_predictions.json \
  --details-name task3_prediction_details.json \
  --prompt "${MVAA_T3_PROMPT:-mitral valve}" \
  --resolution "${MVAA_T3_RESOLUTION:-1008}" \
  --pre-resize-size "${MVAA_T3_PRE_RESIZE_SIZE:-512x288}" \
  --batch-size "${MVAA_T3_BATCH_SIZE:-1}" \
  --num-workers "${MVAA_T3_NUM_WORKERS:-2}" \
  --device cuda \
  --amp-dtype fp16 \
  --select union \
  --score-threshold "${MVAA_T3_SCORE_THRESHOLD:-0.35}" \
  --mask-threshold "${MVAA_T3_MASK_THRESHOLD:-0.35}" \
  --nms-iou "${MVAA_T3_NMS_IOU:-0.50}" \
  --max-masks "${MVAA_T3_MAX_MASKS:-100}" \
  --tta "${MVAA_T3_TTA:-all-flips}" \
  --mask-suffix _pred

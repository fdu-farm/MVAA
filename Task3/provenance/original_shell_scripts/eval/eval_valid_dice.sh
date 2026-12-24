#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

SWEEP_ROOT="${SWEEP_ROOT:-outputs/sweeps/mvaa_task3_from_sam3}"
VAL_DATA_DIR="${VAL_DATA_DIR:-data/mvaa_task3_512/valid}"
WEIGHT_NAMES="${WEIGHT_NAMES:-best_lora_weights.pt best_ema_lora_weights.pt}"
TTA="${TTA:-none}"
SELECT="${SELECT:-top1}"
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.0}"
MASK_THRESHOLD="${MASK_THRESHOLD:-0.5}"
NMS_IOU="${NMS_IOU:-0.5}"
MAX_MASKS="${MAX_MASKS:-100}"
RESOLUTION="${RESOLUTION:-1008}"
NUM_WORKERS="${NUM_WORKERS:-2}"
DEVICE="${DEVICE:-auto}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

tta_label="${TTA//-/_}"
if [[ "${TTA}" == "none" ]]; then
  default_output_csv="${SWEEP_ROOT}/valid_dice_all_best.csv"
else
  default_output_csv="${SWEEP_ROOT}/valid_dice_all_best_tta_${tta_label}.csv"
fi
OUTPUT_CSV="${OUTPUT_CSV:-${default_output_csv}}"

read -r -a WEIGHT_NAME_ARGS <<< "${WEIGHT_NAMES}"

echo "Sweep root: ${SWEEP_ROOT}"
echo "Valid data: ${VAL_DATA_DIR}"
echo "Weight names: ${WEIGHT_NAMES}"
echo "TTA: ${TTA}"
echo "Select: ${SELECT}"
echo "Score threshold: ${SCORE_THRESHOLD}"
echo "Mask threshold: ${MASK_THRESHOLD}"
echo "NMS IoU: ${NMS_IOU}"
echo "Max masks: ${MAX_MASKS}"
echo "Resolution: ${RESOLUTION}"
echo "Device: ${DEVICE}"
echo "AMP dtype: ${AMP_DTYPE}"
echo "Output CSV: ${OUTPUT_CSV}"

ARGS=(
  --sweep-root "${SWEEP_ROOT}"
  --val-data-dir "${VAL_DATA_DIR}"
  --output-csv "${OUTPUT_CSV}"
  --resolution "${RESOLUTION}"
  --num-workers "${NUM_WORKERS}"
  --device "${DEVICE}"
  --amp-dtype "${AMP_DTYPE}"
  --select "${SELECT}"
  --score-threshold "${SCORE_THRESHOLD}"
  --mask-threshold "${MASK_THRESHOLD}"
  --nms-iou "${NMS_IOU}"
  --max-masks "${MAX_MASKS}"
  --tta "${TTA}"
)

for weight_name in "${WEIGHT_NAME_ARGS[@]}"; do
  ARGS+=(--weight-name "${weight_name}")
done

[[ -n "${BATCH_SIZE:-}" ]] && ARGS+=(--batch-size "${BATCH_SIZE}")
[[ -n "${NUM_SAMPLES:-}" ]] && ARGS+=(--num-samples "${NUM_SAMPLES}")
[[ -n "${PROMPT:-}" ]] && ARGS+=(--prompt "${PROMPT}")
[[ -n "${OUTPUT_JSON:-}" ]] && ARGS+=(--output-json "${OUTPUT_JSON}")
[[ -n "${PER_IMAGE_JSON:-}" ]] && ARGS+=(--per-image-json "${PER_IMAGE_JSON}")
[[ "${INCLUDE_EMPTY_GT:-0}" == "1" ]] && ARGS+=(--include-empty-gt)
[[ "${NO_AMP:-0}" == "1" ]] && ARGS+=(--no-amp)

python -u infer_valid_dice.py "${ARGS[@]}" "$@"

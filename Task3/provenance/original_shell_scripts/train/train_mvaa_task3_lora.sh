#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

CONFIG="${CONFIG:-configs/mvaa_task3_lora_config.yaml}"
# Prefer an explicitly supplied DEVICES list.  Otherwise preserve an outer
# CUDA_VISIBLE_DEVICES assignment (for example CUDA_VISIBLE_DEVICES=1 when
# launching a five-fold job on GPU 1) instead of silently falling back to 0.
if [[ -z "${DEVICES:-}" ]]; then
  DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
MASTER_PORT="${MASTER_PORT:-29500}"
SEED="${SEED:-42}"

echo "Config: ${CONFIG}"
echo "Devices: ${DEVICES}"
echo "Seed: ${SEED}"

read -r -a DEVICE_ARGS <<< "${DEVICES}"
CUDA_VISIBLE_DEVICES_VALUE="${DEVICES// /,}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_VALUE}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-${SEED}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "PYTHONHASHSEED: ${PYTHONHASHSEED}"
echo "CUBLAS_WORKSPACE_CONFIG: ${CUBLAS_WORKSPACE_CONFIG}"

ARGS=(
  --config "${CONFIG}"
  --device "${DEVICE_ARGS[@]}"
  --master_port "${MASTER_PORT}"
  --seed "${SEED}"
)

[[ -n "${LR:-}" ]] && ARGS+=(--lr "${LR}")
[[ -n "${RANK:-}" ]] && ARGS+=(--rank "${RANK}")
[[ -n "${LORA_ALPHA:-}" ]] && ARGS+=(--lora-alpha "${LORA_ALPHA}")
[[ -n "${LORA_DROPOUT:-}" ]] && ARGS+=(--lora-dropout "${LORA_DROPOUT}")
[[ -n "${BATCH_SIZE:-}" ]] && ARGS+=(--batch-size "${BATCH_SIZE}")
[[ -n "${NUM_WORKERS:-}" ]] && ARGS+=(--num-workers "${NUM_WORKERS}")
[[ -n "${DATA_DIR:-}" ]] && ARGS+=(--data-dir "${DATA_DIR}")
[[ -n "${IMAGE_PREPROCESS:-}" ]] && ARGS+=(--image-preprocess "${IMAGE_PREPROCESS}")
[[ -n "${EPOCHS:-}" ]] && ARGS+=(--epochs "${EPOCHS}")
[[ -n "${WARMUP_STEPS:-}" ]] && ARGS+=(--warmup-steps "${WARMUP_STEPS}")
[[ -n "${LR_SCHEDULER:-}" ]] && ARGS+=(--lr-scheduler "${LR_SCHEDULER}")
[[ -n "${OUTPUT_DIR:-}" ]] && ARGS+=(--output-dir "${OUTPUT_DIR}")
[[ -n "${INIT_LORA_WEIGHTS:-}" ]] && ARGS+=(--init-lora-weights "${INIT_LORA_WEIGHTS}")
[[ -n "${EMA_ALPHA:-}" ]] && ARGS+=(--ema-alpha "${EMA_ALPHA}")
[[ "${NO_EMA:-0}" == "1" ]] && ARGS+=(--no-ema)
[[ "${NO_AUG:-0}" == "1" ]] && ARGS+=(--no-aug)
[[ -n "${PSEUDO_LOSS_WEIGHT:-}" ]] && ARGS+=(--pseudo-loss-weight "${PSEUDO_LOSS_WEIGHT}")
[[ -n "${MAX_GRAD_NORM:-}" ]] && ARGS+=(--max-grad-norm "${MAX_GRAD_NORM}")
[[ -n "${SEGMENTATION_HEAD_LR:-}" ]] && ARGS+=(--segmentation-head-lr "${SEGMENTATION_HEAD_LR}")
[[ "${TRAIN_SEGMENTATION_HEAD:-0}" == "1" ]] && ARGS+=(--train-segmentation-head)
[[ "${NO_TRAIN_SEGMENTATION_HEAD:-0}" == "1" ]] && ARGS+=(--no-train-segmentation-head)
[[ -n "${HARD_DICE_INTERVAL:-}" ]] && ARGS+=(--hard-dice-interval "${HARD_DICE_INTERVAL}")
[[ "${SOURCE_BALANCED_BATCH:-0}" == "1" ]] && ARGS+=(--source-balanced-batch)
[[ "${NO_SOURCE_BALANCED_BATCH:-0}" == "1" ]] && ARGS+=(--no-source-balanced-batch)
[[ -n "${LABELED_PER_BATCH:-}" ]] && ARGS+=(--labeled-per-batch "${LABELED_PER_BATCH}")
[[ -n "${PSEUDO_PER_BATCH:-}" ]] && ARGS+=(--pseudo-per-batch "${PSEUDO_PER_BATCH}")
[[ -n "${SOURCE_BALANCED_EPOCH_MODE:-}" ]] && ARGS+=(--source-balanced-epoch-mode "${SOURCE_BALANCED_EPOCH_MODE}")
[[ -n "${SOURCE_BALANCED_EPOCH_BATCHES:-}" ]] && ARGS+=(--source-balanced-epoch-batches "${SOURCE_BALANCED_EPOCH_BATCHES}")

python -u train_sam3_lora_native.py "${ARGS[@]}" "$@"

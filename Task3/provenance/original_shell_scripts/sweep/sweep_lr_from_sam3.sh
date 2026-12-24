#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

CONFIG="${CONFIG:-configs/mvaa_task3_lora_config.yaml}"
DEVICES="${DEVICES:-0}"
MASTER_PORT="${MASTER_PORT:-29500}"
SEED="${SEED:-42}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-outputs/sweeps/mvaa_task3_from_sam3}"
LRS="${LRS:-1e-3 5e-4 2e-4 1e-4 5e-5 2e-5 1e-5}"

read -r -a DEVICE_ARGS <<< "${DEVICES}"
read -r -a LR_VALUES <<< "${LRS}"
CUDA_VISIBLE_DEVICES_VALUE="${DEVICES// /,}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_VALUE}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-${SEED}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

echo "Config: ${CONFIG}"
echo "Devices: ${DEVICES}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "Seed: ${SEED}"
echo "PYTHONHASHSEED: ${PYTHONHASHSEED}"
echo "CUBLAS_WORKSPACE_CONFIG: ${CUBLAS_WORKSPACE_CONFIG}"
echo "Rank: 16"
echo "Init: SAM3 base checkpoint only"
echo "Output root: ${BASE_OUTPUT_DIR}"
echo "Learning rates: ${LRS}"

for lr in "${LR_VALUES[@]}"; do
  lr_label="${lr//./p}"
  output_dir="${BASE_OUTPUT_DIR}/rank16_lr_${lr_label}"

  echo
  echo "===== Training from SAM3 base | rank=16 | lr=${lr} ====="
  echo "Output: ${output_dir}"

  python -u train_sam3_lora_native.py \
    --config "${CONFIG}" \
    --device "${DEVICE_ARGS[@]}" \
    --master_port "${MASTER_PORT}" \
    --seed "${SEED}" \
    --rank 16 \
    --lr "${lr}" \
    --output-dir "${output_dir}" \
    "$@"
done

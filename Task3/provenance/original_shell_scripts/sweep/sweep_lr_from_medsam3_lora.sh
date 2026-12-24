#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

CONFIG="${CONFIG:-configs/mvaa_task3_lora_config.yaml}"
DEVICES="${DEVICES:-0}"
MASTER_PORT="${MASTER_PORT:-29500}"
SEED="${SEED:-42}"
INIT_LORA_WEIGHTS="${INIT_LORA_WEIGHTS:-sam3/best_lora_weights.pt}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-outputs/sweeps/mvaa_task3_from_medsam3_lora}"
LRS="${LRS:-5e-4 2e-4 1e-4 5e-5 2e-5 1e-5}"

if [[ ! -f "${INIT_LORA_WEIGHTS}" ]]; then
  echo "Initial LoRA weights not found: ${INIT_LORA_WEIGHTS}" >&2
  echo "Set INIT_LORA_WEIGHTS=/path/to/best_lora_weights.pt" >&2
  exit 1
fi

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
echo "Init LoRA: ${INIT_LORA_WEIGHTS}"
echo "Output root: ${BASE_OUTPUT_DIR}"
echo "Learning rates: ${LRS}"

for lr in "${LR_VALUES[@]}"; do
  lr_label="${lr//./p}"
  output_dir="${BASE_OUTPUT_DIR}/rank16_lr_${lr_label}"

  echo
  echo "===== Training from MedSAM3 LoRA | rank=16 | lr=${lr} ====="
  echo "Output: ${output_dir}"

  python -u train_sam3_lora_native.py \
    --config "${CONFIG}" \
    --device "${DEVICE_ARGS[@]}" \
    --master_port "${MASTER_PORT}" \
    --seed "${SEED}" \
    --rank 16 \
    --lr "${lr}" \
    --init-lora-weights "${INIT_LORA_WEIGHTS}" \
    --output-dir "${output_dir}" \
    "$@"
done

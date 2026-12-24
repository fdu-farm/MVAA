#!/usr/bin/env bash
# Stage 1: train five supervised SAM3-LoRA teachers with the final recipe.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
FOLDS="${FOLDS:-0 1 2 3 4}"
DEVICE="${DEVICE:-0}"
CONFIG_DIR="${CONFIG_DIR:-${REPO_ROOT}/work/stage1_configs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/stage1_supervised}"

: "${SAM3_CHECKPOINT:?Set SAM3_CHECKPOINT to the offline sam3.pt base checkpoint.}"
: "${STAGE1_FOLD_DATA_DIR:?Run build_stage1_5fold.sh and set STAGE1_FOLD_DATA_DIR.}"
[[ -f "${SAM3_CHECKPOINT}" ]] || { echo "Missing SAM3 checkpoint: ${SAM3_CHECKPOINT}" >&2; exit 1; }

for fold in ${FOLDS}; do
  data_dir="${STAGE1_FOLD_DATA_DIR}/fold${fold}"
  [[ -d "${data_dir}/train" && -d "${data_dir}/valid" ]] || { echo "Missing fold data: ${data_dir}" >&2; exit 1; }
  config="${CONFIG_DIR}/fold${fold}.yaml"
  output_dir="${OUTPUT_ROOT}/fold${fold}/rank16_lr_2e-4"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/render_config.py" \
    --input "${REPO_ROOT}/configs/stage1_supervised_fold${fold}.yaml" \
    --output "${config}" \
    --checkpoint "${SAM3_CHECKPOINT}" \
    --data-dir "${data_dir}" \
    --output-dir "${output_dir}"
  echo "Stage 1: fold ${fold} on CUDA device ${DEVICE}"
  "${PYTHON_BIN}" "${REPO_ROOT}/training/train_sam3_lora_native.py" \
    --config "${config}" --device "${DEVICE}" "$@"
done

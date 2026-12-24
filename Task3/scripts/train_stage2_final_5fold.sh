#!/usr/bin/env bash
# Stage 2: the final submitted self-training recipe (five folds, pseudo loss lambda=0.5).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
FOLDS="${FOLDS:-0 1 2 3 4}"
DEVICE="${DEVICE:-0}"
CONFIG_DIR="${CONFIG_DIR:-${REPO_ROOT}/work/stage2_configs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/stage2_final_lambda_0.5}"

: "${SAM3_CHECKPOINT:?Set SAM3_CHECKPOINT to the offline sam3.pt base checkpoint.}"
: "${STAGE2_FOLD_DATA_DIR:?Run build_stage2_5fold.sh and set STAGE2_FOLD_DATA_DIR.}"
[[ -f "${SAM3_CHECKPOINT}" ]] || { echo "Missing SAM3 checkpoint: ${SAM3_CHECKPOINT}" >&2; exit 1; }

for fold in ${FOLDS}; do
  data_dir="${STAGE2_FOLD_DATA_DIR}/fold${fold}"
  [[ -d "${data_dir}/train" && -d "${data_dir}/valid" ]] || { echo "Missing fold data: ${data_dir}" >&2; exit 1; }
  config="${CONFIG_DIR}/fold${fold}.yaml"
  output_dir="${OUTPUT_ROOT}/fold${fold}/rank16_lr_2e-4"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/render_config.py" \
    --input "${REPO_ROOT}/configs/stage2_final_fold${fold}.yaml" \
    --output "${config}" \
    --checkpoint "${SAM3_CHECKPOINT}" \
    --data-dir "${data_dir}" \
    --output-dir "${output_dir}"
  echo "Stage 2 (lambda=0.5): fold ${fold} on CUDA device ${DEVICE}"
  "${PYTHON_BIN}" "${REPO_ROOT}/training/train_sam3_lora_native.py" \
    --config "${config}" --device "${DEVICE}" "$@"
done

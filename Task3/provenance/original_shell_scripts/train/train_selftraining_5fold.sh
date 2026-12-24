#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

FOLD_DATA_ROOT="${FOLD_DATA_ROOT:-data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50_5fold}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/self_training/mvaa_task3_tta_union_s03_fixmatch095_top50_5fold_lambda_0.2}"
RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"
FOLDS="${FOLDS:-0 1 2 3 4}"

export LR="${LR:-2e-4}"
export RANK="${RANK:-16}"
export PSEUDO_LOSS_WEIGHT="${PSEUDO_LOSS_WEIGHT:-0.2}"
export SOURCE_BALANCED_BATCH="${SOURCE_BALANCED_BATCH:-1}"
export LABELED_PER_BATCH="${LABELED_PER_BATCH:-2}"
export PSEUDO_PER_BATCH="${PSEUDO_PER_BATCH:-2}"
export SOURCE_BALANCED_EPOCH_MODE="${SOURCE_BALANCED_EPOCH_MODE:-labeled}"

if [ ! -d "${FOLD_DATA_ROOT}" ]; then
  echo "Missing fold data root: ${FOLD_DATA_ROOT}" >&2
  echo "Run: sh/build_mvaa_task3_5fold_selftrain.sh" >&2
  exit 1
fi

for fold in ${FOLDS}; do
  fold_data_dir="${FOLD_DATA_ROOT}/fold${fold}"
  if [ ! -d "${fold_data_dir}/train" ] || [ ! -d "${fold_data_dir}/valid" ]; then
    echo "Missing fold${fold} train/valid under: ${fold_data_dir}" >&2
    exit 1
  fi

  export DATA_DIR="${fold_data_dir}"
  export OUTPUT_DIR="${OUTPUT_ROOT}/fold${fold}/${RUN_NAME}"

  echo "============================================================"
  echo "Training fold${fold}"
  echo "Data dir: ${DATA_DIR}"
  echo "Output dir: ${OUTPUT_DIR}"
  echo "LR: ${LR} | RANK: ${RANK}"
  echo "Pseudo loss weight: ${PSEUDO_LOSS_WEIGHT}"
  echo "Batch source balance: ${LABELED_PER_BATCH} labeled + ${PSEUDO_PER_BATCH} pseudo"
  echo "Epoch mode: ${SOURCE_BALANCED_EPOCH_MODE}"
  echo "============================================================"

  "${SCRIPT_DIR}/train_mvaa_task3_lora.sh" "$@"
done

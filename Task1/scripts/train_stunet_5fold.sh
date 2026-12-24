#!/usr/bin/env bash
# Train the five STU-Net folds from the exact final Task501 split and plan.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
FOLDS="${FOLDS:-0 1 2 3 4}"
RUN_PREPROCESSING="${RUN_PREPROCESSING:-1}"
USE_FINAL_PLAN="${USE_FINAL_PLAN:-1}"

: "${NNUNET_RAW_DATA_BASE:?Set NNUNET_RAW_DATA_BASE (parent that contains nnUNet_raw_data).}"
: "${NNUNET_PREPROCESSED:?Set NNUNET_PREPROCESSED.}"
: "${NNUNET_RESULTS:?Set NNUNET_RESULTS.}"
: "${STUNET_PRETRAINED_WEIGHTS:?Set STUNET_PRETRAINED_WEIGHTS to STU_Base.model.}"

export nnUNet_raw_data_base="${NNUNET_RAW_DATA_BASE}"
export nnUNet_preprocessed="${NNUNET_PREPROCESSED}"
export RESULTS_FOLDER="${NNUNET_RESULTS}"
export PYTHONPATH="${REPO_ROOT}/stunet${PYTHONPATH:+:${PYTHONPATH}}"

TASK_NAME="Task501_MVAA_T1CT"
TASK_PREPROCESSED_DIR="${nnUNet_preprocessed}/${TASK_NAME}"
mkdir -p "${TASK_PREPROCESSED_DIR}"
cp "${REPO_ROOT}/configs/stunet_splits_final.pkl" "${TASK_PREPROCESSED_DIR}/splits_final.pkl"

if [[ "${RUN_PREPROCESSING}" == "1" ]]; then
  "${PYTHON_BIN}" -m nnunet.experiment_planning.nnUNet_plan_and_preprocess -t 501 --verify_dataset_integrity
fi

if [[ "${USE_FINAL_PLAN}" == "1" ]]; then
  cp "${REPO_ROOT}/configs/stunet_final_plans.pkl" \
    "${TASK_PREPROCESSED_DIR}/nnUNetPlansv2.1_plans_3D.pkl"
fi

for fold in ${FOLDS}; do
  echo "Training STU-Net fold ${fold}"
  "${PYTHON_BIN}" -m nnunet.run.run_training \
    3d_fullres STUNetTrainer_base_ft Task501_MVAA_T1CT "${fold}" \
    -p nnUNetPlansv2.1 \
    -pretrained_weights "${STUNET_PRETRAINED_WEIGHTS}"
done

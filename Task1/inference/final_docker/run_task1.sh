#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${MVAA_INPUT_DIR:-/input}"
OUTPUT_DIR="${MVAA_OUTPUT_DIR:-/output}"
WORK_ROOT="${MVAA_WORK_DIR:-/work}"
WORK_DIR="${MVAA_T1_WORK_DIR:-${WORK_ROOT}/task1}"
THRESHOLD="${MVAA_T1_THRESHOLD:-0.40}"
TASK12_PYTHON="${MVAA_TASK12_PYTHON:-python}"

mkdir -p "${OUTPUT_DIR}/t1_ct" "${WORK_DIR}"

args=(
  --input-dir "${INPUT_DIR}"
  --output-dir "${OUTPUT_DIR}/t1_ct"
  --work-dir "${WORK_DIR}"
  --threshold "${THRESHOLD}"
)

"${TASK12_PYTHON}" /workspace/src/task1/infer.py "${args[@]}"

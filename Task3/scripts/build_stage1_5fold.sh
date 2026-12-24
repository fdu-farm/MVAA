#!/usr/bin/env bash
# Construct the video-level labelled-only five folds for stage 1.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${LABELED_DATA_DIR:?Set LABELED_DATA_DIR to the COCO labelled dataset.}"
: "${STAGE1_FOLD_DATA_DIR:?Set STAGE1_FOLD_DATA_DIR for the generated five folds.}"

COPY_MODE="${COPY_MODE:-symlink}"
OVERWRITE="${OVERWRITE:-0}"
args=(--source-data-dir "${LABELED_DATA_DIR}" --output-root "${STAGE1_FOLD_DATA_DIR}" --folds 5 --copy-mode "${COPY_MODE}")
[[ "${OVERWRITE}" == "1" ]] && args+=(--overwrite)
"${PYTHON_BIN}" "${REPO_ROOT}/training/build_mvaa_task3_5fold_dataset.py" "${args[@]}" "$@"

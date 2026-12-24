#!/usr/bin/env bash
# Build the video-level five folds containing labelled and generated pseudo labels.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${SELFTRAIN_SOURCE_DIR:?Run generate_stage1_pseudo_labels.sh and set SELFTRAIN_SOURCE_DIR.}"
: "${STAGE2_FOLD_DATA_DIR:?Set STAGE2_FOLD_DATA_DIR for the generated five folds.}"

COPY_MODE="${COPY_MODE:-symlink}"
OVERWRITE="${OVERWRITE:-0}"
args=(--source-data-dir "${SELFTRAIN_SOURCE_DIR}" --output-root "${STAGE2_FOLD_DATA_DIR}" --folds 5 --copy-mode "${COPY_MODE}")
[[ "${OVERWRITE}" == "1" ]] && args+=(--overwrite)
"${PYTHON_BIN}" "${REPO_ROOT}/training/build_mvaa_task3_5fold_dataset.py" "${args[@]}" "$@"

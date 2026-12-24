#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"

SOURCE_DATA_DIR="${SOURCE_DATA_DIR:-data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50_5fold}"
FOLDS="${FOLDS:-5}"
COPY_MODE="${COPY_MODE:-symlink}"
OVERWRITE="${OVERWRITE:-1}"

args=(
  --source-data-dir "${SOURCE_DATA_DIR}"
  --output-root "${OUTPUT_ROOT}"
  --folds "${FOLDS}"
  --copy-mode "${COPY_MODE}"
)

if [ "${OVERWRITE}" = "1" ]; then
  args+=(--overwrite)
fi

exec "${PYTHON_BIN}" build_mvaa_task3_5fold_dataset.py "${args[@]}" "$@"

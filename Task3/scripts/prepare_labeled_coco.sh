#!/usr/bin/env bash
# Convert Task-3 labelled image/mask folders to the COCO-RLE layout used by SAM3.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${TRAIN_ROOT:?Set TRAIN_ROOT, containing images/ and masks/.}"
: "${LABELED_DATA_DIR:?Set LABELED_DATA_DIR, the COCO output directory.}"

CATEGORY_NAME="${CATEGORY_NAME:-mitral valve}"
LINK_MODE="${LINK_MODE:-symlink}"
MASK_THRESHOLD="${MASK_THRESHOLD:-0}"
MIN_AREA="${MIN_AREA:-1}"
OVERWRITE="${OVERWRITE:-0}"

args=(
  --train-root "${TRAIN_ROOT}"
  --output-dir "${LABELED_DATA_DIR}"
  --category-name "${CATEGORY_NAME}"
  --mask-threshold "${MASK_THRESHOLD}"
  --min-area "${MIN_AREA}"
  --link-mode "${LINK_MODE}"
)
[[ -n "${VALID_ROOT:-}" ]] && args+=(--valid-root "${VALID_ROOT}")
[[ "${OVERWRITE}" == "1" ]] && args+=(--overwrite)

"${PYTHON_BIN}" "${REPO_ROOT}/training/prepare_images_masks_to_coco.py" "${args[@]}" "$@"
if [[ -z "${VALID_ROOT:-}" ]]; then
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/ensure_empty_valid_split.py" --data-dir "${LABELED_DATA_DIR}"
fi

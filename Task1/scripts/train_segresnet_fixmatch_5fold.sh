#!/usr/bin/env bash
# Train the five final SegResNet online-FixMatch/CutMix folds sequentially.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
FOLDS="${FOLDS:-0 1 2 3 4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/segresnet_fixmatch}"
CACHE_ROOT="${CACHE_ROOT:-${REPO_ROOT}/work/fixmatch_unlabeled_cache}"

: "${DATA_ROOT:?Set DATA_ROOT to the Task-1 data root used by the datalist.}"
DATALIST="${DATALIST:-${REPO_ROOT}/work/datalist_5fold.json}"
if [[ ! -f "${DATALIST}" ]]; then
  echo "Missing datalist: ${DATALIST}" >&2
  echo "Run tools/build_segresnet_datalist.py first." >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}" "${CACHE_ROOT}"
for fold in ${FOLDS}; do
  BUNDLE_ROOT="${OUTPUT_ROOT}/fold${fold}"
  CONFIG_PATH="${BUNDLE_ROOT}/hyper_parameters.yaml"
  "${PYTHON_BIN}" "${REPO_ROOT}/tools/render_segresnet_config.py" \
    --template "${REPO_ROOT}/provenance/final_configs/segresnet_fold${fold}_hyper_parameters.yaml" \
    --output "${CONFIG_PATH}" \
    --bundle-root "${BUNDLE_ROOT}" \
    --data-root "${DATA_ROOT}" \
    --datalist "${DATALIST}" \
    --unlabeled-cache "${CACHE_ROOT}/fold${fold}" \
    --fold "${fold}"
  echo "Training SegResNet FixMatch/CutMix fold ${fold} on GPU ${GPU_ID}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" \
    "${REPO_ROOT}/segresnet_fixmatch/scripts/train.py" run --config_file="${CONFIG_PATH}"
done

#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-0}"
FOLD_SPEC="${2:-0,1,2,3,4}"
PYTHON_BIN="${PYTHON_BIN:-/mnt/nas1/disk02/jiexu/.conda/envs/UniSeg/bin/python}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

expand_folds() {
  local spec="$1"
  local token start end fold
  spec="${spec//,/ }"
  for token in ${spec}; do
    if [[ "${token}" =~ ^[0-4]$ ]]; then
      echo "${token}"
    elif [[ "${token}" =~ ^([0-4])-([0-4])$ ]]; then
      start="${BASH_REMATCH[1]}"
      end="${BASH_REMATCH[2]}"
      if (( start > end )); then
        echo "Invalid fold range: ${token}" >&2
        return 1
      fi
      for (( fold=start; fold<=end; fold++ )); do
        echo "${fold}"
      done
    else
      echo "Invalid fold spec token: ${token}. Use examples like '0', '1,3,4', or '1-3'." >&2
      return 1
    fi
  done
}

mapfile -t FOLDS < <(expand_folds "${FOLD_SPEC}")

for FOLD in "${FOLDS[@]}"; do
  echo "Training online FixMatch+CutMix segresnet_${FOLD} on CUDA_VISIBLE_DEVICES=${GPU_ID}"
  CONFIG_DIR="${ROOT_DIR}/segresnet_${FOLD}/configs"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" "${ROOT_DIR}/segresnet_${FOLD}/scripts/train.py" run \
    --config_file="${CONFIG_DIR}/hyper_parameters.yaml"
done

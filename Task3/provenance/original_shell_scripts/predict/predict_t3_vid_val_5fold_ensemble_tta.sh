#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TTA="${TTA:-all-flips}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/pred/pred_masks_sam3_5fold_union_tta_512x288}"
export DETAILS_NAME="${DETAILS_NAME:-prediction_details_5fold_tta.json}"

exec "${SCRIPT_DIR}/predict_t3_vid_val_5fold_ensemble_no_tta.sh" "$@"

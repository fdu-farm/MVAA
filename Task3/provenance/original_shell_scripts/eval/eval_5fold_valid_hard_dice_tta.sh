#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TTA="${TTA:-all-flips}"
export OUTPUT_BASENAME="${OUTPUT_BASENAME:-valid_hard_dice_tta_all_flips}"

exec "${SCRIPT_DIR}/eval_5fold_valid_hard_dice.sh" "$@"

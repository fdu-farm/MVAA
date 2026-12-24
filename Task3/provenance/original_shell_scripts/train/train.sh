#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DEVICES=1 "${SCRIPT_DIR}/../sweep/sweep_lr_from_sam3.sh"
DEVICES=1 "${SCRIPT_DIR}/../sweep/sweep_lr_from_medsam3_lora.sh"

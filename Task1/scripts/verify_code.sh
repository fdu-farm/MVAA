#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
"${PYTHON_BIN}" -m compileall -q "${REPO_ROOT}/tools" "${REPO_ROOT}/segresnet_fixmatch/scripts" "${REPO_ROOT}/stunet/nnunet"
"${PYTHON_BIN}" - "${REPO_ROOT}/configs/stunet_splits_final.json" "${REPO_ROOT}/configs/segresnet_final_fold_assignment.json" <<'PY'
import json
import sys
for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as handle:
        json.load(handle)
    print("valid JSON:", path)
PY

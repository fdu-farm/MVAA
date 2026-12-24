#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
"${PYTHON_BIN}" -m compileall -q "${REPO_ROOT}/scripts" "${REPO_ROOT}/training" "${REPO_ROOT}/inference/final_docker"
"${PYTHON_BIN}" - "${REPO_ROOT}/configs" "${REPO_ROOT}/provenance/fold_summary.json" <<'PY'
import json
import pathlib
import sys
import yaml
for path in pathlib.Path(sys.argv[1]).glob('*.yaml'):
    with path.open(encoding='utf-8') as handle:
        yaml.safe_load(handle)
    print('valid YAML:', path)
with open(sys.argv[2], encoding='utf-8') as handle:
    json.load(handle)
print('valid JSON:', sys.argv[2])
PY

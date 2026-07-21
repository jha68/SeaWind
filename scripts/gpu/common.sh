#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BARAM_GPU_ENV="${BARAM_GPU_ENV:-/config/gpu/baram.env}"
export BARAM_GPU_ENV
if [[ -x "${SCRIPT_DIR}/../../.venv/bin/python" ]]; then
    BARAM_PYTHON="${SCRIPT_DIR}/../../.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    BARAM_PYTHON="$(command -v python3)"
else
    echo "BARAM GPU CLI requires the repository .venv or python3" >&2
    exit 127
fi

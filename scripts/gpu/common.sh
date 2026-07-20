#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BARAM_GPU_ENV="${BARAM_GPU_ENV:-/config/gpu/baram.env}"
export BARAM_GPU_ENV

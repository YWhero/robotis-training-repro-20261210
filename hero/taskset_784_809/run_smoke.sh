#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/../site.sh"
hero_runtime_dirs
hero_training_environment
export CUDA_VISIBLE_DEVICES="MIG-31f5dd4e-7d1c-5856-b332-4593e15e6e2f"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1
exec "${PYTHON_BIN}" -B "${SCRIPT_DIR}/train.py" --output "${1:?output}" --micro-batch "${2:-4}" --workers 1 --smoke

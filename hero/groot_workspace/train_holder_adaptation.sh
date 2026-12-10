#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${SCRIPT_DIR}/../site.sh"
exec "${PYTHON_BIN}" "${HERO_ROOT}/holder_adaptation/train.py" "$@"

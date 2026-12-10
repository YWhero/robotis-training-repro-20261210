#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/hero_env.sh"
if [[ "${1:-}" == --help || "$#" == 0 ]]; then
    echo 'Usage: run_python.sh [--dry-run] helper.py [helper arguments]'
    echo 'Uses the restored .venv, caches under hero, and GR00T_REPO for imports.'
    exit 0
fi
if [[ "${1:-}" == --dry-run ]]; then
    shift
    hero_print_command "${PYTHON_BIN}" "$@"
    exit 0
fi
[[ -x "${PYTHON_BIN}" ]] || { echo "ERROR: missing Python ${PYTHON_BIN}" >&2; exit 1; }
hero_runtime_dirs
exec "${PYTHON_BIN}" "$@"

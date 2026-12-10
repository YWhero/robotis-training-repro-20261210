#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../hero_env.sh"
BOOTSTRAP_PYTHON="${BOOTSTRAP_PYTHON:-python3}"
RESTORE_TOOL="${HERO_ROOT}/restore_tools/restore.py"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: setup_environment.sh [--execute]'
    echo 'Default prints the source/environment restore plan; --execute runs it.'
    echo 'Uses pinned official source plus preserved local patches; the redundant source tarball is excluded.'
    exit 0
fi
[[ -f "${RESTORE_TOOL}" ]] || { echo "ERROR: restore tool missing: ${RESTORE_TOOL}" >&2; exit 1; }
case "${1:-}" in
    --execute) mode=--execute ;;
    ''|--plan|--dry-run) mode=--plan ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
esac
# Restoration explicitly permits downloads while training defaults to offline.
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
reuse_args=()
existing_conda="${HERO_CONDA_EXECUTABLE:-$(type -P conda || true)}"
if [[ -n "${existing_conda}" && -x "${existing_conda}" ]]; then
    reuse_args+=(--conda-executable "${existing_conda}")
fi
source_cache="${HERO_SOURCE_CACHE:-${HERO_ROOT}/../Isaac-GR00T}"
if [[ -d "${source_cache}/.git" ]]; then
    reuse_args+=(--source-cache "${source_cache}")
fi
exec "${BOOTSTRAP_PYTHON}" "${RESTORE_TOOL}" --target-root "${HERO_ROOT}" --components source,environment "${reuse_args[@]}" "${mode}"

#!/usr/bin/env bash
# Shared SAM worker and task selector, using the repository Conda environment.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source ./scripts/activate-conda.sh
exec python tools/start_task_labeling.py "$@"

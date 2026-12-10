#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
work="$PWD"
source ../../../../Isaac-GR00T-ttg/scripts/ttg_env.sh
export PYTHONPATH="$work:$GROOT_TTG_ROOT/scripts/masked_sequence:$GROOT_TTG_ROOT/scripts:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
export MASKED_SEQUENCE_WORK="$GROOT_TTG_ROOT/outputs/masked_sequence_20261120"
export TTG_SUPPORT_ROOT="$GROOT_TTG_ROOT/outputs/visionkl_ttg_20261125/runtime_support"
exec "$GROOT_TTG_PYTHON" -u "$work/train.py" "$@"


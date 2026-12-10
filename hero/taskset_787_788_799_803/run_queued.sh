#!/usr/bin/env bash
set -Eeuo pipefail
HERO='/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero'
source "${HERO}/site.sh"
exec "${PYTHON_BIN}" -B "${HERO}/taskset_787_788_799_803/queued_run.py" --run-root "$1"

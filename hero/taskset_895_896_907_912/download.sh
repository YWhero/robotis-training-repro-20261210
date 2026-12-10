#!/usr/bin/env bash
set -Eeuo pipefail
source /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/site.sh
export HF_HUB_OFFLINE=0
exec "$PYTHON_BIN" -u -B "$HERO_ROOT/taskset_895_896_907_912/fetch.py"

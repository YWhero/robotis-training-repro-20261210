#!/usr/bin/env bash
set -euo pipefail
HERO_ROOT="${HERO_ROOT:-/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero}"
export GR00T_REPO="${REPO_ROOT:-${TUNE_GR00T_REPO:-${HERO_ROOT}/grootn1.7_tune/Isaac-GR00T}}"
export HERO_TRAIN_PROFILE=tune_h40_stage1
exec "${HERO_ROOT}/groot_workspace/hero_train.sh" "$@"

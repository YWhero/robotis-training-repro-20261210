#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HERO_TRAIN_PROFILE=right_arm_730
exec "${SCRIPT_DIR}/hero_train.sh" "$@"

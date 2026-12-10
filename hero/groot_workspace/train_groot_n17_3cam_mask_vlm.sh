#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HERO_TRAIN_PROFILE=three_cam
exec "${SCRIPT_DIR}/hero_train.sh" "$@"

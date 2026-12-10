#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source scripts/ttg_env.sh
export WANDB_ENTITY=donggunkim-kyung-hee-university
export WANDB_MODE=online
exec "$GROOT_TTG_PYTHON" -u scripts/masked_sequence/supervise.py

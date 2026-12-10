#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/ttg_env.sh
export TTG_RUN_DIR="$PWD/outputs/task905_943_ttg/train"
export TTG_DATA_DIR="$PWD/datasets/task905_943"
export TTG_BATCH_SIZE=256
export TTG_MAX_STEPS=200000
export TTG_SAVE_STEPS=2000
export TTG_USE_WANDB=1
export TTG_WANDB_PROJECT=sh5-gr00t-ttg
export WANDB_ENTITY=donggunkim-kyung-hee-university
export TTG_PROBE_STEPS=0
"$GROOT_TTG_PYTHON" -u scripts/train_task905_ttg.py

#!/usr/bin/env bash
set -Eeuo pipefail
source /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/site.sh
unset WANDB_API_KEY
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$PYTHON_BIN" -u -B "$HERO_ROOT/taskset_895_896_907_912/extend_to_210k.py"

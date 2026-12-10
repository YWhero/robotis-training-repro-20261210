#!/usr/bin/env bash
set -Eeuo pipefail
source /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/site.sh
hero_runtime_dirs
hero_training_environment
export CUDA_VISIBLE_DEVICES=MIG-31f5dd4e-7d1c-5856-b332-4593e15e6e2f HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=1
exec /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/Isaac-GR00T/.venv/bin/python -B /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/taskset_784_809/train.py --output /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_784_809/smoke_2026-10-15_11-01-23 --resume /NHNHOME/WORKSPACE/26motir001_D/intern_team/hero/groot_workspace/checkpoints/taskset_784_809/smoke_2026-10-15_11-01-23/checkpoint-2 --micro-batch 4 --workers 1 --smoke --smoke-steps 3

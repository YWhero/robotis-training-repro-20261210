#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODALITY_CONFIG_PATH="${script_dir}/configs/groot_n17_3cam_arms16_h20_config.py" \
USE_STAGE1_VISION=1 \
EXPECTED_ACTION_HORIZON=20 \
OUTPUT_DIR="${script_dir}/checkpoints/Groot-n17-pickup-trash-3cam-arms16-h20-stage1vision" \
WANDB_PROJECT="groot-n17-3cam-arms16-h20-stage1vision" \
TMUX_SESSION="groot_n17_3cam_arms16_h20_stage1vision" \
LOG_FILE="${script_dir}/logs/groot_n17_3cam_arms16_h20_stage1vision.log" \
exec "${script_dir}/train_groot_n17_3cam_arms16_h40_stage1vision.sh" "$@"

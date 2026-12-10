#!/usr/bin/env bash
set -euo pipefail
cd /NHNHOME/WORKSPACE/26motir001_D/intern_team/hand_intern/sw_tuning/yw_tuning
run_root="$PWD/runs/whitepad_target_b_20261202"
export HF_HUB_OFFLINE=0
export WANDB_ENTITY=donggunkim-kyung-hee-university
export HF_HUB_DISABLE_TELEMETRY=1
trap 'result=$?; printf "{\"exit_code\":%s,\"finished_kst\":\"%s\"}\n" "$result" "$(TZ=Asia/Seoul date --iso-8601=seconds)" > "$run_root/exit.json"' EXIT
bash run.sh train B --run "$run_root/train" \
    --steps 50000 --batch 128 --grad-accum 1 \
    --eval-steps 2000 --save-steps 10000 \
    --vlm "$PWD/../checkpoints/vision/task905_943_vision_kl_whitepad_20261201-vlm.safetensors" \
    --hf-repo Dongkkka/Task905-943-GR00T-WhitePad-TargetB-50k-20261202 \
    --wandb 2>&1 | tee "$run_root/train.log"

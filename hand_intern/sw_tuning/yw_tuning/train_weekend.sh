#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

weekend_run=${1:?provide a new run directory under runs/}
save_steps=${YW_WEEKEND_SAVE_STEPS:-5000}
wandb_args=()
if [[ ${2:-} == --wandb ]]; then
    wandb_args=(--wandb)
fi
mkdir -- "$weekend_run"
if [[ -n ${YW_WEEKEND_REVIEWED_PLANNER:-} ]]; then
    ln -- "$YW_WEEKEND_REVIEWED_PLANNER" "$weekend_run/reviewed_planner.pt"
fi
stage=B
write_status() {
    printf '%s\t%s\t%s\n' "$(TZ=Asia/Seoul date --iso-8601=seconds)" "$stage" "$1" >> "$weekend_run/status.tsv"
}
trap 'result=$?; write_status "exit=$result"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

write_status 'started'
bash run.sh train B --run "$weekend_run/B" \
    --steps 20000 --batch 8 --grad-accum 4 --eval-steps 1000 --save-steps "$save_steps" \
    "${wandb_args[@]}" 2>&1 | tee "$weekend_run/B.log"
test -s "$weekend_run/B/checkpoint-20000/complete.json"
write_status 'completed'

stage=C
if [[ -s "$weekend_run/reviewed_planner.pt" ]]; then
    planner="$weekend_run/reviewed_planner.pt"
    c_steps=20000
    c_save_steps=$save_steps
    extra=()
    write_status 'started with reviewed planner'
else
    planner=prepared/pilot_planner.pt
    c_steps=5000
    c_save_steps=5000
    extra=(--allow-pilot)
    write_status 'started with pilot planner'
fi
bash run.sh train C --run "$weekend_run/C" \
    --steps "$c_steps" --batch 8 --grad-accum 4 --eval-steps 1000 --save-steps "$c_save_steps" \
    --planner "$planner" "${extra[@]}" "${wandb_args[@]}" 2>&1 | tee "$weekend_run/C.log"
test -s "$weekend_run/C/checkpoint-$c_steps/complete.json"
write_status 'completed'

#!/usr/bin/env bash
set -Eeuo pipefail
HERO=/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero
ROOT="$HERO/groot_workspace/checkpoints/taskset_786_790_864_866_unified/2026-10-29_16-19-59_unified_sf50k"
PAUSE="$ROOT/training/performance_tuning.pause"
EXPECTED=docker-533924da83fd4ea2cbaec5472f7ef04f5a42dc9afb59b331c10f18f85c2df828.scope
[[ "$(cat /etc/hostname)" == Robotis && "$(cat /proc/1/cgroup)" == *"$EXPECTED"* ]] || exit 99
printf 'SF_TUNING_HOLD checkpoint-53000; waiting for verified configuration\n'
while [[ -f "$PAUSE" ]]; do sleep 10; done
printf 'SF_TUNING_RESUME\n'
bash "$HERO/taskset_786_790_864_866_unified/run_pipeline.sh" "$ROOT" 2>&1 | tee -a "$ROOT/performance_tuning_resume.log"

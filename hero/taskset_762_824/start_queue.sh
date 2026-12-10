#!/usr/bin/env bash
set -Eeuo pipefail
HERO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$HERO_ROOT/site.sh"
readarray -t fields < <("$PYTHON_BIN" -B - "$HERO_ROOT/taskset_762_824/current_job.json" <<'PYINNER'
import json,sys
p=json.load(open(sys.argv[1]));print(p['tmux_socket']);print(p['tmux_session']);print(p['run_root'])
PYINNER
)
socket="${fields[0]}"; session="${fields[1]}"; run_root="${fields[2]}"
if tmux -S "$socket" has-session -t "$session" 2>/dev/null; then
  dead="$(tmux -S "$socket" display-message -p -t "$session:queue" '#{pane_dead}')"
  if [[ "$dead" == 1 ]]; then
    tmux -S "$socket" respawn-pane -t "$session:queue" "bash '$run_root/run_queue.sh'"
  else
    printf 'Queue is already active: %s\n' "$session"
  fi
else
  tmux -S "$socket" new-session -d -s "$session" -n queue "bash '$run_root/run_queue.sh'"
  tmux -S "$socket" set-option -w -t "$session:queue" remain-on-exit on
  tmux -S "$socket" new-window -d -t "$session" -n training "tail -n 30 -F '$run_root/training.log'"
fi
if ! tmux -S "$socket" list-windows -t "$session" -F '#{window_name}' | rg -qx status; then
  tmux -S "$socket" new-window -d -t "$session" -n status "tail -n 8 -F '$run_root/queue.log'"
fi
tmux -S "$socket" select-window -t "$session:status"
printf 'tmux -S %q attach -t %q\n' "$socket" "$session"

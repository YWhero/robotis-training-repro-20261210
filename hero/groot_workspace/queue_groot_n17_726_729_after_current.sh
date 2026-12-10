#!/usr/bin/env bash
set -euo pipefail
# Original queue tracked a PID from the old server and automatically uploaded
# checkpoints to Hugging Face. It is preserved for reference under originals.
echo 'The old queue belongs to an old-server PID and cannot be restarted here.' >&2
echo 'Start the restored Tasks 726-729 training explicitly after the current job finishes:' >&2
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
printf '  DATASET_PATH=/your/new/dataset USE_TMUX=0 %q --dry-run\n' "${SCRIPT_DIR}/train_groot_n17_726_729_right_arm_only.sh" >&2
exit 2

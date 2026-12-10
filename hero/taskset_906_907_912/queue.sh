#!/usr/bin/env bash
set -euo pipefail
code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${code_dir}/../site.sh"
run_dir="${1:?Specify the new run directory}"
previous="${2:?Specify the preceding run directory}"
hero_assert_write_path run_dir "${run_dir}"
mkdir -p "${run_dir}"
printf 'queued_waiting_for_core_training\n' > "${run_dir}/phase"
printf 'Waiting for completed core training and GPU trainer exit in %s\n' "${previous}"
previous_finished() {
    "${PYTHON_BIN}" -B - "${previous}" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
try:
    phase = (run / 'phase').read_text().strip()
    result = json.loads((run / 'training/training_complete.json').read_text())
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if phase in {'publishing', 'complete'} and result['steps'] == 35000
                 and not result['smoke'] else 1)
PY
}
until previous_finished; do
    sleep 15
done
printf 'queued_waiting_for_disk\n' > "${run_dir}/phase"
while ! "${PYTHON_BIN}" -B -c 'import shutil,sys; sys.exit(shutil.disk_usage(sys.argv[1]).free < 90*2**30)' "${run_dir}"; do
    sleep 30
done
printf 'Core training completed. Starting the queued three-task run.\n'
bash "${code_dir}/run.sh" "${run_dir}"

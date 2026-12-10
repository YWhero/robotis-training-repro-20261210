#!/usr/bin/env bash
set -euo pipefail
code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${code_dir}/../site.sh"
run_dir="${1:?Specify the run directory}"
output="${run_dir}/training"
until [[ -s "${output}/recipe.json" ]]; do
    sleep 15
done
export HF_HUB_OFFLINE=0
"${PYTHON_BIN}" -Bu "${code_dir}/publish.py" "${output}" --watch-milestones 2>&1 | tee -a "${run_dir}/milestone_upload.log"

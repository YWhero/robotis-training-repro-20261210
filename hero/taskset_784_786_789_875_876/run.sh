#!/usr/bin/env bash
set -euo pipefail
code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export GR00T_REPO="${code_dir}/runtime"
source "${code_dir}/../site.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run_dir="${1:?Specify the run directory}"
hero_assert_write_path run_dir "${run_dir}"
mkdir -p "${run_dir}"
output="${run_dir}/training"
if [[ ! -f "${output}/training_complete.json" ]]; then
    unset WANDB_API_KEY
    printf 'waiting_for_wandb_login\n' > "${run_dir}/phase"
    while ! "${PYTHON_BIN}" -Bu "${code_dir}/wandb_account.py"; do
        sleep 30
    done
    printf 'training\n' > "${run_dir}/phase"
    resume_args=()
    if [[ -d "${output}" ]]; then
        latest="$(HF_HUB_OFFLINE=0 "${PYTHON_BIN}" -Bu "${code_dir}/publish.py" "${output}" --restore-latest)"
        resume_args+=(--resume "${latest}")
    fi
    "${PYTHON_BIN}" -Bu "${code_dir}/train.py" --output "${output}" \
        --micro-batch 128 --effective-batch 128 --max-steps 25000 --save-steps 2000 \
        --workers 0 "${resume_args[@]}" 2>&1 | tee -a "${run_dir}/train.log"
fi
printf 'publishing\n' > "${run_dir}/phase"
export HF_HUB_OFFLINE=0
for delay in 30 120 300 900 1800; do
    if "${PYTHON_BIN}" -Bu "${code_dir}/publish.py" "${output}" 2>&1 | tee -a "${run_dir}/publish.log"; then
        printf 'complete\n' > "${run_dir}/phase"
        exit 0
    fi
    sleep "${delay}"
done
"${PYTHON_BIN}" -Bu "${code_dir}/publish.py" "${output}" 2>&1 | tee -a "${run_dir}/publish.log"
printf 'complete\n' > "${run_dir}/phase"

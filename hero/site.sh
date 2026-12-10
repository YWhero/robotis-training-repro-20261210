#!/usr/bin/env bash
# Source before using the restored training environment. No training is started.
export HERO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${HERO_ROOT}/groot_workspace/hero_env.sh"
hero_validate_runtime_paths || return 1
export NUM_GPUS="${NUM_GPUS:-1}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export USE_TMUX="${USE_TMUX:-0}"
export USE_WANDB="${USE_WANDB:-0}"
export NO_ALBUMENTATIONS_UPDATE=1
export UV_LINK_MODE=copy
export CONDA_PKGS_DIRS="${HERO_ROOT}/.cache/conda/pkgs"
export CONDA_ENVS_PATH="${HERO_ROOT}/runtimes"
export CONDARC="${HERO_ROOT}/.config/conda/condarc"
export CONDA_REGISTER_ENVS=false
export VIRTUAL_ENV="${DEPENDENCY_VENV}"
export PIP_CONFIG_FILE=/dev/null
export HARDWARE_PROFILE=robotis_b200_mig_single
# These flags prevent a tools invocation from discovering another user's packages.
export PYTHONNOUSERSITE=1
unset PYTHONHOME

#!/usr/bin/env bash
# Source this file to place runtime caches and temporary files under hero.
# Sourcing alone creates no directories and installs no packages.
HERO_ROOT="${HERO_ROOT:-/NHNHOME/WORKSPACE/26motir001_D/intern_team/hero}"
export HERO_ROOT
WORKSPACE_DIR="${WORKSPACE_DIR:-${HERO_ROOT}/groot_workspace}"
TUNE_ROOT="${TUNE_ROOT:-${HERO_ROOT}/grootn1.7_tune}"
GR00T_REPO="${GR00T_REPO:-${REPO_ROOT:-${HERO_ROOT}/Isaac-GR00T}}"
DEPENDENCY_VENV="${DEPENDENCY_VENV:-${HERO_ROOT}/Isaac-GR00T/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${DEPENDENCY_VENV}/bin/python}"
export WORKSPACE_DIR TUNE_ROOT GR00T_REPO DEPENDENCY_VENV PYTHON_BIN
export PATH="${DEPENDENCY_VENV}/bin:${HERO_ROOT}/runtimes/python310/bin:${HERO_ROOT}/tools/bin:${PATH}"
export LD_LIBRARY_PATH="${HERO_ROOT}/runtimes/python310/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
HERO_CACHE_ROOT="${HERO_CACHE_ROOT:-${HERO_ROOT}/.cache}"
export HERO_CACHE_ROOT
export XDG_CACHE_HOME="${HERO_CACHE_ROOT}"
export XDG_CONFIG_HOME="${HERO_ROOT}/.config"
export XDG_DATA_HOME="${HERO_ROOT}/.local/share"
export XDG_STATE_HOME="${HERO_ROOT}/.local/state"
export HF_HOME="${HERO_CACHE_ROOT}/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export HF_ASSETS_CACHE="${HF_HOME}/assets"
export HF_XET_CACHE="${HF_HOME}/xet"
# Restore downloads run separately. Training uses explicitly restored local assets.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_CACHE_DIR="${HERO_CACHE_ROOT}/uv"
export UV_PYTHON_INSTALL_DIR="${HERO_ROOT}/runtimes/uv-python"
export UV_TOOL_DIR="${HERO_ROOT}/tools/uv"
export UV_TOOL_BIN_DIR="${HERO_ROOT}/tools/bin"
export UV_PROJECT_ENVIRONMENT="${DEPENDENCY_VENV}"
export PIP_CACHE_DIR="${HERO_CACHE_ROOT}/pip"
export TORCH_HOME="${HERO_CACHE_ROOT}/torch"
export TORCH_EXTENSIONS_DIR="${HERO_CACHE_ROOT}/torch_extensions"
export TRITON_CACHE_DIR="${HERO_CACHE_ROOT}/triton"
export CUDA_CACHE_PATH="${HERO_CACHE_ROOT}/cuda"
export NUMBA_CACHE_DIR="${HERO_CACHE_ROOT}/numba"
export MPLCONFIGDIR="${HERO_CACHE_ROOT}/matplotlib"
export WANDB_DIR="${HERO_ROOT}/logs/wandb"
export WANDB_CACHE_DIR="${HERO_CACHE_ROOT}/wandb"
export WANDB_CONFIG_DIR="${HERO_ROOT}/.config/wandb"
export TMPDIR="${HERO_ROOT}/tmp"
export TMP="${TMPDIR}" TEMP="${TMPDIR}"
export PYTHONPATH="${GR00T_REPO}:${WORKSPACE_DIR}:${PYTHONPATH:-}"
export PYTHONPYCACHEPREFIX="${HERO_CACHE_ROOT}/pycache"
export PYTHONNOUSERSITE=1
unset HF_HUB_ENABLE_HF_TRANSFER

hero_assert_write_path() {
    local label="$1" path="$2" resolved_root resolved_path
    resolved_root="$(realpath -m -- "${HERO_ROOT}")"
    resolved_path="$(realpath -m -- "${path}")"
    case "${resolved_path}" in
        "${resolved_root}"|"${resolved_root}"/*) return 0 ;;
        *)
            printf 'ERROR: %s resolves outside HERO_ROOT: %s\n' "${label}" "${resolved_path}" >&2
            printf 'Place writable outputs and private dataset metadata inside %s.\n' "${HERO_ROOT}" >&2
            return 1
            ;;
    esac
}

hero_validate_runtime_paths() {
    local variable
    for variable in HERO_CACHE_ROOT TMPDIR HF_HOME HF_HUB_CACHE HF_ASSETS_CACHE HF_XET_CACHE \
        UV_CACHE_DIR UV_PYTHON_INSTALL_DIR UV_TOOL_DIR UV_TOOL_BIN_DIR UV_PROJECT_ENVIRONMENT \
        PIP_CACHE_DIR TORCH_HOME TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR CUDA_CACHE_PATH \
        NUMBA_CACHE_DIR MPLCONFIGDIR WANDB_DIR WANDB_CACHE_DIR WANDB_CONFIG_DIR \
        PYTHONPYCACHEPREFIX XDG_CONFIG_HOME XDG_DATA_HOME XDG_STATE_HOME; do
        hero_assert_write_path "${variable}" "${!variable}" || return 1
    done
}

hero_validate_dataset_metadata() {
    local dataset="$1" suffix
    # Videos and parquet data may reference external read-only storage, while
    # these original preparation routines rewrite metadata under a private root.
    hero_assert_write_path DATASET_PATH "${dataset}" || return 1
    for suffix in meta meta/modality.json meta/episodes.jsonl meta/stats.json meta/relative_stats.json; do
        hero_assert_write_path "DATASET_PATH/${suffix}" "${dataset}/${suffix}" || return 1
    done
}

hero_runtime_dirs() {
    hero_validate_runtime_paths || return 1
    mkdir -p "${HERO_ROOT}/tmp" "${TMPDIR}" "${HF_HUB_CACHE}" "${HF_ASSETS_CACHE}" \
        "${HF_XET_CACHE}" "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" "${TORCH_HOME}" \
        "${TORCH_EXTENSIONS_DIR}" "${TRITON_CACHE_DIR}" "${CUDA_CACHE_PATH}" \
        "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" "${WANDB_DIR}" \
        "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${PYTHONPYCACHEPREFIX}" \
        "${XDG_CONFIG_HOME}" "${XDG_DATA_HOME}" "${XDG_STATE_HOME}"
}

hero_print_command() {
    printf '  '
    printf '%q ' "$@"
    printf '\n'
}

hero_training_environment() {
    export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
    export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
    export LOGURU_LEVEL="${LOGURU_LEVEL:-INFO}"
    export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
    export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
    export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
    export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
}

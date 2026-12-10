#!/usr/bin/env bash
# Usage: source scripts/activate-conda.sh
_tuning_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
_tuning_env="$_tuning_root/.conda/envs/tuning"
if [[ ! -f "$_tuning_env/conda-meta/history" ]]; then
    echo "Missing Conda environment: $_tuning_env" >&2
    return 1
fi
if command -v conda >/dev/null 2>&1; then
    _conda_base="$(conda info --base)" || return 1
    source "$_conda_base/etc/profile.d/conda.sh"
    conda activate "$_tuning_env" || return 1
else
    # The local environment remains usable when its original Conda base is absent.
    export CONDA_PREFIX="$_tuning_env"
fi
export PATH="$CONDA_PREFIX/bin:$PATH"
hash -r
export TUNING_RUNTIME=conda
export PYTHONNOUSERSITE=1  # Keep ~/.local packages out of this pinned environment.
if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
else
    unset CUDA_HOME
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTHONPATH="$_tuning_root/tools:$_tuning_root/Isaac-GR00T:$_tuning_root/cache/segmentation/sam2-source${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NO_ALBUMENTATIONS_UPDATE=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
cd "$_tuning_root"
unset _tuning_root _tuning_env _conda_base

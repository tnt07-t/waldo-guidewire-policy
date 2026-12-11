# Shared Perlmutter environment for the wire-vessel geometry pipeline.
#
# Source it, do not execute it:
#     source scripts/geometry/env.sh
# It loads conda, activates the project environment (final_project_env from
# environment.yml), sets the data, results and model-weight cache locations,
# and changes to the repository root. Personal settings (GPU account, a
# different DATA_DIR) go in configs/geometry/local.env, which git ignores.

GEOMETRY_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export GEOMETRY_REPO

if [ -f "$GEOMETRY_REPO/configs/geometry/local.env" ]; then
    # shellcheck source=/dev/null
    source "$GEOMETRY_REPO/configs/geometry/local.env"
fi

geometry_fail() {
    echo "geometry env: $*" >&2
    return 1
}

# Load the conda module and its shell functions (batch shells lack both).
geometry_conda() {
    if ! type module >/dev/null 2>&1 && [ -f /usr/share/lmod/lmod/init/bash ]; then
        # shellcheck source=/dev/null
        source /usr/share/lmod/lmod/init/bash
    fi
    if type module >/dev/null 2>&1; then
        module load conda || geometry_fail "module load conda failed" || return 1
    fi
    command -v conda >/dev/null 2>&1 || geometry_fail "conda not found; are you on Perlmutter?" || return 1
    eval "$(conda shell.bash hook)"
}

geometry_activate() {
    geometry_conda || return 1
    conda activate "$CONDA_ENV" \
        || geometry_fail "cannot activate $CONDA_ENV; run scripts/geometry/run.sh setup first" || return 1
}

geometry_paths() {
    [ -n "${PSCRATCH:-}" ] || geometry_fail "PSCRATCH is not set; run this on Perlmutter" || return 1
    export DATA_DIR="${DATA_DIR:-$PSCRATCH/CS5470_FinalProject/shorthorizon2}"
    # Everything the pipeline writes: caches, runs and Slurm logs.
    export GEOMETRY_ROOT="${GEOMETRY_ROOT:-$PSCRATCH/waldo-geometry}"
    # Pretrained weights must cache on scratch: home does not support the
    # file locks the downloaders take on compute nodes (docs/EVALUATION.md).
    export HF_HOME="${HF_HOME:-$PSCRATCH/waldo-cache/huggingface}"
    export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
    export TORCH_HOME="${TORCH_HOME:-$PSCRATCH/waldo-cache/torch}"
    mkdir -p "$GEOMETRY_ROOT/cache" "$GEOMETRY_ROOT/runs" "$GEOMETRY_ROOT/logs" "$HF_HUB_CACHE" "$TORCH_HOME"
}

export CONDA_ENV="${CONDA_ENV:-final_project_env}"
geometry_paths && cd "$GEOMETRY_REPO" && {
    [ "${GEOMETRY_SKIP_ACTIVATE:-0}" = 1 ] || geometry_activate
}

# Shared Perlmutter environment for 2D nnU-Net experiments.
#
# Source it, do not execute it:
#     source scripts/nnunet/env.sh

NNUNET_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export NNUNET_REPO

nnunet_fail() {
    echo "nnunet env: $*" >&2
    return 1
}

[ -n "${PSCRATCH:-}" ] || nnunet_fail "PSCRATCH is not set; run this on Perlmutter" || return 1

export DATA_DIR="${DATA_DIR:-$PSCRATCH/CS5470_FinalProject/shorthorizon2}"
export NNUNET_ROOT="${NNUNET_ROOT:-$PSCRATCH/waldo-nnunet}"
export NNUNET_VENV="${NNUNET_VENV:-$PSCRATCH/venvs/nnunet}"

export nnUNet_raw="$NNUNET_ROOT/raw"
export nnUNet_preprocessed="$NNUNET_ROOT/preprocessed"
export nnUNet_results="$NNUNET_ROOT/results"

mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

if type module >/dev/null 2>&1; then
    module load pytorch/2.13.0 || nnunet_fail "module load pytorch/2.13.0 failed" || return 1
fi

if [ "${NNUNET_SKIP_ACTIVATE:-0}" != 1 ] && [ -f "$NNUNET_VENV/bin/activate" ]; then
    # shellcheck source=/dev/null
    source "$NNUNET_VENV/bin/activate"
fi

cd "$NNUNET_REPO" || return 1

#!/usr/bin/env bash
# Perlmutter runner for 2D nnU-Net (ResEnc) vessel/wire experiments.
#
# Usage:
#   bash scripts/nnunet/run.sh setup
#   bash scripts/nnunet/run.sh smoke-vessels
#   bash scripts/nnunet/run.sh plan 501
#   bash scripts/nnunet/run.sh train 501 0 [nnUNetTrainer_250epochs]
#   bash scripts/nnunet/run.sh predict 501 0 <input_dir> <output_dir> [nnUNetTrainer_250epochs]

set -euo pipefail

cmd="${1:-help}"
shift || true

if [ "$cmd" = "setup" ]; then
    NNUNET_SKIP_ACTIVATE=1 source "$(dirname "$0")/env.sh"
    python -m venv --system-site-packages "$NNUNET_VENV"
    # shellcheck source=/dev/null
    source "$NNUNET_VENV/bin/activate"
    pip install --upgrade pip
    pip install nnunetv2
    python -c "import nnunetv2; print('nnunetv2 ready')"
    exit 0
fi

# shellcheck source=/dev/null
source "$(dirname "$0")/env.sh"

case "$cmd" in
    smoke-vessels)
        python -m guidewire.nnunet.export \
            --task vessels --dataset-id 599 --pseudo-labels --limit 10 --n-splits 2
        ;;
    plan)
        did="${1:?dataset id required (e.g. 501)}"
        nnUNetv2_plan_and_preprocess -d "$did" -pl nnUNetPlannerResEncM -c 2d --verify_dataset_integrity
        ;;
    train)
        did="${1:?dataset id required}"
        fold="${2:-0}"
        trainer="${3:-nnUNetTrainer_250epochs}"
        nnUNetv2_train "$did" 2d "$fold" -p nnUNetResEncUNetMPlans -tr "$trainer"
        ;;
    predict)
        did="${1:?dataset id required}"
        fold="${2:-0}"
        in_dir="${3:?input dir required}"
        out_dir="${4:?output dir required}"
        trainer="${5:-nnUNetTrainer_250epochs}"
        nnUNetv2_predict -i "$in_dir" -o "$out_dir" \
            -d "$did" -c 2d -p nnUNetResEncUNetMPlans -tr "$trainer" -f "$fold" --save_probabilities
        ;;
    *)
        echo "Usage: bash scripts/nnunet/run.sh {setup|smoke-vessels|plan|train|predict}" >&2
        exit 1
        ;;
esac

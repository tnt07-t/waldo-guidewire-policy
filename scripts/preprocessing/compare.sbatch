#!/bin/bash -l
#SBATCH --job-name=waldo-preprocessing
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --array=0-2%1
#SBATCH --time=02:00:00

# Submit from the repo root with the project GPU account and a scratch log path.
# Each array task uses the same cases, seeds, encoder and head.
set -eo pipefail

case "${SLURM_ARRAY_TASK_ID:?submit as a Slurm array}" in
    0) variant=full-frame; flags=() ;;
    1) variant=wire-crop; flags=(--wire-localization) ;;
    2) variant=wire-crop-filled; flags=(--wire-localization --masked-pixel-filling) ;;
    *) echo "Unexpected preprocessing variant: $SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
esac

cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
scratch="${PSCRATCH:?PSCRATCH must be set}"
export DATA_DIR="${DATA_DIR:-$scratch/CS5470_FinalProject/shorthorizon2}"
export HF_HOME="${HF_HOME:-$scratch/waldo-cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$scratch/waldo-cache/torch}"
output="$scratch/waldo-matched-preprocessing/${SLURM_ARRAY_JOB_ID:?}/$variant"

if [[ -n "${WALDO_VENV:-}" ]]; then
    module load "${WALDO_TORCH_MODULE:-pytorch/2.13.0}"
    python="$WALDO_VENV/bin/python"
else
    module load conda
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV:-final_project_env}"
    python=python
fi
umask 077
mkdir -p "$HF_HOME" "$TORCH_HOME"
printf 'Commit %s | split 0 | %s | %s\n' "$(git rev-parse HEAD)" "$variant" "$output"

srun "$python" -m guidewire.temporal.evaluation \
    --split-position 0 --device cuda --encoder dinov2 --models latest_goal_mlp \
    --seeds 0 1 2 --epochs 100 --patience 15 --extraction-batch-size 8 --benchmark \
    --output-dir "$output" "${flags[@]}"

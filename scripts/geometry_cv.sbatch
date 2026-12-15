#!/bin/bash -l
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=00:50:00
#SBATCH --array=0-4%1
#SBATCH --nice=10000
#SBATCH --job-name=waldo-geometry-cv

set -euo pipefail
umask 077
module load pytorch/2.13.0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

srun "${WALDO_PYTHON:-python}" -u -m guidewire.pipeline.geometry_cv \
  --data-dir "${1:?pass DATA_DIR}" --output-dir "${2:?pass a new scratch directory}" \
  --outer-fold "${SLURM_ARRAY_TASK_ID}" --device cuda --benchmark

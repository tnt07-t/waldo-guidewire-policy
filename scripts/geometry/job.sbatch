#!/bin/bash
# Batch job for the geometry pipeline. Submit it with scripts/geometry/submit.sh,
# which adds the account, QOS, time limit and log location and passes
# GEOMETRY_COMMAND and GEOMETRY_CONFIG through the environment.
#
# One A100; the shared GPU QOS expects 32 CPU cores per GPU (docs/EVALUATION.md).
#SBATCH --job-name=waldo-geometry
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1

set -eo pipefail
cd "${GEOMETRY_REPO:?submit with scripts/geometry/submit.sh}"
echo "job ${SLURM_JOB_ID} on $(hostname): ${GEOMETRY_COMMAND} ${GEOMETRY_CONFIG}"
srun --ntasks=1 --cpus-per-task=32 --gpus=1 \
    scripts/geometry/run.sh "${GEOMETRY_COMMAND:?}" "${GEOMETRY_CONFIG:?}"

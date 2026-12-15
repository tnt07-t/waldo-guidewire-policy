#!/usr/bin/env bash
# Train and benchmark C, keep40 and closest38 on the GPU you already hold.
#
#     conda activate final_project_env
#     scripts/p1/run.sh          # splits 0 and 1
#     scripts/p1/run.sh 0        # one split
#
# Runs the P1 unit tests once, the CPU parity check on split 0, then for each
# split trains C (baseline) and RECIPES on seeds 0-2 and benchmarks them.
# Optional: RECIPES (default "keep40 closest38"), WORKERS (default 8), DATA_DIR.
# Runs land in $PSCRATCH/waldo-p1-split<N>-*, linked from
# waldo-p1-split<N>-<recipes>-latest, so different recipe sets never mix.
# The full output is also saved under $PSCRATCH/waldo-p1-logs.
# keep{38,40,44,50}.sh and closest{38,40,44,50}.sh run this script for one recipe each.

set -euo pipefail

SPLITS=("$@")
[ ${#SPLITS[@]} -gt 0 ] || SPLITS=(0 1)
for split in "${SPLITS[@]}"; do
    case "$split" in 0|1) ;; *) echo "splits must be 0 or 1" >&2; exit 2 ;; esac
done
[ "${CONDA_DEFAULT_ENV:-}" = final_project_env ] \
    || { echo "activate the environment first: conda activate final_project_env" >&2; exit 1; }
: "${PSCRATCH:?run this on Perlmutter}"
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" \
    || { echo "no GPU visible; run this inside a GPU allocation" >&2; exit 1; }

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export DATA_DIR="${DATA_DIR:-$PSCRATCH/CS5470_FinalProject/shorthorizon2}"
read -r -a RECIPES <<< "${RECIPES:-keep40 closest38}"
TAG="$(IFS=+; echo "${RECIPES[*]}")"
mkdir -p "$PSCRATCH/waldo-p1-logs"
log="$PSCRATCH/waldo-p1-logs/$TAG-$(date +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$log") 2>&1

dirty=clean
git diff --quiet HEAD -- || dirty=dirty
echo "log $log"
echo "splits ${SPLITS[*]} | recipes baseline ${RECIPES[*]} | git $(git rev-parse --short HEAD) $dirty"
echo "job ${SLURM_JOB_ID:-none} on $(hostname) | data $DATA_DIR"
python -c "import torch; print('torch', torch.__version__, '|', torch.cuda.get_device_name(0))"

python -m unittest tests.test_p1_maps tests.test_p1_routes
for split in "${SPLITS[@]}"; do
    if [ "$split" = 0 ]; then
        python -u -m guidewire.pipeline.p1_parity --split-position 0 --cases 24 \
            --recipes baseline "${RECIPES[@]}"
    fi
    python -u -m guidewire.pipeline.train_p1 --split-position "$split" \
        --recipes baseline "${RECIPES[@]}" --workers "${WORKERS:-8}"
    run="$(readlink -f "$PSCRATCH/waldo-p1-split$split-$TAG-latest")"
    python -u -m guidewire.pipeline.benchmark_p1 --split-position "$split" --run "$run" \
        --variants "${RECIPES[@]}" | tee "$run/benchmark.json"
done
echo "done; log $log"

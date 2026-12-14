#!/usr/bin/env bash
# Request one interactive A100 on Perlmutter for the geometry pipeline.
#
#     scripts/geometry/interactive.sh [HH:MM:SS]      (default 01:00:00)
#
# Uses NERSC_ACCOUNT from configs/geometry/local.env. Once the allocation is
# granted you are in a shell on the compute node; then run, for example:
#     scripts/geometry/run.sh check
#     scripts/geometry/run.sh all configs/geometry/smoke.env

set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -f "$REPO/configs/geometry/local.env" ]; then
    # shellcheck source=/dev/null
    source "$REPO/configs/geometry/local.env"
fi
: "${NERSC_ACCOUNT:?set NERSC_ACCOUNT in configs/geometry/local.env (copy local.env.example)}"

# The shared interactive QOS rejects fewer than 32 CPU cores per GPU.
exec salloc --account="$NERSC_ACCOUNT" --constraint=gpu --qos=shared_interactive \
    --nodes=1 --ntasks=1 --cpus-per-task=32 --gpus=1 --time="${1:-01:00:00}"

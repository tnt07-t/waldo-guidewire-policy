#!/usr/bin/env bash
# Submit the geometry pipeline as a Perlmutter batch job.
#
#     scripts/geometry/submit.sh [COMMAND] [CONFIG]
#
# COMMAND is extract, train, test or all (default all); CONFIG defaults to
# configs/geometry/full.env. The account comes from NERSC_ACCOUNT in
# configs/geometry/local.env; QOS and time come from the config file
# (SLURM_QOS, SLURM_TIME), then local.env, then the defaults below.
# Logs go to $GEOMETRY_ROOT/logs/<job name>-<job id>.out.

set -eo pipefail

COMMAND="${1:-all}"
CONFIG="${2:-configs/geometry/full.env}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "$COMMAND" in
    extract|train|test|all) ;;
    *) echo "usage: scripts/geometry/submit.sh [extract|train|test|all] [CONFIG]" >&2; exit 2 ;;
esac
case "$CONFIG" in /*) ;; *) CONFIG="$REPO/$CONFIG" ;; esac
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }

# Paths and personal settings only; conda is activated inside the job.
GEOMETRY_SKIP_ACTIVATE=1
# shellcheck source=scripts/geometry/env.sh
source "$REPO/scripts/geometry/env.sh"
[ -n "${GEOMETRY_ROOT:-}" ] || exit 1
: "${NERSC_ACCOUNT:?set NERSC_ACCOUNT in configs/geometry/local.env (copy local.env.example)}"
SLURM_QOS="${SLURM_QOS:-regular}"
SLURM_TIME="${SLURM_TIME:-02:00:00}"
RUN_NAME=full
# shellcheck source=/dev/null
source "$CONFIG"

sbatch --account="$NERSC_ACCOUNT" --qos="$SLURM_QOS" --time="$SLURM_TIME" \
    --job-name="geometry-$RUN_NAME-$COMMAND" \
    --output="$GEOMETRY_ROOT/logs/%x-%j.out" \
    --export=ALL,GEOMETRY_REPO="$REPO",GEOMETRY_COMMAND="$COMMAND",GEOMETRY_CONFIG="$CONFIG" \
    "$REPO/scripts/geometry/job.sbatch"
echo "log: $GEOMETRY_ROOT/logs/geometry-$RUN_NAME-$COMMAND-<job id>.out"

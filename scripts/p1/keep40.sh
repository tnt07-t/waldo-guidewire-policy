#!/usr/bin/env bash
# Train and benchmark C against P1 Keep with the endpoint residual (keep40) alone.
#
#     conda activate final_project_env
#     scripts/p1/keep40.sh          # splits 0 and 1
#     scripts/p1/keep40.sh 0        # one split
#
# Same steps as run.sh. Results: $PSCRATCH/waldo-p1-split<N>-keep40-latest.

RECIPES=keep40 exec "$(dirname "${BASH_SOURCE[0]}")/run.sh" "$@"

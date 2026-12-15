#!/usr/bin/env bash
# Train and benchmark C against P1 closest-reachable with 40 inputs (closest40) alone.
#
#     conda activate final_project_env
#     scripts/p1/closest40.sh          # splits 0 and 1
#     scripts/p1/closest40.sh 0        # one split
#
# Same steps as run.sh. Results: $PSCRATCH/waldo-p1-split<N>-closest40-latest.

RECIPES=closest40 exec "$(dirname "${BASH_SOURCE[0]}")/run.sh" "$@"

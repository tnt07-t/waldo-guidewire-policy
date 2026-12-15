#!/usr/bin/env bash
# Train and benchmark C against P1 closest-reachable with 50 inputs (closest50) alone.
#
#     conda activate final_project_env
#     scripts/p1/closest50.sh          # splits 0 and 1
#     scripts/p1/closest50.sh 0        # one split
#
# Same steps as run.sh. Results: $PSCRATCH/waldo-p1-split<N>-closest50-latest.

RECIPES=closest50 exec "$(dirname "${BASH_SOURCE[0]}")/run.sh" "$@"

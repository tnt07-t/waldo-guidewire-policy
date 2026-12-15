#!/usr/bin/env bash
# Train and benchmark C against P1 closest-reachable with 44 inputs (closest44) alone.
#
#     conda activate final_project_env
#     scripts/p1/closest44.sh          # splits 0 and 1
#     scripts/p1/closest44.sh 0        # one split
#
# Same steps as run.sh. Results: $PSCRATCH/waldo-p1-split<N>-closest44-latest.

RECIPES=closest44 exec "$(dirname "${BASH_SOURCE[0]}")/run.sh" "$@"

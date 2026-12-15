#!/usr/bin/env bash
# Train and benchmark C against P1 Keep with 44 inputs (keep44) alone.
#
#     conda activate final_project_env
#     scripts/p1/keep44.sh          # splits 0 and 1
#     scripts/p1/keep44.sh 0        # one split
#
# Same steps as run.sh. Results: $PSCRATCH/waldo-p1-split<N>-keep44-latest.

RECIPES=keep44 exec "$(dirname "${BASH_SOURCE[0]}")/run.sh" "$@"

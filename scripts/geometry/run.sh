#!/usr/bin/env bash
# Run the wire-vessel geometry pipeline on Perlmutter with a config file.
#
#     scripts/geometry/run.sh COMMAND [CONFIG]
#
# Commands:
#   setup    create or update the conda env from environment.yml
#   check    print the environment, GPU, data and output locations
#   test     run the geometry unit tests and the shared-code tests it touches
#   extract  build (or reuse) the cache for every split in the config
#   train    train the config's arms on each split's cache
#   all      extract, then train
#
# CONFIG is a file in configs/geometry/ (default: configs/geometry/full.env).
# WITH_TEST=1 in a config also caches and scores the held-out test split.
# Run extract, train and all inside a GPU allocation (scripts/geometry/interactive.sh)
# or as a batch job (scripts/geometry/submit.sh).

# -u is enabled after env.sh: conda activation scripts read unset variables.
set -eo pipefail

COMMAND="${1:-}"
CONFIG="${2:-configs/geometry/full.env}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
    sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-2}"
}

case "$COMMAND" in
    setup|check|test|extract|train|all) ;;
    -h|--help) usage 0 ;;
    *) usage ;;
esac

if [ "$COMMAND" = setup ]; then
    GEOMETRY_SKIP_ACTIVATE=1
fi
# shellcheck source=scripts/geometry/env.sh
source "$REPO/scripts/geometry/env.sh"
[ -n "${GEOMETRY_ROOT:-}" ] || { echo "environment setup failed" >&2; exit 1; }
set -u

# Config defaults; a config file overrides any of them.
RUN_NAME=full
SPLITS=(0)
TOKENS=128
LIMIT=
WITH_TEST=0
DEVICE=cuda
TRAIN_ARGS=()
case "$CONFIG" in /*) ;; *) CONFIG="$REPO/$CONFIG" ;; esac
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }
# shellcheck source=/dev/null
source "$CONFIG"

git_state() {
    local dirty=clean
    git -C "$REPO" diff --quiet HEAD -- 2>/dev/null || dirty=dirty
    echo "$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) $dirty"
}

# The cache depends on the code that computes it, so its directory name
# carries a hash of that code; editing it makes a fresh cache.
extraction_hash() {
    (cd "$REPO" && cat guidewire/geometry/descriptors.py guidewire/geometry/fields.py \
        guidewire/geometry/extract.py guidewire/data/wire_localization.py \
        guidewire/data/preprocessing.py guidewire/encoders/vit.py \
        guidewire/data/image_filters/*.py) | sha256sum | cut -c1-10
}

cache_dir() {
    local test=
    [ "$WITH_TEST" = 1 ] && test=-test
    echo "$GEOMETRY_ROOT/cache/split$1-k$TOKENS${LIMIT:+-limit$LIMIT}$test-$(extraction_hash)"
}

write_manifest() {
    {
        echo "date=$(date -Iseconds)"
        echo "config=$CONFIG"
        echo "git=$(git_state)"
        echo "host=$(hostname)"
        echo "slurm_job=${SLURM_JOB_ID:-none}"
        echo "conda_env=${CONDA_DEFAULT_ENV:-none}"
        echo "data_dir=$DATA_DIR"
        echo "--- config file ---"
        cat "$CONFIG"
    } > "$1/run.env"
}

do_setup() {
    set +u
    geometry_conda
    if conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
        conda env update -n "$CONDA_ENV" -f "$REPO/environment.yml" --prune
    else
        conda env create -n "$CONDA_ENV" -f "$REPO/environment.yml"
    fi
    conda activate "$CONDA_ENV"
    python -c "import torch, timm, scipy, sklearn; print('torch', torch.__version__, 'timm', timm.__version__)"
}

do_check() {
    echo "repo:          $REPO ($(git_state))"
    echo "config:        $CONFIG (run $RUN_NAME, splits ${SPLITS[*]}, tokens $TOKENS${LIMIT:+, limit $LIMIT}, test $WITH_TEST)"
    echo "conda env:     ${CONDA_DEFAULT_ENV:-none}"
    echo "data dir:      $DATA_DIR"
    echo "results root:  $GEOMETRY_ROOT"
    echo "model caches:  $HF_HOME, $TORCH_HOME"
    [ -f "$DATA_DIR/cases.jsonl" ] && echo "dataset:       found" \
        || echo "dataset:       MISSING cases.jsonl (see README 'Portable data setup')"
    python -c "import sys, torch; print('python:       ', sys.version.split()[0]); \
print('torch:        ', torch.__version__, '| cuda available:', torch.cuda.is_available(), \
'|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
}

do_test() {
    python -m unittest tests.test_geometry tests.test_temporal tests.test_temporal_diagnostics \
        tests.test_feature_normalization tests.test_vit
}

do_extract() {
    local split cache partial
    for split in "${SPLITS[@]}"; do
        cache="$(cache_dir "$split")"
        if [ -f "$cache/extraction.json" ]; then
            echo "split $split: reusing cache $cache"
            continue
        fi
        # Extract into a partial directory and rename it only once complete.
        partial="$cache.partial-${SLURM_JOB_ID:-$$}"
        echo "split $split: extracting into $cache"
        python -m guidewire.geometry extract --data-dir "$DATA_DIR" --split-position "$split" \
            --tokens "$TOKENS" --device "$DEVICE" ${LIMIT:+--limit "$LIMIT"} \
            $([ "$WITH_TEST" = 1 ] && echo --with-test) --output-dir "$partial"
        write_manifest "$partial"
        mv "$partial" "$cache"
    done
}

do_train() {
    local split cache run
    for split in "${SPLITS[@]}"; do
        cache="$(cache_dir "$split")"
        [ -f "$cache/extraction.json" ] \
            || { echo "split $split: no cache at $cache; run extract first" >&2; exit 1; }
        run="$GEOMETRY_ROOT/runs/$RUN_NAME-split$split-$(date +%Y%m%d-%H%M%S)-${SLURM_JOB_ID:-local}"
        echo "split $split: training into $run"
        python -m guidewire.geometry train --cache-dir "$cache" --output-dir "$run" \
            --device "$DEVICE" $([ "$WITH_TEST" = 1 ] && echo --evaluate-test) \
            ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"}
        write_manifest "$run"
        ln -sfn "$run" "$GEOMETRY_ROOT/runs/$RUN_NAME-split$split-latest"
        echo "split $split: summary in $run/summary.md"
    done
}

case "$COMMAND" in
    setup) do_setup ;;
    check) do_check ;;
    test) do_test ;;
    extract) do_extract ;;
    train) do_train ;;
    all) do_extract; do_train ;;
esac

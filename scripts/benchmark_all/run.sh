#!/usr/bin/env bash
# Train every model family, score it once on the test split and time its decisions.
#
#     bash scripts/benchmark_all/run.sh
#
# Run it from a shell on a Perlmutter GPU node that holds four GPUs, for example
#     salloc -A YOUR_GPU_ACCOUNT -C gpu -q interactive -N 1 --gpus=4 --exclusive -t 04:00:00
# Four runs start at once, one per GPU, each pinned to the 32 CPUs nearest its GPU:
#   GPU 0  pipeline      crop-only, heuristic crop + geometry, nnU-Net crop + geometry
#                        (when NNUNET_MODEL is set) and the geometry-transformer arms
#   GPU 1  votes         three-seed geometry votes: strongest-soft, original-soft, strongest-binary
#   GPU 2  heads-resnet18  frozen ResNet-18 heads, full frame then wire crop
#   GPU 3  heads-dinov2    frozen DINOv2 heads, full frame then wire crop
# Every model selects its checkpoint on validation, is scored once on split SPLIT's
# test partition, then times its trained decision path on up to 16 test cases.
#
# Settings (environment variables):
#   DATA_DIR      dataset root (default $PSCRATCH/CS5470_FinalProject/shorthorizon2)
#   NNUNET_MODEL  Dataset 503 trainer folder; unset skips the nnU-Net arms
#   SPLIT         split position (default 0)
#   RUN_ROOT      output directory (default $PSCRATCH/waldo-benchmark-all/<time>-<commit>)
#   CONDA_ENV     conda environment, used when no virtualenv is active (default final_project_env)
#
# Results: RUN_ROOT/SUMMARY.md, one table over all runs. Each run's own report is
# RUN_ROOT/runs/<run>/metrics.json, and its output RUN_ROOT/logs/<run>.log.

# -u is enabled after env.sh: conda activation scripts read unset variables.
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-}" in
    -h|--help) sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    "") ;;
    *) echo "unexpected argument: $1 (settings are environment variables; see --help)" >&2; exit 2 ;;
esac

# An active virtualenv is used as it is; otherwise env.sh activates the conda environment.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    GEOMETRY_SKIP_ACTIVATE=1
    CONDA_ENV="$VIRTUAL_ENV"
fi
# shellcheck source=scripts/geometry/env.sh
source "$REPO/scripts/geometry/env.sh"
[ -n "${GEOMETRY_ROOT:-}" ] || { echo "environment setup failed" >&2; exit 1; }
set -u

fail() { echo "benchmark_all: $*" >&2; exit 1; }

SPLIT="${SPLIT:-0}"
NNUNET_MODEL="${NNUNET_MODEL:-}"
GPUS=4
# nvidia-smi numbers GPUs in PCI order; make CUDA_VISIBLE_DEVICES use the same numbers.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# --- checks before anything starts -------------------------------------------
[ "$(nvidia-smi -L | wc -l)" -ge "$GPUS" ] || fail "this shell sees fewer than $GPUS GPUs; allocate --gpus=$GPUS"
python -c "import torch; assert torch.cuda.device_count() >= $GPUS" \
    || fail "torch sees fewer than $GPUS CUDA devices in $CONDA_ENV"
python -c "import cupy, torch; cupy.zeros(1); assert cupy.cuda.runtime.runtimeGetVersion() // 1000 == int(torch.version.cuda.split('.')[0])" \
    || fail "CuPy is missing or built for another CUDA than torch; pip install cupy-cuda12x in $CONDA_ENV"
[ -f "$DATA_DIR/cases.jsonl" ] && [ -f "$DATA_DIR/splits.json" ] || fail "DATA_DIR=$DATA_DIR lacks cases.jsonl or splits.json"
[ -z "$(git -C "$REPO" status --porcelain)" ] || fail "the checkout has uncommitted changes; the report records the commit"
if [ -n "$NNUNET_MODEL" ]; then
    [ -e "$NNUNET_MODEL" ] || fail "NNUNET_MODEL=$NNUNET_MODEL does not exist"
    python -c "import nnunetv2" 2>/dev/null \
        || fail "nnunetv2 is not installed in $CONDA_ENV; pip install nnunetv2, or unset NNUNET_MODEL"
fi

COMMIT="$(git -C "$REPO" rev-parse --short HEAD)"
RUN_ROOT="${RUN_ROOT:-$PSCRATCH/waldo-benchmark-all/$(date +%Y%m%d-%H%M%S)-$COMMIT}"
[ -e "$RUN_ROOT" ] && fail "RUN_ROOT=$RUN_ROOT already exists"
mkdir -p "$RUN_ROOT/runs" "$RUN_ROOT/logs" "$RUN_ROOT/cache"
chmod 700 "$RUN_ROOT"
cd "$REPO"

# The CPUs nvidia-smi reports as nearest GPU $1, e.g. 48-63,112-127; empty if unknown.
gpu_cpus() {
    nvidia-smi topo -m | awk -v row="GPU$1" '
        $1 == row { for (i = 2; i <= NF; i++) if ($i ~ /^[0-9]+-[0-9]+(,[0-9]+-[0-9]+)*$/) { print $i; exit } }'
}

# Run "$@" on GPU $1 with its CPUs, after the lane's name $2; output goes to the lane's log.
on_gpu() {
    local gpu="$1" name="$2"
    shift 2
    local cpus
    cpus="$(gpu_cpus "$gpu")"
    if [ -n "$cpus" ]; then
        echo "[$name] GPU $gpu, CPUs $cpus: $*"
        CUDA_VISIBLE_DEVICES="$gpu" taskset -c "$cpus" "$@"
    else
        echo "[$name] GPU $gpu, CPUs unpinned (no affinity in nvidia-smi topo -m): $*"
        CUDA_VISIBLE_DEVICES="$gpu" "$@"
    fi
}

# One lane: the given steps in turn on one GPU; a failed step does not stop the next.
# Writes logs/<name>.status: 0, or the status of the last failed step.
lane() {
    local gpu="$1" name="$2"
    shift 2
    local status=0 step
    {
        echo "[$name] started $(date)"
        for step in "$@"; do
            eval "on_gpu $gpu $name $step" || { status=$?; echo "[$name] step failed with status $status: $step"; }
        done
        echo "[$name] finished $(date) with status $status"
        echo "$status" > "$RUN_ROOT/logs/$name.status"
    } > "$RUN_ROOT/logs/$name.log" 2>&1
}

PY="python -u -m"
COMMON="--data-dir $DATA_DIR --split-position $SPLIT --device cuda"
HEADS="--models latest_goal_mlp goal_metadata_mlp latest_mlp mean_mlp attention gru lstm --seeds 0 1 2 --benchmark --evaluate-test"

PIPELINE_ARGS="--compare --geometry-transformer --benchmark --evaluate-test"
[ -z "$NNUNET_MODEL" ] || PIPELINE_ARGS="$PIPELINE_ARGS --nnunet-model $NNUNET_MODEL"

cat > "$RUN_ROOT/run.json" <<EOF
{"commit": "$COMMIT", "split_position": $SPLIT, "data_dir": "$DATA_DIR",
 "nnunet_model": "${NNUNET_MODEL}", "started": "$(date -Iseconds)", "host": "$(hostname)"}
EOF

echo "Run root: $RUN_ROOT"
echo "Follow progress with: tail -f $RUN_ROOT/logs/*.log"
lane 0 pipeline \
    "$PY guidewire.pipeline $COMMON $PIPELINE_ARGS --output-dir $RUN_ROOT/runs/pipeline --cache-dir $RUN_ROOT/cache/pipeline" &
lane 1 votes \
    "$PY guidewire.pipeline.geometry_vote $COMMON --evaluate-test --wire-input strongest-soft --output-dir $RUN_ROOT/runs/votes/strongest-soft" \
    "$PY guidewire.pipeline.geometry_vote $COMMON --evaluate-test --wire-input original-soft --output-dir $RUN_ROOT/runs/votes/original-soft" \
    "$PY guidewire.pipeline.geometry_vote $COMMON --evaluate-test --wire-input strongest-binary --output-dir $RUN_ROOT/runs/votes/strongest-binary" &
lane 2 heads-resnet18 \
    "$PY guidewire.temporal.evaluation $COMMON --encoder resnet18 $HEADS --output-dir $RUN_ROOT/runs/heads-resnet18/full-frame" \
    "$PY guidewire.temporal.evaluation $COMMON --encoder resnet18 $HEADS --wire-localization --output-dir $RUN_ROOT/runs/heads-resnet18/wire-crop" &
lane 3 heads-dinov2 \
    "$PY guidewire.temporal.evaluation $COMMON --encoder dinov2 $HEADS --output-dir $RUN_ROOT/runs/heads-dinov2/full-frame" \
    "$PY guidewire.temporal.evaluation $COMMON --encoder dinov2 $HEADS --wire-localization --output-dir $RUN_ROOT/runs/heads-dinov2/wire-crop" &
wait

$PY guidewire.evaluation.benchmark_summary "$RUN_ROOT"
for status in "$RUN_ROOT"/logs/*.status; do
    [ "$(cat "$status")" = 0 ] || { echo "Some steps failed; see the Problems section above." >&2; exit 1; }
done

#!/usr/bin/env bash
# Train Model C on one supplied split and time the validation-selected head.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${PSCRATCH:?Set PSCRATCH to the scratch directory for data and results}"
split="${1:-0}"
if (( $# > 1 )) || [[ ! $split =~ ^[0-9]+$ ]]; then
    echo "Usage: bash scripts/base38.sh [split-position]" >&2
    exit 2
fi
prefix="${VIRTUAL_ENV:-${CONDA_PREFIX:-}}"
python_bin="${WALDO_PYTHON:-${prefix:+$prefix/bin/}python}"
"$python_bin" - <<'PY'
import importlib.util
import sys

print("Base38 Python:", sys.executable, flush=True)
modules = ("numpy", "scipy", "sklearn", "PIL", "torch", "torchvision", "timm")
missing = [name for name in modules if importlib.util.find_spec(name) is None]
if missing:
    sys.exit(
        f"Missing Python modules: {', '.join(missing)}\n"
        "On the login node, run: conda env update -n final_project_env -f environment.yml\n"
        "Then run: conda run -n final_project_env bash scripts/base38.sh "
        "<split> (unset WALDO_PYTHON and deactivate any nested virtualenv first)."
    )
PY
run=$(mktemp -d "$PSCRATCH/base38-split$split-XXXXXXXX")
echo "Base38 run: $run"
"$python_bin" -u -m guidewire.pipeline \
    --data-dir "${DATA_DIR:-$PSCRATCH/CS5470_FinalProject/shorthorizon2}" \
    --split-position "$split" --device "${DEVICE:-cuda}" \
    --wire-detector heuristic --history-frames 6 --crop-encoder none \
    --seeds 0 1 2 --benchmark --cache-dir "$run/cache" --output-dir "$run/results"
echo "Base38 results: $run/results"

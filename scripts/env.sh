# --- setup -------------------------------------------------------------------
cd "$HOME/CS5470_FinalProject"   # adjust to your checkout of waldo-guidewire-policy
git fetch && git checkout andrew/vessel-enhancement && git pull --ff-only
set +u; module load conda && conda activate final_project_env; set -u
export DATA_DIR=$PSCRATCH/CS5470_FinalProject/shorthorizon2   # adjust if shorthorizon2 is elsewhere
export TORCH_HOME=$PSCRATCH/waldo-cache/torch
mkdir -p "$TORCH_HOME"

# --- sanity checks -----------------------------------------------------------
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -B -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, torch.cuda.get_device_name())"
test -f "$DATA_DIR/cases.jsonl" && test -f "$DATA_DIR/splits.json" || { echo "DATA_DIR missing cases.jsonl/splits.json"; exit 1; }
test -z "$(git status --porcelain)" || { echo "Checkout is dirty; commit or stash first"; exit 1; }
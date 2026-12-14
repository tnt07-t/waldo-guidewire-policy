# Running the latency pipeline

`guidewire.pipeline.latency` times batch-one decisions of the heuristic crop + geometry path on a Perlmutter GPU node.
It trains nothing, writes nothing, and prints only aggregate timings and counts.

## 1. Allocate a GPU node with 32 CPUs

The allocation must have **32 CPU workers** (`--cpus-per-task=32`).
The host stages size their thread pool from the CPUs Slurm gives the process, capped at 32 (`MAX_WORKERS` in `guidewire/data/batch_preparation.py`).
With fewer CPUs the host stages run with fewer threads and the measured latency is slower than the pipeline's real latency.

```bash
salloc --account=YOUR_GPU_ACCOUNT --constraint=gpu --qos=shared_interactive --nodes=1 --ntasks=1 --cpus-per-task=32 --gpus=1 --time=01:00:00
```

Check the `host` field of the output: it reports how many CPUs and threads the host stages actually had.

## 2. Set up the environment

From the repository root on the allocated node:

```bash
source scripts/env.sh
```

This checks out and pulls `andrew/vessel-enhancement`, activates `final_project_env`, sets `DATA_DIR` and `TORCH_HOME`, and runs sanity checks for CUDA, the dataset files and a clean checkout.
Edit the checkout path and `DATA_DIR` at the top of the script if yours differ.

## 3. Run the latency pipeline

```bash
python -m guidewire.pipeline.latency --split-position 0
```

This times up to 16 evenly spaced validation cases of split 0 with the same protocol as `python -m guidewire.pipeline --benchmark`: decoded frames in memory, warm-up decisions, CUDA synchronization and a newly constructed head.
It takes about a minute.

Useful options:

- `--cases N` - number of validation cases to time (default 16).
- `--repeats N` / `--warmups N` - timed repeats and warm-up decisions per case (defaults 3 and 2).
- `--synthetic` - time invented native-size frames instead; needs no dataset.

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

## Every model: test accuracy and trained-model latency

`scripts/benchmark_all/run.sh` trains each model family, scores it once on the test partition and times its trained decision path.
It needs one node with four GPUs, and starts one run on each GPU.

```bash
salloc -A YOUR_GPU_ACCOUNT -C gpu -q interactive -N 1 --gpus=4 --exclusive -t 04:00:00
cd waldo-guidewire-policy && git checkout andrew/all-models-benchmark && git pull --ff-only
NNUNET_MODEL=/path/to/Dataset503/trainer bash scripts/benchmark_all/run.sh
```

| GPU | Run | Models |
|---|---|---|
| 0 | `pipeline` | crop-only, heuristic crop + geometry, nnU-Net crop + geometry, and the `geometry` and `geometry_metadata_series` transformers on each detector's masks |
| 1 | `votes` | three-seed geometry votes on strongest-soft, original-soft and strongest-binary wire input |
| 2 | `heads-resnet18` | frozen ResNet-18 with `latest_goal_mlp`, `goal_metadata_mlp`, `latest_mlp`, `mean_mlp`, `attention`, `gru` and `lstm` heads, full frame then wire crop |
| 3 | `heads-dinov2` | the same heads on frozen DINOv2 |

The script stops before starting if CuPy is missing or built for another CUDA version than torch.
Without `NNUNET_MODEL` the nnU-Net arms are skipped; with it, `nnunetv2` must be installed in the environment.
Each model selects its checkpoint by validation balanced accuracy, and the test partition never chooses between seeds.
The selected model is then timed batch-one on up to 16 evenly spaced test cases, from decoded frames to a decision, with CUDA synchronization.
Each timed decision is compared with the model's scored prediction for that case, so the report shows that the timed path is the scored model.
Each nnU-Net decision predicts its six masks afresh with the predictor loaded once in the process; no mask cache is read.

Each run is pinned to the 32 CPUs `nvidia-smi topo -m` lists as nearest its GPU, while the other three runs share the node.
Memory bandwidth and the file system are shared, so a later latency-only rerun on an idle node can be slightly faster.

`RUN_ROOT/SUMMARY.md` collects every model into one table, and `RUN_ROOT/logs/<run>.log` holds each run's output.
`python -m guidewire.evaluation.benchmark_summary RUN_ROOT` rebuilds the table from finished runs.

## What runs on the GPU

On a CUDA device every per-pixel stage of a decision runs on the GPU, and the host handles only small per-piece work.

- Frames are uploaded as 8-bit pixels and converted to gray there with Pillow's integer weights (`batch_preparation.gray_levels`).
- Model inputs are cropped, resized and normalized there with a bit-exact copy of Pillow's bicubic resize (`batch_preparation.prepare_images`), for full frames as well as wire crops.
- Connected wire pieces, the thin-piece shape test, their recurrence across frames and the strongest piece are found there (`guidewire/data/device_pieces.py`).
  Labelling uses CuPy's port of `scipy.ndimage.label`, and pieces are renumbered in scipy's raster order so ties break the same way.
- Every Dijkstra search is replaced by a batched min-plus search on the GPU (`guidewire/geometry/grid_paths.py`): the goal field, the 128-source pairwise distances of the geometry transformer and the single-frame vessel route.
  Its distances equal Dijkstra's to within float rounding (`tests/test_grid_paths.py`).
- nnU-Net runs in the same process with one predictor per fold, and its two input channels are built on the GPU.

What stays on the host is deliberately small: the geodesics inside the one chosen wire piece (a few thousand pixels), labelling of the near-white cursor inside its small window, and reading the route back from its predecessor map.
On the CPU, and on Apple's MPS device, which lacks float64, the same functions fall back to numpy and scipy, which the tests keep as the reference.

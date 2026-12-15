# Paired run on the sped-up pipeline - split 0, December 14

This is the first Perlmutter run of the stage-by-stage speed-up work (cleanup refill, wire detection, Frangi, strict route, history geometry, crop and encoder, loading and orchestration).
The code is commit 9b622cd of the `speed-integration` branch, merged here.

## Setup

- Command: `python -u -m guidewire.pipeline.parallel --split-position 0`, two GPUs, 32 CPU workers per window.
- Environment: `pytorch/2.13.0` module plus a scratch venv with `requirements-eval.txt`.
- Output: `$PSCRATCH/waldo-pipeline/paired-split0-g6bp_bo3` (kept on Perlmutter).
- Data: 267 train and 80 validation cases.
  The test partition was not used.
- Defaults: `--train-impl fast`, `--geometry-impl inference`, seeds 0, 1 and 2.
- The `*` marks the seed selected by validation balanced accuracy.
  Latency is timed for the selected seed only.
- Losses are the final log loss of the selected checkpoint.
  No per-epoch loss curve is recorded.

## Results

### 6 frames

| Model | Seed | Best epoch | Epochs run | Train acc | Val acc | Val BA | Train loss | Val loss | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| heuristic_crop_geometry | 0* | 46 | 61 | 0.929 | 0.738 | 0.745 | 0.324 | 0.673 | 69.4 | 77.9 |
| heuristic_crop_geometry | 1 | 10 | 25 | 0.753 | 0.650 | 0.676 | 0.583 | 0.675 | | |
| heuristic_crop_geometry | 2 | 26 | 41 | 0.760 | 0.662 | 0.684 | 0.522 | 0.724 | | |
| heuristic_geometry_metadata | 0 | 18 | 33 | 0.693 | 0.713 | 0.692 | 0.726 | 0.703 | | |
| heuristic_geometry_metadata | 1 | 14 | 29 | 0.588 | 0.637 | 0.639 | 0.736 | 0.736 | | |
| heuristic_geometry_metadata | 2* | 8 | 23 | 0.670 | 0.713 | 0.715 | 0.680 | 0.731 | 59.0 | 66.1 |

Mean validation balanced accuracy: crop + geometry 0.702 ± 0.031, geometry + metadata 0.682 ± 0.032.

### 4 frames

| Model | Seed | Best epoch | Epochs run | Train acc | Val acc | Val BA | Train loss | Val loss | Latency median (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| heuristic_crop_geometry | 0 | 27 | 42 | 0.835 | 0.675 | 0.671 | 0.484 | 0.642 | | |
| heuristic_crop_geometry | 1* | 26 | 41 | 0.820 | 0.688 | 0.698 | 0.486 | 0.667 | 62.5 | 70.0 |
| heuristic_crop_geometry | 2 | 12 | 27 | 0.760 | 0.662 | 0.684 | 0.620 | 0.652 | | |
| heuristic_geometry_metadata | 0 | 37 | 52 | 0.667 | 0.662 | 0.680 | 0.691 | 0.666 | | |
| heuristic_geometry_metadata | 1* | 7 | 22 | 0.610 | 0.688 | 0.701 | 0.817 | 0.663 | 49.1 | 56.7 |
| heuristic_geometry_metadata | 2 | 8 | 23 | 0.618 | 0.675 | 0.652 | 0.761 | 0.748 | | |

Mean validation balanced accuracy: crop + geometry 0.684 ± 0.011, geometry + metadata 0.678 ± 0.020.

## Reading the numbers

- Latency is batch-one, decoded frames to action, on one A100, with 2 warmups and 16 validation cases.
- Every timed decision matched the cached validation prediction (0 mismatches for all four timed models).
- The geometry cache passed its built-in check against the reference path before it was written.
- This run did not time the old pipeline, so it does not measure a speed-up by itself.
  A matched comparison needs `python -u -m guidewire.pipeline.profile_latency --split-position 0 --fresh-head` or `scripts/speed/bench_end_to_end.py` in the same allocation.
- Validation selects the seed and the epoch, so these are development results, not held-out estimates.
- With 80 validation cases, one case moves accuracy by 0.0125, and the seed spread (up to 0.07 BA) is larger than the gaps between models.
- The selected 6-frame crop model fits the training set much better than validation (0.929 vs 0.738 accuracy), which suggests overfitting.

# Dual-detector ADVANCE/RETRACT pipeline

Status: the Split 0 matched heuristic-versus-nnU-Net steering comparison is complete on Perlmutter. The held-out test partition remains reserved.

This note records the runnable crop + geometry path with `--wire-detector heuristic|nnunet`. Heuristic preprocessing still uses the notebook 08 recurring-piece crop. The nnU-Net arm places the same 512 crop from the newest-frame mask midpoint, with the frame-center fallback when the mask is empty. The frozen ResNet-18 latest+goal head, Dataset 503 channel order, and the geometry-transformer series are unchanged. Crop localization uses the main-branch upper-quantile and midpoint shortcuts. Only aggregate results are included. Real images, marks, masks, predictions, and checkpoints stay on Perlmutter.

The teammate report of 65.1% to 69.0% balanced accuracy is a separate, unrecovered configuration. The scores below are not a matched comparison with that report.

## Implementation checked in the local code

`python -m guidewire.pipeline` defaults to `--wire-detector heuristic`. The completed run used `--geometry-transformer` and fitted three arms:

- `heuristic_crop_geometry` uses the notebook 08 wire crop (512 px, then 518 RGB), frozen ResNet-18 latest-frame and goal embeddings, the shared geometry vector, and the 12 depth/time values. The geometry vector includes tip, centroid, mask area, missing-tip, route summaries, and the geometry-transformer derived series. The head concatenates those inputs onto the `latest_goal_mlp` fusion.
- `geometry` is the geometry-transformer preset. DINOv2 patch tokens are unused. The model uses all 16 patch geometry channels, vessel-distance attention bias, all seven frames, and the full series branch.
- `geometry_metadata_series` is spatial geometry with a depth-and-time series branch. It also uses the patch geometry maps and vessel-distance bias. Its series branch keeps the six depth values and six time offsets.

Heuristic history masks are the strongest recurring piece on each history frame, or the strongest thin piece when no recurring piece is present. Those masks replace the soft wire-enhancement maps inside `case_geometry`.

Preprocessing can select the same detectors. `python -m guidewire.temporal.evaluation --wire-localization` still crops with the heuristic detector. Adding `--wire-detector nnunet --nnunet-model` predicts the newest history mask and centers the 512 crop on that mask. The nnU-Net steering arm uses that crop. The December 12 heuristic run used the heuristic crop only. The later matched comparison used the nnU-Net crop for the nnU-Net arm.

Balanced accuracy is the mean of RETRACT recall and ADVANCE recall at threshold 0.5. Checkpoints are selected by validation balanced accuracy, with the earliest epoch on a tie. Standard deviations below are NumPy population standard deviations across the three seeds.

The `--benchmark` timer uses one in-memory validation case, two warmup passes, and five timed repeats, with CUDA synchronization. Disk IO is excluded. On the heuristic path it times detection, history masks, geometry features, the wire crop, frozen ResNet-18 encoding of the cropped goal and latest frame, and a newly constructed crop+geometry head. That head is not the selected training checkpoint, and the geometry-transformer models are outside the timer. The milliseconds below are batch-one timing for that crop+geometry path.

## Split 0 heuristic steering benchmark — December 12

The Perlmutter checkout was commit `88e5775` on `suhani/endtoend`. Preflight on Perlmutter passed 25 tests and skipped 1 MPS test.

```sh
python -m guidewire.pipeline --split-position 0 --wire-detector heuristic \
  --geometry-transformer --seeds 0 1 2 --benchmark
```

Split 0 used 267 training cases and 80 development validation cases. The heuristic detector supplied the wire masks and geometry. nnU-Net was unused for this steering run.

The first attempt stopped while loading DINOv2 after a Hugging Face cache lock. The completed retry preloaded the weights in a separate cache and reused the existing pipeline feature cache. Aggregate reports are `summary.md` and `metrics.json` in `heuristic-geometry-split0-20261212-141221` on Perlmutter.

BA and recalls are percentages. Standard deviation is in percentage points. Mean recalls are the three-seed averages that belong with mean BA.

| Arm | Seed 0 BA | Seed 1 BA | Seed 2 BA | Mean BA | Std | Mean RETRACT recall | Mean ADVANCE recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic crop + geometry (`heuristic_crop_geometry`) | 74.49 | 67.65 | 68.35 | 70.16 | 3.07 | 82.35 | 57.97 |
| Geometry transformer (`geometry`) | 59.91 | 65.47 | 68.29 | 64.56 | 3.48 | 75.49 | 53.62 |
| Spatial geometry with depth and time (`geometry_metadata_series`) | 68.29 | 68.41 | 69.12 | 68.61 | 0.37 | 84.31 | 52.90 |

The run's `summary.md` mixes aggregations. Its 70.16% figure is the three-seed mean BA for heuristic crop + geometry. Its 79.41% RETRACT recall and 69.57% ADVANCE recall are seed 0 only. Those two recalls average to seed 0's 74.49% BA. Seed 0 for that arm is 74.49% BA, 79.41% RETRACT recall, and 69.57% ADVANCE recall.

Heuristic crop + geometry led the current Split 0 development run at 70.16% mean balanced accuracy, with 82.35% RETRACT recall and 57.97% ADVANCE recall across three seeds. Mean training BA was 82.59%, a 12.43-point gap from the development validation mean. ADVANCE recall stayed below RETRACT recall in every seed.

`geometry_metadata_series`, spatial geometry with a depth-and-time series branch, was the most stable arm across seeds, with a BA standard deviation of 0.37 points. Its mean ADVANCE recall was 52.90%.

Shuffling validation history frames lowered BA in every seed for both transformer arms. Mean shuffled BA was 51.92% for `geometry` and 57.95% for `geometry_metadata_series`, from 64.56% and 68.61%. The cause of that frame-shuffle drop remains open.

The 5,582.87 ms median and 5,602.98 ms p95 are timings for the in-memory heuristic crop-and-geometry path with a newly constructed head. Trained-model decision latency and geometry-transformer latency remain unmeasured.

Missing-tip rate, localization error, wrong-end counts, and test-set performance remain open.

## Split 0 matched steering comparison

This record is separate from the December 12 heuristic-only run. The Perlmutter checkout was commit `c779d88` on `suhani/nnunet-crop`. Batch job `63131357` completed with exit code `0:0`. Its batch wall time was 1 hour 30 minutes 12 seconds. The earlier interactive attempt, job `63126543`, ended with signal 9 and produced no final scores.

The completed command used Split 0, seeds 0, 1, and 2, and `--compare --geometry-transformer --benchmark`. Scores below are mean development validation balanced accuracy. The held-out test partition stayed reserved. Validation cases whose episode trained the segmenter were dropped by the pipeline filter. The retained validation count was not part of the supplied aggregates.

The nnU-Net arm used the saved Dataset 503 fold checkpoints and out-of-fold masks where required. Its crop was centered on the newest-frame mask midpoint, with a frame-center fallback for an empty mask. The transformer arms used detector masks from all six history frames. The crop-based comparison therefore changes both crop placement and detector-derived geometry.

| Arm | Mean validation BA |
|---|---:|
| Crop only | 64.92% |
| Heuristic crop + geometry | 70.16% |
| nnU-Net crop + geometry | 59.93% |

Heuristic crop + geometry reproduced the earlier Split 0 result exactly (`0.701619778346121`). It improved on crop only by 5.24 percentage points. The nnU-Net arm scored 10.23 points below heuristic crop + geometry and 4.99 points below crop only.

| Transformer | Heuristic masks | nnU-Net masks | nnU-Net minus heuristic |
|---|---:|---:|---:|
| `geometry` | 64.66% | 66.13% | +1.47 pp |
| `geometry_metadata_series` | 68.61% | 66.82% | −1.79 pp |

`geometry` is the plain geometry transformer. Its seed standard deviations were 3.60 points with heuristic masks and 1.07 points with nnU-Net masks. `geometry_metadata_series` is spatial geometry with a depth-and-time series branch. Its seed standard deviations were 0.37 and 1.04 points. The effect of nnU-Net varied by transformer configuration. Heuristic crop + geometry remained the strongest Split 0 arm at 70.16%, 1.55 points ahead of the best transformer in this comparison. The transformer scores are also recorded in [GEOMETRY_TRANSFORMER.md](../grp2/GEOMETRY_TRANSFORMER.md).

Class recalls are not quoted here. The run `summary.md` can mix a three-seed mean balanced accuracy with recalls from one selected seed. Any reported RETRACT or ADVANCE recall should be the average of the per-seed validation recalls in `metrics.json`.

The 1 hour 30 minutes 12 seconds figure is batch wall time. The command included `--benchmark`, but no new inference-latency figures were supplied with these aggregates. Trained-model decision latency and geometry-transformer latency remain unmeasured. The December 12 timings stay attached to that earlier heuristic run.

Aggregate reports are `$PSCRATCH/waldo-pipeline/compare-geometry-split0-63131357/summary.md` and `metrics.json`. The batch log is `$PSCRATCH/waldo-pipeline/logs/compare-63131357.log`.

## Separate records

- The earlier 69.0% teammate result stays separate. Its configuration was not recovered.
- The nnU-Net segmentation pilot stays separate. Dataset 503 fold-0 validation scored 0.810 mean Dice, 0.684 mean IoU, and 0.972 mean clDice on six images. Centerline precision was 0.950 and recall was 0.995. Those six images showed good mask agreement. The matched steering comparison showed lower downstream balanced accuracy for the tested nnU-Net crop + geometry pipeline.

## Next steps

1. Repeat the heuristic setup on Split 1.
2. Benchmark the trained pipeline with the classifier head loaded once and reused.
3. If class recalls are reported for the matched comparison, average the per-seed validation recalls in `metrics.json` before quoting `summary.md`.

## Perlmutter commands

## Perlmutter commands

```sh
source scripts/nnunet/env.sh
export DATA_DIR="${DATA_DIR:-$PSCRATCH/CS5470_FinalProject/shorthorizon2}"
CACHE="$PSCRATCH/waldo-pipeline-cache/split0"
MODEL="$PSCRATCH/waldo-nnunet/results/Dataset503_GuidewireWire/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d"

python -m guidewire.pipeline \
  --data-dir "$DATA_DIR" --split-position 0 \
  --wire-detector heuristic --geometry-transformer \
  --seeds 0 1 2 --benchmark \
  --cache-dir "$CACHE" \
  --output-dir "$PSCRATCH/waldo-pipeline/heuristic-geometry-split0"

python -m guidewire.pipeline \
  --data-dir "$DATA_DIR" --split-position 0 \
  --compare --geometry-transformer \
  --nnunet-model "$MODEL" \
  --nnunet-splits "$nnUNet_preprocessed/Dataset503_GuidewireWire/splits_final.json" \
  --marks-csv "$PSCRATCH/waldo-wire-annotations/tip_marks_split0.csv" \
  --seeds 0 1 2 --benchmark \
  --cache-dir "$CACHE" \
  --output-dir "$PSCRATCH/waldo-pipeline/compare-geometry-split0"
```

The completed matched comparison used that second command pattern, with output under `compare-geometry-split0-63131357`. Validation cases with a segmenter-training episode are dropped. Steering-training masks use the fold that held that episode out. A single fold-0 checkpoint cannot supply out-of-fold training masks. If the marks CSV is elsewhere, pass that Perlmutter path. A later rerun needs a new output directory.

The same detector can place the preprocessing crop:

```sh
python -m guidewire.temporal.evaluation \
  --data-dir "$DATA_DIR" --split-position 0 \
  --output-dir "$PSCRATCH/waldo-pipeline/nnunet-preprocess-split0" \
  --wire-localization --wire-detector nnunet \
  --nnunet-model "$MODEL" \
  --nnunet-splits "$nnUNet_preprocessed/Dataset503_GuidewireWire/splits_final.json"
```

That preprocessing command has not been run for a reported score.

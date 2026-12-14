# Dual-detector ADVANCE/RETRACT pipeline

Status: the Split 0 heuristic steering benchmark is complete on Perlmutter. The matched nnU-Net steering arm is still pending. The held-out test partition remains reserved.

This note records the runnable crop + geometry path with `--wire-detector heuristic|nnunet`. The implementation reuses notebook 08 cropping, the frozen ResNet-18 latest+goal head, Dataset 503 channel order, and the geometry-transformer series. Crop localization uses the main-branch upper-quantile and midpoint shortcuts. Only aggregate results are included. Real images, marks, masks, predictions, and checkpoints stay on Perlmutter.

The teammate report of 65.1% to 69.0% balanced accuracy is a separate, unrecovered configuration. The scores below are not a matched comparison with that report.

## Paired architecture experiments on Tran's branch

Run from the updated repository root in a configured Perlmutter compute shell with two visible GPUs. Choose one command. The first starts a fresh comparison. The second requires the completed paired run's directory in `PAIRED_RUN` and writes new reports in a separate scratch directory.

```sh
python -m guidewire.pipeline.parallel --split-position 0
python -m guidewire.pipeline.parallel --split-position 0 --reuse-run "$PAIRED_RUN"
```

GPU 0 uses six frames and GPU 1 uses the latest four. Each trains the ResNet-18 and numeric classifiers with seeds 0–2 on the same geometry and metadata. See [model inputs](../MODEL_ARCHITECTURES.md#four-frame-and-encoder-comparison) and [progress](../grp2/PROGRESS.md#crop-history-and-encoder-comparison--december-14-2026).

**Read results.** In the printed run directory, compare `frames6/summary.md` with `frames4/summary.md`. Each reports seed means for balanced accuracy and both recalls. The corresponding `metrics.json` includes per-seed overall accuracy, confusion matrices (rows true, columns predicted, RETRACT first), epochs and timing. The `validation` field on each arm is for the best seed. Use the rows in `runs` for a three-seed mean. Keep private outputs on Perlmutter.

**Decision time.** Updated heuristic MLP runs automatically replay each arm's best validation seed and epoch. Each uses two warmups, then one decision per case on up to 16 evenly spaced validation cases. The synchronized timer starts with decoded images and ends with the action. Fresh detection, geometry, optional crop preparation and encoding, and classification are included. File reads, decoding, initialization and training are excluded. Each stage and the complete decision have their own median and p95 in milliseconds. Stage percentiles need not sum to the total. The numeric classifier skips crop preparation and encoding. Check for zero prediction mismatches before using timings. A 16-case p95 is descriptive. The standalone heuristic runner accepts `--no-benchmark` to skip timing.

**Older paired runs.** The first launcher saved features and metrics without classifier weights or latency. Replay checks both window reports, settings, cache presence and case order. It refits classifiers from saved features and times fresh validation decisions. Check `replay_selected_seed_and_confusion_match` for each arm. Matching confusion matrices do not establish identical weights. Retain the original accuracy reports. Reuse only a matching feature recipe, since older cache files do not identify every preprocessing revision.

**ADVANCE errors.** The updated summaries count missed ADVANCE cases, misses scoring in [0.40, 0.50), and cases missed by every seed. Compare recall by last depth change, tip detection, route availability and target visibility in the crop where applicable. Groups overlap and small counts are uncertain. The loss weights each class inversely to its training frequency. These checks leave the 0.5 decision threshold and model selection unchanged.

Andrew's [cached split-0 result](../BENCHMARK_PROGRESS.md#andrews-split-0-heuristic-crop--geometry-rerun) had a 25.87 percentage point recall gap (85.29% RETRACT, 59.42% ADVANCE). The [split-0 screening counts](../grp2/PROGRESS.md#current-poster-comparison--december-6) sum to 97 RETRACT and 170 ADVANCE training examples before screening. In the full split, this gives each RETRACT example about 1.75 times the loss weight of an ADVANCE example. This could affect the action balance. The comparison does not isolate weighting as a cause.

## Original detector comparison

`python -m guidewire.pipeline` defaults to `--wire-detector heuristic`. The completed run used `--geometry-transformer` and fitted three arms:

- `heuristic_crop_geometry` uses the notebook 08 wire crop (512 px, then 518 RGB), frozen ResNet-18 latest-frame and goal embeddings, the shared geometry vector, and the 12 depth/time values. The geometry vector includes tip, centroid, mask area, missing-tip, route summaries, and the geometry-transformer derived series. The head concatenates those inputs onto the `latest_goal_mlp` fusion.
- `geometry` is the geometry-transformer preset. DINOv2 patch tokens are unused. The model uses all 16 patch geometry channels, vessel-distance attention bias, all seven frames, and the full series branch.
- `geometry_metadata_series` is spatial geometry with a depth-and-time series branch. It also uses the patch geometry maps and vessel-distance bias. Its series branch keeps the six depth values and six time offsets.

Heuristic history masks are the strongest recurring piece on each history frame, or the strongest thin piece when no recurring piece is present. Those masks replace the soft wire-enhancement maps inside `case_geometry`.

Balanced accuracy is the mean of RETRACT recall and ADVANCE recall at threshold 0.5. Checkpoints are selected by validation balanced accuracy, with the earliest epoch on a tie. Standard deviations below are NumPy population standard deviations across the three seeds.

The historical December 12 benchmark used one in-memory validation case, two warmups and five timed repeats with CUDA synchronization. It included detection, history masks, geometry, cropping, frozen ResNet-18 encoding and a newly initialized classifier. It excluded disk I/O and geometry-transformer inference. Keep these measurements separate from the trained-classifier protocol above.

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

## Separate records

- The earlier 69.0% teammate result stays separate. Its configuration was not recovered.
- The nnU-Net segmentation pilot stays separate. Dataset 503 fold-0 validation scored 0.810 mean Dice and 0.972 mean clDice on six frames. That result supports the segmentation pilot only.

## Next steps

1. Repeat the heuristic setup on Split 1.
2. Run a matched heuristic-versus-nnU-Net steering comparison on the same eligible cases, with the same features and fitting protocol, using out-of-fold nnU-Net predictions where required. Report balanced accuracy and both class recalls.
3. Benchmark the trained pipeline with the classifier head loaded once and reused.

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

The second command is the pending matched comparison. Validation cases with a segmenter-training episode are dropped. Steering-training masks use the fold that held that episode out. A single fold-0 checkpoint cannot supply out-of-fold training masks. If the marks CSV is elsewhere, pass that Perlmutter path.

## Simpler geometry vote

Use the heuristic history masks and the geometry-transformer feature path from this branch. Train the three depth/time-summary models on those features. Each decision uses one geometry extraction and a majority vote from the three fitted classifiers.

```sh
python -m guidewire.pipeline.geometry_vote \
  --data-dir "$DATA_DIR" --split-position 1 --device cuda --wire-input strongest-soft \
  --output-dir "$PSCRATCH/waldo-pipeline/geometry-vote-split1"
```

The command evaluates every validation case and writes aggregate accuracy, balanced accuracy, both recalls, and private checkpoints. It then replays up to 16 evenly spaced validation cases from decoded frames, with a fresh heuristic detection and geometry extraction for each case. The decoded-frame timer includes the vote and starts after loading. The file-to-decision timer also includes reading and decoding the saved images. Both report median and p95 after two warm-up cases. File timings may reflect a warm filesystem cache. The test partition remains reserved.

The strongest-soft mode keeps the selected history masks for recurrence and retains the continuous wire-filter response. On split 1 it reached 71.23% overall and 70.63% balanced accuracy, versus 57.53% and 56.49% for strongest-binary. Use strongest-binary to reproduce the earlier mask-only benchmark. Use original-soft to restore all recurring segments and the continuous response.

The graded-wire vote averaged 66.76% balanced accuracy across splits 1–4. The 70.63% split‑1 result did not repeat on splits 2–4. See the [full benchmark](https://github.com/tnt07-t/waldo-guidewire-policy/blob/1184f50/docs/BENCHMARK_PROGRESS.md#full-graded-wire-pipeline-on-splits-24) for class recalls and both timing boundaries.

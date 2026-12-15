# Dual-detector ADVANCE/RETRACT pipeline

Status: the Split 0 matched heuristic-versus-nnU-Net steering comparison is complete on Perlmutter. The held-out test partition remains reserved.

This note records the runnable crop + geometry path with `--wire-detector heuristic|nnunet`. Heuristic preprocessing still uses the notebook 08 recurring-piece crop. The nnU-Net arm places the same 512 crop from the newest-frame mask midpoint, with the frame-center fallback when the mask is empty. The frozen ResNet-18 latest+goal head, Dataset 503 channel order, and the geometry-transformer series are unchanged. Crop localization uses the main-branch upper-quantile and midpoint shortcuts. Only aggregate results are included. Real images, marks, masks, predictions, and checkpoints stay on Perlmutter.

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

Preprocessing can select the same detectors. `python -m guidewire.temporal.evaluation --wire-localization` still crops with the heuristic detector. Adding `--wire-detector nnunet --nnunet-model` predicts the newest history mask and centers the 512 crop on that mask. The nnU-Net steering arm uses that crop. The December 12 heuristic run used the heuristic crop only. The later matched comparison used the nnU-Net crop for the nnU-Net arm.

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

Heuristic geometry extraction runs over `--workers` spawned processes (default 8), each with an equal share of the allocated CPUs and its own CUDA context on the shared GPU.
The workers start when the run starts and serve every partition. Starting one took about 45 s on Perlmutter, mostly import file-system waits, so that start overlaps case loading and crop extraction and is paid once.
Cases are independent, so the features equal those of `--workers 1`, which keeps everything in one process.
Crop features are prepared 16 cases at a time with `prepare_batch`; batched encoder calls can differ from one-case calls in the last float digits.
Detection and the history masks share one wire-stage pass per case.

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

## Episode-grouped cross-validation

Compare the original-soft and strongest-soft three-seed votes on five identical outer folds. The pool is the supplied split-0 train and validation episodes. Its test episodes are excluded from this experiment. Each development episode is scored once. Every outer training pool is split again by episode for checkpoint selection. Static overlay masks and model normalization are fitted on that fold's fit episodes. Outer scores never select checkpoints.

The heads, input modes, seeds, 0.5 threshold, epoch budget, early stopping, class recalls, and timing scopes match the corresponding [development runs](../BENCHMARK_PROGRESS.md#full-graded-wire-pipeline-on-splits-24). Fold memberships and inner fit sizes differ from those runs, so the most direct comparison is the two arms on the same outer cases. The summary includes pooled held-out metrics, fold-level scores and differences, and a paired episode-bootstrap interval conditional on the fitted models. Case scores and checkpoints remain private on Perlmutter.

```sh
OUT="$PSCRATCH/waldo-pipeline/geometry-cv-v1"
python -m guidewire.pipeline.geometry_cv --data-dir "$DATA_DIR" --output-dir "$OUT" --plan
sbatch -A YOUR_GPU_ACCOUNT scripts/geometry_cv.sbatch "$DATA_DIR" "$OUT"
# After all five tasks finish
python -m guidewire.pipeline.geometry_cv --data-dir "$DATA_DIR" --output-dir "$OUT" --summarize
```

The plan reads metadata only. The batch script requests one shared GPU at a time and lowers scheduler priority. It writes to a separate directory and measures both decoded-frame and file-to-decision latency for each arm. Set `WALDO_PYTHON` for a project environment outside the loaded PyTorch module.

### Completed five-fold geometry comparison

Perlmutter array `63100449` completed all five folds using commit `b01e141`. Both variants scored the same 347 cases from 95 development episodes. The 69 cases in the supplied split-0 test partition were reserved. Each arm voted across three seeds.

| Wire inputs | Earlier mean BA, splits 1–4 | Five-fold mean BA ± SD | Pooled BA | Pooled accuracy | RETRACT recall | ADVANCE recall | Decoded-frame median range | File-to-decision median range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original soft | 66.66% | 57.25 ± 4.59 pp | 57.14% | 58.79% | 50.38% | 63.89% | 1.34–1.45 s | 2.28–2.57 s |
| Strongest soft | 66.76% | 57.17 ± 3.20 pp | 57.03% | 57.35% | 55.73% | 58.33% | 1.47–1.58 s | 2.56–2.86 s |

Outer fold BA values were 56.90%, 57.74%, 58.33%, 63.82%, and 49.47% for original soft and 59.89%, 51.45%, 57.35%, 56.68%, and 60.45% for strongest soft. The paired difference in pooled BA was −0.11 percentage points (strongest minus original), with a 95% episode-bootstrap interval of −5.04 to +4.86 points conditional on these fits. The variants traded class recall with a similar pooled BA. The earlier split means use overlapping validation cases and different checkpoint selection. Suhani’s ResNet crop + geometry pipeline was evaluated in separate runs.

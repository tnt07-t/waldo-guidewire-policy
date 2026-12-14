# Dual-detector ADVANCE/RETRACT pipeline

Status: the Split 0 heuristic steering benchmark is complete on Perlmutter. The matched nnU-Net steering arm is still pending. The held-out test partition remains reserved.

This note records the runnable crop + geometry path with `--wire-detector heuristic|nnunet`. The implementation reuses notebook 08 cropping, the frozen ResNet-18 latest+goal head, Dataset 503 channel order, and the geometry-transformer series. Crop localization uses the main-branch upper-quantile and midpoint shortcuts. Only aggregate results are included. Real images, marks, masks, predictions, and checkpoints stay on Perlmutter.

The teammate report of 65.1% to 69.0% balanced accuracy is a separate, unrecovered configuration. The scores below are not a matched comparison with that report.

## Implementation checked in the local code

`python -m guidewire.pipeline` defaults to `--wire-detector heuristic`. The completed run used `--geometry-transformer` and fitted three arms:

- `heuristic_crop_geometry` uses the notebook 08 wire crop (512 px, then 518 RGB), frozen ResNet-18 latest-frame and goal embeddings, the shared geometry vector, and the 12 depth/time values. The geometry vector includes tip, centroid, mask area, missing-tip, route summaries, and the geometry-transformer derived series. The head concatenates those inputs onto the `latest_goal_mlp` fusion.
- `geometry` is the geometry-transformer preset. DINOv2 patch tokens are unused. The model uses all 16 patch geometry channels, vessel-distance attention bias, all seven frames, and the full series branch.
- `geometry_metadata_series` is spatial geometry with a depth-and-time series branch. It also uses the patch geometry maps and vessel-distance bias. Its series branch keeps the six depth values and six time offsets.

Heuristic history masks are the strongest recurring piece on each history frame, or the strongest thin piece when no recurring piece is present. Those masks replace the soft wire-enhancement maps inside `case_geometry`.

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

# Dual-detector ADVANCE/RETRACT pipeline

See [comparison runs](../../README.md#comparison-runs) for commands and [latency](../LATENCY.md) for the trained Base38 timing protocol.

## Implementation checked in the local code

`python -m guidewire.pipeline` defaults to `--wire-detector heuristic`. The completed run used `--geometry-transformer` and fitted three arms:

- `heuristic_crop_geometry` uses the notebook 08 wire crop (512 px, then 518 RGB), frozen ResNet-18 latest-frame and goal embeddings, the shared geometry vector, and the 12 depth/time values. The geometry vector includes tip, centroid, mask area, missing-tip, route summaries, and the geometry-transformer derived series. The head concatenates those inputs onto the `latest_goal_mlp` fusion.
- `geometry` is the geometry-transformer preset. DINOv2 patch tokens are unused. The model uses all 16 patch geometry channels, vessel-distance attention bias, all seven frames, and the full series branch.
- `geometry_metadata_series` is spatial geometry with a depth-and-time series branch. It also uses the patch geometry maps and vessel-distance bias. Its series branch keeps the six depth values and six time offsets.

Heuristic history masks are the strongest recurring piece on each history frame, or the strongest thin piece when no recurring piece is present. Those masks replace the soft wire-enhancement maps inside `case_geometry`.

Balanced accuracy is the mean of RETRACT recall and ADVANCE recall at threshold 0.5. Checkpoints are selected by validation balanced accuracy, with the earliest epoch on a tie. Standard deviations below are NumPy population standard deviations across the three seeds.

## Split 0 heuristic steering benchmark — December 12

Split 0 used 267 training cases and 80 development validation cases. The heuristic detector supplied the wire masks and geometry. nnU-Net was unused for this steering run.

The first attempt stopped while loading DINOv2 after a Hugging Face cache lock. The completed retry preloaded the weights in a separate cache and reused the existing pipeline feature cache. Aggregate reports are `summary.md` and `metrics.json` in `heuristic-geometry-split0-20261212-141221` on Perlmutter.

BA and recalls are percentages. Standard deviation is in percentage points. Mean recalls are the three-seed averages that belong with mean BA.

| Arm | Seed 0 BA | Seed 1 BA | Seed 2 BA | Mean BA | Std | Mean RETRACT recall | Mean ADVANCE recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic crop + geometry (`heuristic_crop_geometry`) | 74.49 | 67.65 | 68.35 | 70.16 | 3.07 | 82.35 | 57.97 |
| Geometry transformer (`geometry`) | 59.91 | 65.47 | 68.29 | 64.56 | 3.48 | 75.49 | 53.62 |
| Spatial geometry with depth and time (`geometry_metadata_series`) | 68.29 | 68.41 | 69.12 | 68.61 | 0.37 | 84.31 | 52.90 |

For this run, take mean recalls from the three seeds in `metrics.json`. The historical summary shows seed 0 recalls alongside mean balanced accuracy.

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

## Episode-grouped cross-validation

Compare the original-soft and strongest-soft three-seed votes on five identical outer folds. The pool is the supplied split-0 train and validation episodes. Its test episodes are excluded from this experiment. Each development episode is scored once. Every outer training pool is split again by episode for checkpoint selection. Static overlay masks and model normalization are fitted on that fold's fit episodes. Outer scores never select checkpoints.

### Completed five-fold geometry comparison

Perlmutter array `63100449` completed all five folds using commit `b01e141`. Both variants scored the same 347 cases from 95 development episodes. The 69 cases in the supplied split-0 test partition were reserved. Each arm voted across three seeds.

| Wire inputs | Earlier mean BA, splits 1–4 | Five-fold mean BA ± SD | Pooled BA | Pooled accuracy | RETRACT recall | ADVANCE recall | Decoded-frame median range | File-to-decision median range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original soft | 66.66% | 57.25 ± 4.59 pp | 57.14% | 58.79% | 50.38% | 63.89% | 1.34–1.45 s | 2.28–2.57 s |
| Strongest soft | 66.76% | 57.17 ± 3.20 pp | 57.03% | 57.35% | 55.73% | 58.33% | 1.47–1.58 s | 2.56–2.86 s |

Outer fold BA values were 56.90%, 57.74%, 58.33%, 63.82%, and 49.47% for original soft and 59.89%, 51.45%, 57.35%, 56.68%, and 60.45% for strongest soft. The paired difference in pooled BA was −0.11 percentage points (strongest minus original), with a 95% episode-bootstrap interval of −5.04 to +4.86 points conditional on these fits. The variants traded class recall with a similar pooled BA. The earlier split means use overlapping validation cases and different checkpoint selection. Suhani’s ResNet crop + geometry pipeline was evaluated in separate runs.

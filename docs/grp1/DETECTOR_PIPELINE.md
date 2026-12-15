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

The `--benchmark` timer decides up to 16 evenly spaced in-memory validation cases three times each, after two warmup decisions, with CUDA synchronization.
Disk IO is excluded.
On the heuristic path it times detection, history masks, geometry features, the wire crop, frozen ResNet-18 encoding of the cropped goal and latest frame, and a newly constructed crop+geometry head.
That head is not the selected training checkpoint, and the geometry-transformer models are outside the timer.
It reports the median, p95 and maximum over all timed decisions, each case's median, and a per-stage split of one more decision of the slowest case.
That one decision runs its stages in turn, so its stage times add up to more than a timed decision, which overlaps them.
`python -m guidewire.pipeline.latency` runs the same timer on the same cases without fitting anything.
The timings recorded below predate this protocol: they are five repeats of one case.

## Decision latency - December 14

Status: commit `bbf3473` took 123.72 ms median, 138.91 ms p95 and 142.78 ms maximum per decision on Perlmutter.
That run decided the 16 split 0 validation cases three times each after two warm-ups, on an A100, for the action ADVANCE with a tip found.
`overlap_matches_sequential` was true.
The 4,692 ms recorded below timed the path from before December 13, so the two changes together cut a decision to about one thirty-eighth.
How much of that each change gave is unknown, because the December 13 path was never timed on its own.

The slowest case, decided once more with its stages in turn, split as follows.
The stage times add up to 196.24 ms, more than a timed decision, because a timed decision overlaps them.

| Stage | ms |
|---|---:|
| scan | 10.86 |
| refill | 24.20 |
| wire_stages | 52.66 |
| detection | 20.88 |
| crop_resize | 17.52 |
| vessels | 25.44 |
| route | 18.27 |
| series | 22.77 |
| encoder | 3.06 |
| head | 0.58 |

In that run `wire_stages` held the wire filters, their download, the piece extraction and the recurrence, and `detection` held the history masks.
The host work that follows the wire filters was the longest chain: the pieces, the detection, then the series.

### Second round, commit `b763fc1`

Timed on Perlmutter with the same command and protocol: 110.98 ms median, 126.15 ms p95 and 127.21 ms maximum per decision.
`overlap_matches_sequential` was true.
The slowest case, with its stages in turn, split as follows; the stage times add up to 171.79 ms.

| Stage | ms |
|---|---:|
| scan | 8.63 |
| refill | 25.06 |
| wire_filters | 7.53 |
| wire_stages | 49.86 |
| detection | 3.62 |
| crop_resize | 11.35 |
| history_masks | 2.55 |
| vessels | 25.46 |
| goal_route | 16.49 |
| route | 10.46 |
| encoder | 3.08 |
| series | 5.89 |
| head | 1.81 |

The wire filters and their download take 7.53 ms, so the device is not what the wire stage waits for.
Extracting the pieces and counting their recurrence on the host takes 49.86 ms, more than any other stage and about two and a half times the laptop's time for noisier synthetic frames.
Whether that is few CPUs for the worker threads or many marked pixels in the real frames is not known yet.
The next run reports both: `host` holds the CPU and thread counts, `slowest_case_wire_counts` the pixel and piece counts per frame, and the stage is split into `wire_pieces` and `wire_recurrence`.
The pieces are now also labelled inside the bounding box of the marked pixels when that is under half the frame.

### Fifth round, the scan labelled side by side

Timed on Perlmutter with 32 CPUs: 98.30 ms median, 108.04 ms p95 and 111.30 ms maximum per decision.
`overlap_matches_sequential` was true.
The p95 fell by 13.83 ms and the maximum by 14.41 ms, but the median stayed where it was.
The slowest case, position 0, split into scan 9.24, refill 24.04, wire_filters 7.43, wire_pieces 10.06, wire_recurrence 8.68, detection 5.54, crop_resize 15.32, history_masks 1.88, vessels 25.45, goal_route 17.55, route 9.11, wire_series 4.33, encoder 2.95, series 1.44 and head 0.57 ms.

So the scan is back near 9 ms.
In that split the device chain adds up to 85.15 ms and the wire chain, from the scan through the encoder, to 83.26 ms, yet the case took 104.12 ms overlapped.
The overlapped decision therefore waits on something the split, which runs its stages in turn, does not show.
Host threads holding the interpreter lock could delay the main thread as it issues device work, for example.

The next run reports `median_case_finished_milliseconds`: for the case with the median time, decided three more times with its stages overlapped, the median time each stage finished at (`StageTimeline`).
The device is drained only at the start, so the gaps between those times show which chain the decision waits for.

### Fourth round, commit `91421aa`, and what followed

Timed on Perlmutter with 32 CPUs: 97.49 ms median, 121.87 ms p95 and 125.71 ms maximum per decision.
`overlap_matches_sequential` was true.
The slowest case, position 5, split into scan 39.16, refill 26.87, wire_filters 7.89, wire_pieces 13.72, wire_recurrence 9.16, detection 5.32, crop_resize 11.22, history_masks 1.86, vessels 26.80, goal_route 17.64, route 10.01, wire_series 4.24, encoder 3.02, series 1.18 and head 0.58 ms.
Its history frames held 52,827 to 146,981 marked pixels and 11,156 to 28,215 thin pixels.

The recurrence fell from 32.42 to 9.16 ms and the series after the search from the goal from 6.69 to 1.18 ms.
The scan rose from 9.41 to 39.16 ms.
`scan_frames` labelled the cursor candidates of its eight rows one after another on the calling thread, where `scan` had labelled each frame on its own worker thread.
The device chain, scan, refill, wire filters, vessels, the search from the goal and the series, adds up to 118.74 ms, close to the case's 125.31 ms median, so the scan sits on the longest chain.

Change that followed, not timed on Perlmutter yet: `scan_frames` labels the rows on the worker threads, side by side.
The masks are the same, since each row reads only its own frame and static overlay.

### Third round, commit `c3718c7`, and what followed

Timed on Perlmutter with 32 CPUs: 113.21 ms median, 130.79 ms p95 and 134.45 ms maximum, the same as the second round within run-to-run spread.
That commit only added the counts and the finer split.
The slowest case split into scan 9.41, refill 25.72, wire_filters 7.53, wire_pieces 12.75, wire_recurrence 32.42, detection 3.21, crop_resize 7.63, history_masks 2.09, vessels 25.40, goal_route 15.88, route 2.59, encoder 3.00, series 6.69 and head 2.02 ms.

Its history frames held 154,541 to 188,646 marked pixels in 10,766 to 11,180 pieces, of which 31,532 to 50,472 pixels per frame were kept as thin pieces, spread over 87% to 94% of the frame.
So the recurrence, at 32.42 ms, read about 240,000 pixels in each of six frame-sized tables, and the worker threads were not short of CPUs.
The frame scans took 9.41 ms on 32 CPUs, about what they take one after another: their many short numpy calls hand the interpreter lock back and forth.

Changes that followed, not timed on Perlmutter yet.
Their features equal commit `c3718c7` bit for bit on six synthetic native-size cases on the CPU.

- The recurrence dilates each frame's thin pieces by OR-ing four shifted copies along each axis (`_dilated`), and each frame reads the other frames' dilations at its own pixels, frame by frame on the worker threads.
  The summed-area tables and their four lookups per pixel are gone.
- The frame scan runs its pixel passes on the device (`scan_frames`).
  The edge and the static overlays stay on the device between decisions, and the device reports where each frame holds near-white pixels, so the host labels cursor candidates only inside that window.
  The worker threads now only convert the frames to gray, one call each.
- What the series reads of the wire alone (`wire_series`) is worked out while the search from the goal is still running, so little is left after it.

Laptop CPU, one synthetic case: recurrence 10.1 to 4.0 ms, and the series work left after the search from the goal 4.2 to 0.8 ms.
The scan cannot be judged on the laptop, where its device passes run on the CPU.

After these, the longest chain should be the device one: scan, refill, wire filters, vessel filters, then the search from the goal.

### Second round, in detail

These changes follow from the first split.
Their features equal commit `bbf3473` bit for bit on five synthetic native-size cases on the CPU.

- Each host stage starts as soon as what it reads exists, where before it waited for a whole earlier stage.
  The pieces are extracted while the wire response is still coming off the device.
  The crop, the route and the history masks start once the wire piece is chosen.
  The along-vessel search from the goal reads the vessels alone, so it starts when they are filtered and no longer waits for the wire.
- The strongest piece of a frame is picked from the pixel lists the piece extraction already holds (`strongest_piece` with `pixels`).
  Before, each mask was labelled again, seven times per decision.
- The route at the stronger vessel threshold, which only checks the first route, is traced beside it on a pool thread.
  The tip direction is searched inside the wire mask's bounding box.
- The along-vessel search stores every grid edge from both ends in a layout kept per grid size.
  scipy then builds no transposed graph, and the distances are the same sums.
- The two crops are resized side by side.
- The frame scan compares the 8-bit levels with the cursor level and makes no float copy of the frame.

The clocked stages of that commit are `scan`, `refill`, `wire_filters`, `wire_stages`, `detection`, `crop_resize`, `history_masks`, `vessels`, `goal_route`, `route`, `encoder`, `series` and `head`.
`wire_filters` is the device work and its download, `wire_stages` the pieces and their recurrence, `detection` the chosen piece, and `series` what remains after `goal_route`.

Laptop CPU, one synthetic case, host stages before and after this round: scan 5.2 to 3.4 ms, detection with history masks 8.1 to 2.5 ms, the search from the goal 15.5 to 12.3 ms, crop 8.2 to 4.6 ms.
The route, timed on its own, went from 9.5 to 6.0 ms.

Device work that could still be cut, none of it tried, because it only runs on CUDA and cannot be checked on the laptop:

- The device idles while the wire codes, crests and response are copied to the host, about 40 MB.
  Copies into pinned memory would let the vessel filters start at once.
- The refill issues several hundred small device calls over about 37 windows.

### First round, commit `bbf3473`

The laptop numbers below show which host work was removed, not what a decision costs on an A100.

To time the current code on a GPU node, with nothing fitted:

```sh
python -m guidewire.pipeline.latency --split-position 0
python -m guidewire.pipeline.latency --synthetic
```

The first command times the 16 validation cases that `--benchmark` times, with the same protocol, and prints the same `timing` line.
It reads the training frames once for the static overlay mask and decodes only those 16 cases.
The second command times invented native-size frames and needs no dataset.
Both print `overlap_matches_sequential`, which is true when every timed case gave the same features with its stages overlapped as with them run in turn.

What changed in `decision_features`:

- The host stages overlap the device ones on `stage_pool` threads.
  The wire pieces, the detection, the history masks and the crop are worked out while the device filters the vessels.
  The route and the frame series are worked out side by side while the device encodes the two crops.
  The mask the route reads is built beside the frame scans.
- The recurrence of the wire pieces is counted on the host from a summed-area table of each frame's pieces (`_near_pixels`).
  The device lookup would have queued behind the vessel filters, and on a CPU it dilated six whole frames.
- Frangi's `c` selects the upper tail of all eight frames in one `topk` call.
  Before, each frame's usable pixels were gathered and sorted whole in float64.
  The two order statistics are interpolated with `torch.quantile`'s own arithmetic, so `c` is bit for bit the same.
- Only the wire pieces that reach the high threshold have their ridge pixels sorted, with one integer key per pixel.
  No other piece can be kept, so the kept pieces are the same.
- The cursor search stops when no blob has a fitting size and grows the outline only around the blobs it keeps.
- The refill no longer copies the batch out and back while every frame is still being filled.
- The Hessian kernels stay on the device between decisions.

Nothing that a decision computes changed.
On four synthetic native-size cases the embeddings, geometry vector, route, tip and mask equal the December 13 code bit for bit on the CPU.
The cached `heuristic_*_v2.npz` and crop features stay valid.

Laptop CPU, the same four cases: 1,930 ms median before, 1,693 ms after.
The clocked wire stage fell from about 240 ms to about 135 ms and Frangi's `c` from 152 ms to 34 ms for eight frames.
A case whose frames hold many near-white specks scanned in about 16 ms, down from 34 ms.

Not done, because each changes what a decision computes or what the timer measures:

- Reusing per-frame work across decisions of one episode.
  Five of six history frames and the goal frame repeat between consecutive decisions, so the refill, the wire filters and the vessel filters could run on two frames in place of eight.
  The timer decides independent cases, so it would not show this, and batches of other sizes can differ in the last float digits on a GPU.
- Half precision, TF32, a smaller frame, or a compiled encoder.
  Each changes the features the classifier was fitted on.

## Decision latency - December 13

The December 12 timer ran detection, geometry and the crop as separate calls, at 4,345 ms per decision on Perlmutter before this change.
`decision_features` in `guidewire/pipeline/features.py` now computes one decision in a single pass.
The numbers in this section are from a laptop CPU and only show where the time went.
The December 14 section above holds the first Perlmutter timing of the new path, together with the changes that followed it.
The rerun recorded below still timed the old path, at 4,692 ms.

What was removed:

- The newest frame was refilled on the CPU with scipy for the single-frame route. It now joins the other frames in one device batch.
- The history frames were scanned and refilled three times (detection, geometry series, crop) and are now scanned and refilled once. The wire stages serve the detection, the history masks and the crop box.
- The geometry vector reads only the frame series, so the patch descriptors and the 128-source pairwise vessel search are skipped (`case_series`).
- The wire response is not filtered when binary detector masks replace it.
- Piece widths came from a full-frame distance transform per frame. A thresholded 7 px top-hat cannot hold a 7 x 7 square, so no piece pixel is farther than 3 * sqrt(2) px from the background, and a 9 x 9 window search on the device gives the same distances (`code_crests`). A frame that breaks this bound falls back to scipy.
- The chosen wire piece was measured with twelve geodesic searches and is now measured with three on one pixel graph.

On synthetic native-size cases the features, tips, masks and embeddings equal the previous code bit for bit on the CPU.
On a GPU the single batch can differ from the separate batches in the last float digits, as the batched crop preparation already does.
The cached `heuristic_*_v2.npz` features stay valid.

Laptop CPU, one synthetic 1065 x 1050 case: 6.6 s before, 2.1 s after.
About 1.9 s of the remainder is dense filtering that runs on the GPU on Perlmutter (refill, top-hat, Frangi, encoder).
The CPU-bound remainder (scans, piece labelling, geodesics, route and goal searches, crop resize) fell from about 0.45 s to about 0.07 s.

Why the time is bounded per decision: every stage works on fixed-size arrays (seven frames, a 1/3 route grid, a 1/4 goal grid), the refill doubles its width at most nine times, and no stage loops in Python per wire piece any longer.
Heavy-noise and no-wire synthetic cases stayed within about 1.2 times the ordinary case.
The benchmark's `milliseconds_max` and `slowest_case_stage_milliseconds` give the measured bound and its stage split on real cases.

## Split 0 heuristic crop + geometry rerun - December 13

Run on Perlmutter with the heuristic detector, seeds 0 to 2, and the cached split 0 features.
nnU-Net and the geometry transformer were unused.
The test partition remains reserved.

```sh
python -m guidewire.pipeline --split-position 0 --seeds 0 1 2 --benchmark \
  --cache-dir "$PSCRATCH/waldo-pipeline-cache/split0-parallel" \
  --output-dir "$PSCRATCH/waldo-pipeline/heuristic-split0-seeds012-$(date +%H%M%S)"
```

BA, accuracy and recalls are percentages.
The best epoch is the checkpoint selected by validation BA, out of the epochs run before early stopping.

| Seed | Best epoch | Epochs run | Val BA | Val accuracy | RETRACT recall | ADVANCE recall | Train BA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 51 | 66 | 73.08 | 71.25 | 85.29 | 60.87 | 91.25 |
| 1 | 9 | 24 | 70.91 | 68.75 | 85.29 | 56.52 | 76.90 |
| 2 | 45 | 60 | 73.08 | 71.25 | 85.29 | 60.87 | 86.91 |

Mean validation BA was 72.36% with a population standard deviation of 1.02 points.
The selected seed was 0.
Mean validation accuracy was 70.42%, mean RETRACT recall 85.29%, and mean ADVANCE recall 59.42%.
Mean training BA was 85.02%, a 12.66-point gap from the validation mean.
ADVANCE recall stayed below RETRACT recall in every seed.
The missing-tip rate was 0% on both the training and the validation cases.

The benchmark reported 4,692.45 ms median and 4,737.39 ms p95 per decision, for the action ADVANCE with a tip found.
That report has the old shape, five repeats of one case with no stage split, so this run timed the path from before the December 13 single-pass change.
The December 14 section above holds the first Perlmutter timing of the single-pass path.
A run on commit `77d381b` or later prints a `timing` line with `cases`, `milliseconds_max` and `slowest_case_stage_milliseconds`.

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

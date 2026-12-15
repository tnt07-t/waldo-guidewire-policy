# Wire-vessel geometry transformer on DINOv2

Status: geometry models have been trained on real split-0 and split-1 data on Perlmutter. The Split 0 detector-mask runs, including the matched nnU-Net comparison, are recorded below. The held-out test partition remains reserved.

## Split-0 recall comparison

The matched run used the same cached features, 267 training cases, 80 validation cases and three seeds. Both arms used the same spatial geometry and vessel-distance bias. The second arm kept depth and time as its sequence summary and removed the derived route and wire-motion measurements from that summary branch.

| Arm | Balanced accuracy | RETRACT recall | ADVANCE recall | ROC AUC |
|---|---:|---:|---:|---:|
| Full geometry | 63.60% | 76.47% | 50.72% | 0.645 |
| Spatial geometry with depth and time | 65.84% | 68.63% | 63.04% | 0.631 |

Balanced accuracy improved by 3.2, 0.6 and 2.9 points across the seeds. The absolute recall gap fell from 28.6 to 4.6, 32.4 to 7.5, and 16.2 to 4.6 points. The summary branch affected the operating point on this split. These runs changed the derived summaries as a group, so they do not isolate an individual feature.

Run again with the existing training entry point:

```bash
python -m guidewire.geometry train --cache-dir "$CACHE_DIR" --output-dir "$OUTPUT_DIR" \
  --device cuda --seeds 3 --epochs 100 --patience 15 --arms geometry custom \
  --base geometry --series metadata --name geometry_metadata_series
```

The separate threshold experiment used three episode-grouped training folds and 15 fixed epochs. On its own matched fit, replacing the 0.5 threshold with a training-selected threshold changed validation balanced accuracy from 56.59% to 54.90%. RETRACT and ADVANCE recalls changed from 58.82% and 54.35% to 59.80% and 50.00%. The threshold change did not improve recall balance on this split.

## Split-1 replication

The Perlmutter run used Andrew's code at `faa4928`, with 271 training cases and 73 validation cases from 20 episodes. Training and validation shared no episodes. Both variants used the same cached inputs and three seeds (0–2), with up to 100 epochs and patience 15. Both use patch-level wire and vessel geometry and along-vessel distance in attention. Both have the DINOv2 input disabled at the classifier. The simpler variant keeps depth and time in the per-frame summary and drops derived route and wire-motion summaries.

Extract the split-1 cache and rerun the matched training:

```bash
python -m guidewire.geometry extract --split-position 1 --device cuda --output-dir "$CACHE_DIR"
python -m guidewire.geometry train --cache-dir "$CACHE_DIR" --output-dir "$OUTPUT_DIR" \
  --device cuda --seeds 3 --epochs 100 --patience 15 --arms geometry custom \
  --base geometry --series metadata --name geometry_metadata_series --save-checkpoints
```

| Validation cohort | Variant | Balanced accuracy | RETRACT recall | ADVANCE recall | Recall gap |
|---|---|---:|---:|---:|---:|
| All 73 cases | Full geometry (`geometry`) | 64.22% | 61.76% | 66.67% | 4.91 pp |
| All 73 cases | Spatial geometry with depth and time (`geometry_metadata_series`) | 61.09% | 52.94% | 69.23% | 16.29 pp |
| 64 cases absent from split-0 validation | Full geometry | 63.76% | 58.89% | 68.63% | 9.74 pp |
| 64 cases absent from split-0 validation | Spatial geometry with depth and time | 62.45% | 53.33% | 71.57% | 18.24 pp |

Nine validation cases and two validation episodes also appeared in split-0 validation. The 64-case view and the 18-episode view absent from split-0 validation contained the same cases. Both are development checks using checkpoints selected on all split-1 validation cases. The test partition remains reserved.

The paired balanced-accuracy differences (simpler minus full) were −1.09, −6.98 and −1.32 percentage points across the three seeds on all 73 cases. The mean difference was −3.13 points (95% paired episode-bootstrap interval −8.73 to +3.06). On the 64-case cohort, the differences were +0.20, −6.27 and +2.16 points (interval −6.80 to +5.00). The split-0 recall-balance advantage for the simpler variant reversed on split 1. The validation results leave open which summary is better across episodes.

Perlmutter jobs `63073869` (cache extraction and training) and `63073922` (paired evaluation) finished in 16:58 and 0:39. These are job times. The aggregate paired output is under `${PSCRATCH}/waldo-component-runs/geometry-split1-63073869/paired-validation.json`.

## Split-0 detector-mask pipeline run — December 12

This record is separate from the split-0 recall comparison, the split-1 replication, and the crop-localization benchmark. It uses the end-to-end pipeline at `88e5775` with heuristic wire masks. The earlier geometry runs used the original cached heuristic maps from `guidewire.geometry.extract`. Those caches are a different wire input, so the scores below are not a matched rerun of the 63.60% / 65.84% table.

The Perlmutter command was `python -m guidewire.pipeline --split-position 0 --wire-detector heuristic --geometry-transformer --seeds 0 1 2 --benchmark`. Split 0 used 267 training cases and 80 development validation cases. Checkpoints were selected by validation balanced accuracy, with the earliest epoch on a tie. Test cases stayed reserved. nnU-Net masks were unused in this steering run. Aggregate reports remain in `heuristic-geometry-split0-20261212-141221` on Perlmutter. The full arm table, seed scores, and timing limits are in [DETECTOR_PIPELINE.md](../grp1/DETECTOR_PIPELINE.md).

`geometry` keeps the preset inputs: no DINOv2 tokens, all 16 patch geometry channels, vessel-distance attention bias, all seven frames, and the full series branch. `geometry_metadata_series` is spatial geometry with a depth-and-time series branch. It also uses the patch geometry maps and vessel-distance bias, and its series branch keeps the six depth values and six time offsets.

| Arm | Mean BA | Std | Mean RETRACT recall | Mean ADVANCE recall |
|---|---:|---:|---:|---:|
| Heuristic crop + geometry | 70.16% | 3.07 pp | 82.35% | 57.97% |
| `geometry` | 64.56% | 3.48 pp | 75.49% | 53.62% |
| `geometry_metadata_series` | 68.61% | 0.37 pp | 84.31% | 52.90% |

Per-seed BA was 59.91%, 65.47%, and 68.29% for `geometry`, and 68.29%, 68.41%, and 69.12% for `geometry_metadata_series`. Standard deviation is the population standard deviation across the three seeds. Balanced accuracy is the mean of the two class recalls at threshold 0.5.

Heuristic crop + geometry led the current Split 0 development run at 70.16% mean balanced accuracy, with 82.35% RETRACT recall and 57.97% ADVANCE recall across three seeds. `geometry_metadata_series` varied least across seeds and still had a mean ADVANCE recall of 52.90%.

Shuffling validation history frames lowered BA in every seed: mean BA moved from 64.56% to 51.92% for `geometry` and from 68.61% to 57.95% for `geometry_metadata_series`. The cause of that frame-shuffle drop remains open.

The 5,582.87 ms median and 5,602.98 ms p95 are timings for the in-memory heuristic crop-and-geometry path with a newly constructed head. Trained-model decision latency and geometry-transformer latency remain unmeasured. Missing-tip rate, localization error, wrong-end counts, and test-set performance remain open.

The teammate's 69.0% result and the Dataset 503 fold-0 scores of 0.810 mean Dice and 0.972 mean clDice stay separate records. The next steps after that run were to repeat the heuristic setup on Split 1, run a matched heuristic-versus-nnU-Net steering comparison, and benchmark the trained pipeline with the classifier head loaded once and reused.

## Split-0 matched detector-mask comparison

This record is separate from the December 12 heuristic detector-mask run above. It uses `suhani/nnunet-crop` at `c779d88`. Perlmutter batch job `63131357` completed with exit code `0:0` in 1 hour 30 minutes 12 seconds of batch wall time. Interactive job `63126543` ended with signal 9 and produced no final scores. The command used Split 0, seeds 0, 1, and 2, and `--compare --geometry-transformer --benchmark`. Scores are mean development validation balanced accuracy. Test cases stayed reserved. The transformer arms used detector masks from all six history frames. Crop-arm scores and the artifact paths are in [DETECTOR_PIPELINE.md](../grp1/DETECTOR_PIPELINE.md).

| Transformer | Heuristic masks | Seed std | nnU-Net masks | Seed std |
|---|---:|---:|---:|---:|
| `geometry` | 64.66% | 3.60 pp | 66.13% | 1.07 pp |
| `geometry_metadata_series` | 68.61% | 0.37 pp | 66.82% | 1.04 pp |

`geometry` is the plain geometry transformer. Replacing heuristic masks with nnU-Net masks raised its mean balanced accuracy by 1.47 points. `geometry_metadata_series` is spatial geometry with a depth-and-time series branch. The same mask change lowered its mean balanced accuracy by 1.79 points. The effect of nnU-Net varied by transformer configuration.

Heuristic crop + geometry scored 70.16% in the same comparison and remained the strongest Split 0 arm, 1.55 points ahead of the best transformer. That crop score is not a transformer result. The teammate-reported 69.0% result stays a separate experiment.

Class recalls for this comparison are not quoted here. A reported recall should average the per-seed validation recalls in `metrics.json`. The batch wall time is separate from inference latency. No new transformer latency was supplied with these aggregates.

Aggregate reports are under `$PSCRATCH/waldo-pipeline/compare-geometry-split0-63131357/`. The remaining next steps are the Split 1 heuristic repeat and the trained-pipeline latency benchmark with the classifier head loaded once and reused.

## Crop latency and next experiments

The separate Perlmutter GPU crop benchmark (job `63060774`) produced identical crop coordinates on all 16 cases. Median crop-stage time went from 814.8 ms to 801.0 ms. The median per-case saving was 19.9 ms. Batched preprocessing took 795.6 ms at the median, and midpoint selection took 10.7 ms. This benchmark timed crop localization. The later detector-pipeline timer measured a separate batch-one crop+geometry path and did not time the trained geometry-transformer models. Full trained-model inference still needs direct measurement.

1. **Profile full inference first.** Measure synchronized batch-1 p50 and p95 from input frames to logits. Time image preparation, wire and vessel filters, vessel-distance calculations, encoding and the head separately. Where inputs are reused between decisions, cache the goal image features and reuse per-frame work across overlapping history windows. Benchmark any rolling cache against the existing calculation.
2. **Isolate the source of the recall shift.** Fit both summary variants on the same episode splits and inspect action reversals, weak vessel maps and missing or fragmented wire detections. Add route, wire-to-goal, and wire-quality summaries back one group at a time. Use episode-held-out training folds for any threshold or feature selection.
3. **Compare lightweight wire inputs.** The Split 0 matched comparison is recorded above. Heuristic crop + geometry led that development run. Repeat the heuristic setup on Split 1. Benchmark the trained pipeline with the classifier head loaded once and reused. If class recalls are reported, average the per-seed validation recalls in `metrics.json`. Once the wire input is fixed, compare Tran's layered roadmap to the current roadmap with a shared wire input, including a weak-dye subgroup.
4. **Evaluate a simpler inference path.** Compare goal plus latest against a short history and the full history. For the geometry variants, measure the path with DINOv2 extraction skipped. If image features improve enough cases to justify their cost, test a fallback that calls the visual model only when geometry confidence is low. Select the fallback threshold on training folds and measure how often it triggers.

## Objective

Build a small transformer that predicts ADVANCE or RETRACT from frozen DINOv2 patch features plus an explicit description of where the guidewire is relative to the vessels and the goal, and how that relation changes over the six history frames.

The working question is not "can a transformer read the image" but "does the wire's relation to the vessel tree carry the decision".
An operator retracts when the wire is in the wrong branch, buckling, or not making progress along the route.
All three are statements about wire geometry relative to vessel geometry over time.

## What the preprocessing supplies

The ten techniques in `notebooks/results/` produce the inputs below.
Numbers are split-0 results recorded in those notebooks.

| # | Technique | Output | Reliability |
|---|---|---|---|
| 1-5 | Edge, fixed-overlay, warning-text and cursor masking, then masked-pixel filling | Cleaned grayscale frame and an `ignore` mask | Solid. Overlays shift at most 2 px between episodes. |
| 6 | Background flattening (σ = 60) | Diagnostic channel | Not used by the wire filter. |
| 7 | 7 px black top-hat after σ = 0.7 blur | Dense wire response, scaled by its 99.9th percentile | Isolates 3-4 px dark lines and rejects wider catheter and anatomy edges. |
| 8 | Recurring thin pieces across f1-f6 | Wire piece masks per frame | A recurring piece is found in 267/267 cases. An end of the strongest piece is within 25 px of the marked tip in 20/30. The automatic tip rule is right in only 9/30, with 11 wrong-end errors. |
| 9 | Multiscale Frangi for dark tubes, `c` at the 99.5th percentile | Continuous vesselness, 0-1 | 47% of goals lie within 10 px of the diagnostic mask, against 14% by chance. No binary mask was selected. |
| 10 | Within-episode dye ranking | Ranks frames by dye inside one episode | 95.5% agreement with a blind audit. Scores are not comparable across episodes. |

Two dataset facts make these maps usable together.
The view does not shift within a case, so a vessel map from one frame registers to every history frame without alignment.
`goal_xy` is in the same pixel coordinates as the history frames.

## Design principle: soft geometry first

The dense maps (techniques 7 and 9) are reliable.
The discrete objects built from them are not: the tip is wrong two times in three, there is no ordered wire polyline, and there is no vessel graph.

The architecture therefore consumes geometry at three levels, introduced in order of how much extraction they need.

- **Level 0, dense maps pooled onto patches.**
  Wire response, recurring-piece occupancy, vesselness and their orientations, averaged inside each DINOv2 patch at native resolution.
  Needs nothing beyond techniques 1-9.
- **Level 1, fields and relations.**
  A distance-to-goal field that travels along vessels, pairwise along-vessel distances between patches, and per-frame route progress.
  Needs a shortest-path computation on the vesselness map, but no binary mask, graph or tip.
- **Level 2, hard wire tokens.**
  Tip, arc-length polyline, tangents and curvature.
  Needs a better tip detector; deferred until Levels 0-1 show that wire geometry carries signal.

## Why geometry channels complement DINOv2

DINOv2-S/14 sees the 1065 × 1050 frame resized to 518 × 518, about half of native resolution.
A 3-4 px wire becomes under 2 px inside a 14 px patch, which is the thin-structure loss that motivated this route.
The geometry channels are computed at native resolution and only then pooled onto the same 37 × 37 grid, so each patch carries exact thin-structure evidence that the frozen features have blurred.
DINOv2 contributes context the filters cannot: anatomy, catheter, dye, devices and image quality.

## Geometry quantities

All quantities are computed per case by `guidewire.geometry.descriptors.case_geometry` on the unmarked goal frame (`goal_raw`) and the six history frames.

### Vessel roadmap

The roadmap is the pixelwise maximum of technique 9 vesselness over those seven frames.
Contrast is injected intermittently, so the maximum keeps vessels that were dyed in any of them.
The wire itself is a thin dark tube and also contributes, which is harmless because it lies inside a vessel.
A later variant can replace the maximum with the most-dyed frame from technique 10, restricted to frames at or before decision time.

### Goal field

`cost = (1 + floor) / (roadmap + floor)`, with `floor = 0.05`, is 1 on a strong vessel and 21 on background.
Dijkstra on an 8-connected grid at a quarter of native resolution, seeded at `goal_xy`, gives each location its distance to the goal along vessels, in native pixels.
Travel through background is allowed but expensive, so a branch that looks close in projection but connects far away gets a large distance.

### Per-patch descriptor, 16 channels per frame

| Channel | Meaning |
|---|---|
| `wire_mean`, `wire_max` | Technique 7 response in the patch |
| `wire_cos2`, `wire_sin2` | Wire line orientation as a double angle, scaled by coherence |
| `recurring` | Fraction of the patch covered by technique 8 recurring pieces (0 on the goal frame) |
| `vessel_mean` | This frame's vesselness |
| `roadmap_mean` | Roadmap vesselness |
| `roadmap_cos2`, `roadmap_sin2` | Roadmap orientation as a double angle, scaled by coherence |
| `wire_on_vessel` | Mean of wire × roadmap |
| `wire_off_vessel` | Mean of wire × (1 − roadmap) |
| `alignment` | Dot product of the wire and roadmap orientation vectors, about cos 2(θ_wire − θ_vessel) when both are coherent |
| `goal_geodesic` | `log1p(d / 100)` of the goal field at the patch center |
| `goal_euclidean` | `log1p(d / 100)` of the straight-line distance to the goal |
| `wire_change` | `wire_mean` minus the previous history frame's (0 on the goal frame and f1) |
| `ignored` | Fraction of the patch under the ignore mask |

Orientations come from the structure tensor of the response map summed over the patch, then rotated 90° so the angle follows the line rather than its gradient.
The double angle makes θ and θ + 180° identical, as they are for an unoriented line.

### Per-frame series, 6 values per history frame

| Value | Meaning |
|---|---|
| `depth_mm` | `depth_relative_mm` |
| `time_s` | `history_offsets_s` |
| `route_progress_px` | Smallest goal-field value over recurring wire pixels |
| `wire_goal_px` | Smallest straight-line distance from a recurring wire pixel to the goal |
| `on_vessel_fraction` | Σ(wire × roadmap) / Σ wire |
| `wire_found` | 1 if the frame has any recurring wire pixel |

`route_progress_px` does not need the tip.
The wire point closest to the goal along the vessels is the leading end whenever the wire heads toward the goal, so this value falls as the wire advances along the correct route.
It stops falling when the wire enters the wrong branch, buckles or stalls, even while depth keeps rising.

The derived scalars used by the probe and the model are the window and last-interval changes in depth, route progress and wire-to-goal distance, and the **transmission ratio**: route progress gained per millimetre advanced.
Two recorded RETRACT cases had depth rising by 13.6 mm and 26.1 mm over the window, which is the pattern a low transmission ratio should catch.

### Pairwise relation between selected patches

For the selected patches, Dijkstra at one eighth of native resolution gives the along-vessel distance between every pair, alongside their straight-line distance.
Both are stored as `log1p(d / 100)` and feed the attention bias.

## Architecture: wire-vessel transformer

`guidewire.geometry.model.WireVesselTransformer`, about 110k trainable parameters at width 64 with one layer.

1. **Token selection, fixed at extraction.**
   Each case keeps the K = 128 of 1369 patches with the highest score, where the score is the strongest wire response over the history frames plus roadmap vesselness, and patches within two patch widths of the goal are always kept.
   The same K positions are used in all seven frames, so a token index means the same anatomy in every frame.
2. **Token embedding.**
   `token = Linear(LayerNorm(DINOv2 patch)) + MLP(geometry descriptor) + Fourier(patch row, column) + frame embedding`.
   Either the DINOv2 term or the geometry term can be switched off.
3. **Spatial attention within each frame**, with an additive per-head bias `g_h(along-vessel distance, straight-line distance)` from a two-layer MLP.
   This is topology-aware attention without a vessel graph: two patches in parallel branches are far apart along the vessels even when close in the image.
4. **Temporal attention along each token's own position** across the goal frame and six history frames.
   The view is fixed, so this follows the same anatomy over time; wire arrival and departure show up through `wire_mean`, `recurring` and `wire_change`.
5. **Readout.**
   Attention pooling over the latest frame's tokens, concatenated with an MLP embedding of the per-frame series, then a two-layer classifier.

## The cheap test

The test is split so that every expensive step runs once.

1. **Extraction, once per split, on one GPU.**
   `python -m guidewire.geometry.extract` reads train and validation, fits the static overlay mask on train, runs the geometry for each case and the frozen DINOv2 encoder on the seven frames, and saves one file per partition with the selected tokens, descriptors, pairwise distances and series.
   For split 0 the cache is roughly 200 MB.
2. **Training, seconds per arm.**
   `python -m guidewire.geometry.train` loads the cache, standardizes geometry and series on the training partition, and trains each arm with three seeds using the project's existing `fit` loop: class-weighted cross-entropy, AdamW, checkpoint selected by validation balanced accuracy.
   It also fits the logistic-regression series probe and runs a frame-shuffle control.

### Run on Perlmutter

From the repository root, in the project kernel with PyTorch, timm, SciPy and scikit-learn, on a GPU node.
Start with the unit tests and a five-case smoke extraction before the full split.

```bash
python -m unittest tests.test_geometry tests.test_temporal tests.test_temporal_diagnostics tests.test_feature_normalization tests.test_vit
python -m guidewire.geometry extract --split-position 0 --limit 5 \
  --output-dir "$PSCRATCH/geometry/split0_smoke"
python -m guidewire.geometry extract --split-position 0 \
  --output-dir "$PSCRATCH/geometry/split0"
python -m guidewire.geometry train --cache-dir "$PSCRATCH/geometry/split0" \
  --output-dir "$PSCRATCH/geometry/split0_arms"
```

`python -m guidewire.geometry.extract` and `python -m guidewire.geometry.train` still work as before.

### Choosing a configuration

`python -m guidewire.geometry arms` lists the presets and the geometry channel names.
`train` runs every probe and preset by default, or only the arms named with `--arms`.
Any component flag builds a `custom` arm instead, starting from `--base` (default `hybrid_vessel`) and changing only what is given.

| Flag | Choices | Component |
|---|---|---|
| `--visual` / `--no-visual` | | DINOv2 patch tokens |
| `--geometry` / `--no-geometry` | | Geometry descriptor on each token |
| `--bias` | `none`, `euclidean`, `vessel` | Spatial attention bias |
| `--frames` | `all`, `latest` | Goal plus f1-f6, or goal plus f6 |
| `--series` | `none`, `metadata`, `full` | Per-frame series branch |
| `--channels` or `--drop-channels` | names from `arms` | Geometry channel subset |
| `--width`, `--heads`, `--layers`, `--dropout` | | Size, applied to every transformer arm |
| `--name` | | Report name of the custom arm |
| `--save-checkpoints` | | Save each seed's selected weights with their config |

```bash
# Two presets only
python -m guidewire.geometry train --cache-dir DIR --output-dir OUT --arms series_probe hybrid_vessel
# Full model without DINOv2 and with a straight-line bias
python -m guidewire.geometry train --cache-dir DIR --output-dir OUT --no-visual --bias euclidean
# Geometry-only arm without the goal field, next to the preset it changes
python -m guidewire.geometry train --cache-dir DIR --output-dir OUT --arms geometry custom \
  --base geometry --drop-channels goal_geodesic goal_euclidean --name no_goal_field
```

Saved checkpoints load with `guidewire.geometry.model.load_checkpoint(path)`, which rebuilds the model from the stored config.

`extraction.json` reports aggregate cache checks: case counts, the share of frames with a recurring wire, cases with no wire in any frame, finiteness and per-channel means.
`summary.md` holds the arm table.
Both are aggregate-only and safe to share; the cache files stay on Perlmutter.

### Arms

| Arm | DINOv2 tokens | Geometry descriptor | Attention bias | Frames | Series | Question |
|---|---|---|---|---|---|---|
| G0 `series_probe` | - | - | - | - | Derived scalars, logistic regression | Do route progress and transmission alone carry the label? |
| G1 `series_only` | - | - | - | - | Full, small MLP | Same, with a nonlinear head |
| G2 `visual` | yes | no | none | all | Depth and time only | DINOv2 at geometry-selected patches, the control |
| G3 `geometry` | no | yes | vessel | all | Full | Is geometry enough without image features? |
| G4 `hybrid` | yes | yes | none | all | Full | Do geometry channels add to DINOv2? |
| G5 `hybrid_euclidean` | yes | yes | straight-line | all | Full | Does any distance bias help? |
| G6 `hybrid_vessel` | yes | yes | along-vessel | all | Full | The full model |
| G7 `hybrid_latest` | yes | yes | along-vessel | goal and f6 | Full | Does history matter once geometry is explicit? |

### Controls reported with every arm

- The majority-class balanced accuracy, 0.5.
- **Frame shuffle.** The selected checkpoint is re-scored with the six history frames permuted.
  An arm that loses nothing is not using temporal order.
- Mean and standard deviation over three seeds, since 80 validation cases make single runs noisy.

### Decision rules

- If G0 or G1 beats 0.547 balanced accuracy (the static ResNet latest-plus-goal baseline), route progress is a real signal and Level 2 tip work is justified.
- If G3 matches G4, DINOv2 adds nothing beyond the geometry, and the image branch can be dropped for latency.
- If G6 beats G5, along-vessel topology matters beyond proximity.
- If G7 matches G6 and the shuffle control costs nothing, the decision depends on the current state and Route B below can be deprioritized.
- Report retract recall separately; the earlier static heads failed on it.

## Hypotheses beyond the first test

Each hypothesis changes one decision and compares its arms at matched parameter counts.

### Route A - geometry within one moment

**A1 - Level 2 wire tokens.**
Add tokens for the tip and for points at fixed arc length along the wire (stEVE style), each with tangent and curvature, alongside the patch tokens.
Pick the tip as the end that grew between frames in the direction of the depth change; that targets the 11/30 wrong-end errors.
Prediction: helps only if tip error falls below about a patch width.

**A2 - Reference frame.**
Compare absolute image coordinates (current), a tip-centric frame as in HiVT, and query-centric relative poses as in QCNet.
The double-angle alignment channel is already rotation invariant; positions and bearings are not.
Test by scoring rotated and flipped copies of each case.

**A3 - How geometry enters attention.**
Compare the learned distance bias (current) with 2D RoPE, and with GTA-style SE(2) attention that uses each patch's orientation as its pose.

**A4 - Topology source.**
Compare the along-vessel distance from soft vesselness (current) with a graph from a binary mask (technique 9 thresholded, or nnU-Net) and Graphormer-style hop counts.
Prediction: the soft version is more robust while no binary mask is validated.

**A5 - Grounding resolution.**
Compare pooled native-resolution channels (current) with DINOv2 at a 1036 px input (74 × 74 grid), LoftUp upsampled features, and a native-resolution crop around the wire.

**A6 - Goal conditioning.**
Compare the goal field as a per-patch channel (current) with route-conditioned readout queries as in MTR: one query per branch leaving the next junction, with the action read from the goal branch's query.
Prediction: helps RETRACT cases where the wire entered the wrong branch.

**A7 - Reliability.**
Compare no reliability input, the `ignored` and `wire_found` channels (current), and an additive `log c` attention bias from detector confidence.
Test by corrupting wire maps at increasing rates.

**A8 - Roadmap source.**
Compare the seven-frame maximum (current), the single most-dyed frame at or before decision time (technique 10), and the goal frame alone.

### Route B - time

Earlier GRU and temporal-attention heads consumed one whole-image DINOv2 summary per frame, and none beat the static latest-plus-goal head.
These hypotheses ask whether time helps once it tracks local geometry.

**T1 - What evolves.**
Global summary per frame, against per-patch geometry over time (current), against Level 2 wire tokens over time.
G7 against G6 is the first measurement.

**T2 - Explicit change.**
Absolute per-frame states, against explicit per-interval changes (`wire_change`, series deltas), against both (current).

**T3 - Correspondence.**
Same-patch temporal attention follows anatomy (current).
Compare with tracks along the wire by arc length from the tip, and with CoTracker3 or DINO-Tracker tracks.

**T4 - Space-time structure.**
Divided spatial-then-temporal attention (current), against joint attention and a factorized per-frame encoder.

**T5 - Time encoding.**
Frame embedding (current), against Δt features, continuous Time2Vec embeddings, and an ALiBi-style bias that decays with |Δt|.
The frame-shuffle control is the test.

**T6 - Depth as past actions and the copycat problem.**
The depth record is the operator's past action sequence, and a model can learn to copy the last direction, which fails on reversals.
Compare depth in the series (current), depth dropped at random during training, and upweighting cases whose label opposes the recent depth direction.
Report reversal and non-reversal recall separately.

**T7 - Context length.**
Goal plus latest (G7), latest three, and all six frames.

### Route C - proven external components

All training and inference on project data stays on Perlmutter, and external weights and datasets need license checks before use.

| Component | Current | Candidates | Feeds |
|---|---|---|---|
| Wire mask | Techniques 7-8 | nnU-Net 2D with clDice, trained on corrected pseudo-labels or CathAction | A1, A7 |
| Vessel map | Technique 9 maximum | nnU-Net on the 60 reviewed maps, VasoMIM fine-tune, DeNVeR on dye sequences | A4, A8 |
| Wire tracks | Same patch over time | SAM 2 or MedSAM2 propagation, CoTracker3, DINO-Tracker, fluoroscopy tip trackers | A1, T3 |
| Wire shape | None | B-spline fit to the polyline, SplineFormer | A1 |
| Image features | DINOv2-S/14, frozen, 518 px | DINOv2 with registers, RAD-DINO, larger DINOv2, LoftUp | A5 |
| Adaptation | Frozen | LoRA on the last blocks, ViT-Adapter | A5 |
| Transformer | Custom | Downsized QCNet, HiVT or Wayformer encoder | A2, A3, T4 |

Better wire and vessel maps feed the same descriptor unchanged, so each Route C front end can be evaluated by re-running extraction and the arms above.

### Cross-route

**C1 - Order of space and time.**
Spatial then temporal (current), temporal then spatial, and alternating blocks with a relative space-time bias.

**C2 - Fusion and capacity.**
Early fusion of DINOv2 and geometry into one token (current), late fusion at the head, and a bottleneck of 8-16 latent queries as in Perceiver or Wayformer.

## Risks

- **Clutter in route progress.** A recurring dark structure near the goal that is not the wire would freeze `route_progress_px`.
  Check the distribution of `wire_found` and of route progress per label before trusting G0.
- **Roadmap gaps.** Undyed episodes have weak vesselness, so the goal field degrades toward straight-line distance.
  The G5 against G6 comparison partly measures this.
- **Selection bias.** Tokens are chosen by the same filters the geometry uses, so the visual arm G2 is DINOv2 at geometry-chosen positions, not a geometry-free baseline.
  The earlier full-image baselines remain the geometry-free reference.
- **Small validation set.** 80 cases give a balanced-accuracy standard error of about 0.055; only differences beyond that across seeds and splits count.

## References

**Geometric attention and positional encoding**

- [GeoTransformer (arXiv 2202.06688)](https://arxiv.org/abs/2202.06688) - pairwise distance and angle embeddings inside self-attention. A3.
- [GTA: A Geometry-Aware Attention Mechanism for Multi-View Transformers (arXiv 2310.10375)](https://arxiv.org/abs/2310.10375) - relative geometric transformations inside attention. A3.
- [Rotary Position Embedding for Vision Transformer (arXiv 2403.13298)](https://arxiv.org/abs/2403.13298) - 2D RoPE for ViTs. A3.
- [Graphormer (arXiv 2106.05234)](https://arxiv.org/abs/2106.05234) - graph distance as attention bias. A4.

**Vectorized scene transformers from motion forecasting**

- [VectorNet (arXiv 2005.04259)](https://arxiv.org/abs/2005.04259) - polyline subgraphs and a global interaction graph. A1.
- [HiVT (CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_HiVT_Hierarchical_Vector_Transformer_for_Multi-Agent_Motion_Prediction_CVPR_2022_paper.html) - agent-centric local frames. A2.
- [QCNet, Query-Centric Trajectory Prediction (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhou_Query-Centric_Trajectory_Prediction_CVPR_2023_paper.pdf) - relative space-time encoding. A2, T4, C1.
- [Wayformer (arXiv 2207.05844)](https://arxiv.org/abs/2207.05844) - fusion strategies and latent queries. C2.
- [MTR, Motion Transformer (arXiv 2209.13508)](https://arxiv.org/abs/2209.13508) - intention queries. A6.

**Video and space-time attention**

- [TimeSformer (arXiv 2102.05095)](https://arxiv.org/abs/2102.05095) - divided space-time attention. T4.
- [ViViT (arXiv 2103.15691)](https://arxiv.org/abs/2103.15691) - factorized encoders. T4.

**Tracking and time**

- [CoTracker3 (arXiv 2410.11831)](https://arxiv.org/abs/2410.11831) - point tracking. T3.
- [DINO-Tracker (arXiv 2403.14548)](https://arxiv.org/abs/2403.14548) - tracking on refined DINOv2 features. T3.
- [Time2Vec (arXiv 1907.05321)](https://arxiv.org/abs/1907.05321) - continuous time embedding. T5.
- [ALiBi (arXiv 2108.12409)](https://arxiv.org/abs/2108.12409) - distance-proportional attention bias. T5.

**Actions in sequence models**

- [Wen et al., Fighting Copycat Agents in Behavioral Cloning from Observation Histories (arXiv 2010.14876)](https://arxiv.org/abs/2010.14876) - copying the previous action. T6.
- [Wen et al., Keyframe-Focused Visual Imitation Learning (arXiv 2106.06452)](https://arxiv.org/abs/2106.06452) - upweighting action changepoints. T6.

**Vessel and wire extraction**

- [Frangi et al., Multiscale vessel enhancement filtering (MICCAI 1998)](https://doi.org/10.1007/BFb0056195) - the technique 9 filter.
- [nnU-Net Revisited (arXiv 2404.09556)](https://arxiv.org/abs/2404.09556) - residual-encoder presets. Route C.
- [clDice (arXiv 2003.07311)](https://arxiv.org/abs/2003.07311) - topology-preserving loss. Route C.
- [VasoMIM (arXiv 2508.10794)](https://arxiv.org/abs/2508.10794) - X-ray angiogram pretraining. Route C.
- [DeNVeR (arXiv 2406.01591)](https://arxiv.org/abs/2406.01591) - unsupervised vessel segmentation in angiography video. Route C.
- [SAM 2 (arXiv 2408.00714)](https://arxiv.org/abs/2408.00714) and [MedSAM2 (arXiv 2504.03600)](https://arxiv.org/abs/2504.03600) - promptable video segmentation. Route C.
- [CathAction (arXiv 2408.13126)](https://arxiv.org/abs/2408.13126) - catheter and guidewire masks; license unchecked. Route C.
- [SplineFormer (arXiv 2501.04515)](https://arxiv.org/abs/2501.04515) - the guidewire as B-spline parameters. A1.
- [Karstensen et al., stEVE benchmark environments (arXiv 2410.01956)](https://arxiv.org/abs/2410.01956) - wire state as points at fixed spacing from the tip. A1.
- [A 2D Image Feedback-Based Autonomous Endovascular Navigation Method (arXiv 2610.21481)](https://arxiv.org/pdf/2610.21481) - tip progress and deviation along a centerline graph. A6.

**Backbones**

- [DINOv2 (arXiv 2304.07193)](https://arxiv.org/abs/2304.07193) - the frozen backbone.
- [Vision Transformers Need Registers (arXiv 2309.16588)](https://arxiv.org/abs/2309.16588) - cleaner dense features. A5.
- [RAD-DINO (arXiv 2401.10815)](https://arxiv.org/abs/2401.10815) - DINOv2 continued on chest X-rays. A5.
- [LoftUp (arXiv 2504.14032)](https://arxiv.org/abs/2504.14032) - feature upsampling for DINOv2. A5.
- [LoRA (arXiv 2106.09685)](https://arxiv.org/abs/2106.09685) - low-rank adaptation. Route C.

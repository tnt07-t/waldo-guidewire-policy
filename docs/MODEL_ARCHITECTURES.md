# Waldo model architectures and results

See [model components](MODEL_COMPONENTS.md) for tip detection, vessel routes, missing measurements and ADVANCE error checks.

## What vessel geometry means

A **vessel map** is a 2D image of where the X-ray filter sees tube-like structures. A bright value means the filter sees stronger evidence for a vessel. **Wire detection** separately estimates where the guidewire and its tip are. The goal is a marked point in the reference image.

**Vessel geometry** describes how those three things line up. For example, the code estimates a route from the tip toward the goal along bright vessel pixels. It can measure how long that route is, how its starting direction compares with the wire's direction, and how the wire-to-goal distance changes over the six frames. These are estimates from 2D images. An incorrect tip or a bright false branch can give the wrong route.

```text
X-rays → Frangi filter → vessel map ─────────────┐
X-rays → wire detector → wire and estimated tip ├→ route and geometry
Reference image        → goal point ────────────┘
```

The **ResNet + geometry** model receives a list of numbers derived from the maps. The **geometry transformer** receives measurements at individual image patches, plus distances along the vessel map. Tran's fixed-tip layered map is available in the review gallery. Its effect on steering accuracy is unmeasured. [Geometry reference](grp2/GEOMETRY_TRANSFORMER.md#geometry-quantities) · [Fixed-tip map comparison](https://github.com/tnt07-t/waldo-guidewire-policy/blob/3fcf156/docs/DATASET.md#compare-vessel-maps-at-a-fixed-tip)

## Data and metrics

Waldo `shorthorizon2` cases have a separate marked goal reference, six chronological X-rays (`f1` to `f6`), six depth values, six time offsets, and the observed operator action as the label. Split 0 has **267 training, 80 development validation, and 69 reserved test cases**. Split 1 has **271 training and 73 validation cases**. Later split sizes are listed with the vote below. Validation episodes can overlap across splits.

**Balanced accuracy (BA)** averages RETRACT and ADVANCE recall. **Overall accuracy** counts all correct predictions. Always predicting ADVANCE gives about 62% overall accuracy and 50% BA in the supplied reference. All steering results below are development validation. Latency is per decision where measured. The tables specify where the timer starts and what it includes. [Evaluation protocol](EVALUATION.md) · [Benchmark history](BENCHMARK_PROGRESS.md)

## Heuristic wire crop + ResNet-18 + geometry MLP

Suhani built this pipeline on `suhani/endtoend` at `88e5775`. Andrew's cached rerun is documented on `andrew/vessel-enhancement` at `07928dc`. The shared crop helper is called `DINOv2Preprocessor`. **A frozen ImageNet ResNet-18 supplies the image embeddings.**

```text
Six full history frames → recurring thin wire pieces → wire crop location
Marked goal + f6 → shared 512 px crop → resize to 518 × 518 RGB
                 → same frozen ResNet-18 → 512 values each ─────┐
Full frames → wire masks + standard Frangi → 26 geometry values ─┤
Depth and time → 12 values ─────────────────────────────────────┘
  → concatenate 1,062 values
  → Linear(64) → ReLU → Dropout(0.1) → Linear(2)
  → RETRACT / ADVANCE scores
```

The classifier's two linear layers learn. The ResNet weights stay frozen. The six frames are examined at full view for geometry. Only the cropped goal and `f6` go through ResNet. The 26 geometry values combine current tip, centroid, wire support and route alignment with changes in route length and wire-to-goal distance over time. Training can reuse cached embeddings and geometry. [Feature construction and head](https://github.com/tnt07-t/waldo-guidewire-policy/blob/07928dc/guidewire/pipeline/features.py) · [Classifier implementation](https://github.com/tnt07-t/waldo-guidewire-policy/blob/07928dc/guidewire/pipeline/evaluate.py#L66)

| Run, three seeds | Mean BA | Mean accuracy | RETRACT / ADVANCE recall | Median / p95 |
|---|---:|---:|---:|---:|
| Suhani, split 0 | 70.16% | 68.33% | 82.35% / 57.97% | 5.58 / 5.60 s |
| Suhani replication, split 1 | 59.59% | 58.90% | 69.61% / 49.57% | 6.38 / 6.55 s |
| Andrew cached rerun, split 0 | **72.36%** | **70.42%** | 85.29% / 59.42% | 4.692 / 4.737 s |

Andrew's seed BAs were **73.08%, 70.91%, and 73.08%**. The mean rose 2.20 points versus Suhani's split‑0 run, with higher scores for seeds 1 and 2. Andrew trained on cached features. The exact feature-cache provenance is unresolved, and the scores do not isolate an effect of his new vessel filter.

Those three timers include processing one decoded case five times with a newly initialized head. Andrew's single-pass code at `77d381b` shares cleanup and wire extraction across crop and geometry, and skips unused patch calculations. It took **6.6 → 2.1 s** on one synthetic laptop CPU case. Perlmutter timing of the single-pass code remains open. [Andrew's benchmark](https://github.com/tnt07-t/waldo-guidewire-policy/blob/07928dc/docs/grp1/DETECTOR_PIPELINE.md) · [Split‑1 replication](BENCHMARK_PROGRESS.md#integrated-vote-and-accuracy-checks)

An earlier split‑0 wire-crop experiment added four numbers: wire-to-goal distance in the latest frame, the reduction in that distance, and two missingness flags. Its three-seed mean BA rose **65.13% → 69.01%**. The exact head configuration and matched latency are unresolved. Andrew's earlier preprocessing snapshot reported **56.8 / 66.1 / 65.2 / 59.1%** for full view, wire crop, crop + filling, and crop + wire enhancement. Metric headers and settings for that snapshot remain unverified. [Preprocessing results](BENCHMARK_PROGRESS.md#steering-experiments)

### Four-frame and encoder comparison

Tran's experiment asks whether a shorter history or removing the image encoder reduces decision time while preserving balanced accuracy and improving ADVANCE recall. The split-0 reference is the freshly fitted six-frame ResNet model. Andrew's cached result is historical context.

| Model | Frames | Image features | Geometry | Depth and time | First layer |
|---|---|---:|---:|---:|---|
| A · ResNet-18 | f1–f6 | 1,024 | 26 | 12 | 1,062 → 64 |
| B · ResNet-18 | f3–f6 | 1,024 | 26 | 8 | 1,058 → 64 |
| C · Numeric | f1–f6 | 0 | 26 | 12 | 38 → 64 |
| D · Numeric | f3–f6 | 0 | 26 | 8 | 34 → 64 |

Compare A with B and C with D for the history effect. Compare A with C and B with D for the image features. The shorter window applies throughout decoding, wire detection, vessel mapping and motion summaries. Both numeric models still use X-rays, the unmarked reference and target coordinates to extract geometry. They skip the marked-goal and latest-image embeddings. All four keep the same hidden width, dropout and two output scores.

**December 14 results.** Both recovered runs used the crop features saved for each history length. Accuracy and recall are means over seeds 0–2. A reproduced the earlier Suhani baseline's accuracy and recall on both splits. Andrew's cached split 0 result remains a separate comparison.

**Split 0** used 267 training cases and 80 validation cases (46 ADVANCE, 34 RETRACT).

| Model | Accuracy | Balanced accuracy | ADVANCE recall | RETRACT recall | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A · 6 frames + ResNet-18 | 68.33% | **70.16%** | 57.97% | **82.35%** | 5,348.5 | 5,841.8 |
| B · 4 frames + ResNet-18 | 67.50% | 68.41% | 62.32% | 74.51% | 4,547.0 | 4,942.5 |
| C · 6 frames, numeric | **68.75%** | 68.22% | **71.74%** | 64.71% | 4,549.8 | 4,851.6 |
| D · 4 frames, numeric | 67.50% | 67.77% | 65.94% | 69.61% | **3,978.2** | **4,242.3** |

**Split 1** used 271 training cases and 73 validation cases (39 ADVANCE, 34 RETRACT).

| Model | Accuracy | Balanced accuracy | ADVANCE recall | RETRACT recall | Median (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A · 6 frames + ResNet-18 | 58.90% | 59.59% | 49.57% | 69.61% | 5,103.7 | 5,937.8 |
| B · 4 frames + ResNet-18 | 56.62% | 58.40% | 32.48% | **84.31%** | 4,383.2 | 4,944.8 |
| C · 6 frames, numeric | **68.49%** | **69.19%** | 58.97% | 79.41% | 4,411.2 | 4,992.1 |
| D · 4 frames, numeric | 65.75% | 66.13% | **60.68%** | 71.57% | **3,882.1** | **4,238.2** |

Each timer used the selected trained seed, two warmups and 16 validation cases. Timing covers one decision from decoded images through classification. All four models matched their cached predictions on every timed case in both splits. The small sample limits p95 comparisons. Earlier baseline timings used a different protocol.

**Two-split comparison.** Each validation split receives equal weight. The last column averages the two medians. The splits can share episodes, so these results give an initial ranking with limited evidence about generalization.

| Model | Accuracy | Balanced accuracy | ADVANCE recall | RETRACT recall | Mean of medians (s) |
|---|---:|---:|---:|---:|---:|
| A · 6 frames + ResNet-18 | 63.62% | 64.88% | 53.77% | 75.98% | 5.23 |
| B · 4 frames + ResNet-18 | 62.06% | 63.41% | 47.40% | **79.41%** | 4.47 |
| C · 6 frames, numeric | **68.62%** | **68.71%** | **65.36%** | 72.06% | 4.48 |
| D · 4 frames, numeric | 66.63% | 66.95% | 63.31% | 70.59% | **3.93** |

**Accuracy and latency.** C led on mean balanced accuracy. D was fastest on both splits, saving about 0.55 s per decision relative to C at a cost of 1.76 points of mean balanced accuracy. Six frames outscored four on balanced accuracy in all four matched comparisons.

**ADVANCE errors.** Removing the image embeddings improved ADVANCE recall in both splits at both history lengths. On split 0, C gained 13.77 points of ADVANCE recall over A but lost 17.65 points of RETRACT recall. On split 1, C gained 9.40 and 9.80 points respectively. For C, ADVANCE led by 7.03 points on split 0 and trailed by 20.44 on split 1. Check how often all seeds missed the same cases and how many misses were near the threshold before changing the loss or encoder.

See [run and latency protocol](grp1/DETECTOR_PIPELINE.md#paired-architecture-experiments-on-trans-branch) and [experiment status](grp2/PROGRESS.md#crop-history-and-encoder-comparison--december-14-2026).

## Wire-vessel geometry transformer and three-seed vote

```text
Unmarked goal + six full history frames → cleanup → wire response + vessel map
                               → select 128 patches at shared positions
                               → 16 geometry measurements per patch
                                  + distances along vessels
                               → spatial attention within each frame
                               → temporal attention at each patch position
                               → pool latest-frame tokens ─────┐
Depth/time or full route series → small MLP ──────────────────┤
  → two-layer action classifier per seed
  → majority vote across three trained seeds, when voting
```

The full model puts route and wire summaries into the series MLP. The simpler model keeps depth and time there and retains the spatial wire and vessel measurements. Both geometry-only versions run without DINOv2 embeddings. A continuous wire response stores the strength of each pixel's evidence. A binary mask stores only whether the pixel belongs to the chosen segment. [Transformer architecture](grp2/GEOMETRY_TRANSFORMER.md#architecture-wire-vessel-transformer) · [Integrated vote code](../guidewire/pipeline/geometry_vote.py)

### Original wire features

| Split (validation cases) | Full mean BA | Simpler mean BA | Full vote BA | Simpler vote BA |
|---|---:|---:|---:|---:|
| 0 (80) | 63.60% | 65.84% | Unreported | Unreported |
| 1 (73) | 64.22% | 61.09% | 65.87% | 69.16% |
| 2 (75) | 59.58% | 62.68% | 61.73% | 63.19% |
| 3 (72) | 60.45% | 67.56% | 62.59% | 66.43% |
| 4 (52) | 65.48% | 66.77% | 64.29% | 67.86% |

Across splits 1–4 the vote averaged **63.62% full / 66.66% simpler BA**. Cached CPU classification took **6.3 ms for one head or 19.0 ms for three**. That timing starts after feature extraction. Suhani's split‑0 variant supplied heuristic binary wire masks and scored **64.56% full / 68.61% simpler mean BA**. Her crop-model timer did not cover the transformers. [Original-wire comparison](BENCHMARK_PROGRESS.md#geometry-comparison-on-the-original-wire-features) · [Timing and detector variants](BENCHMARK_PROGRESS.md#wire-crop-and-latency-checks)

### Integrated vote on `main`

| Split 1 wire input (73 cases) | BA | Overall accuracy | Decoded frame to decision, median / p95 |
|---|---:|---:|---:|
| Strongest segment, binary wire response | 56.49% | 57.53% | 1.52 / 1.88 s |
| Strongest segment + continuous wire response | **70.63%** | **71.23%** | 1.47 / 1.78 s |
| All recurring segments + continuous wire response | 66.03% | 67.12% | 1.36 / 1.64 s |

Restoring the continuous response while keeping the strongest segment recovered **10 decisions** and **14.14 BA points** on the same cases. Those timers cover detection, geometry, and three trained heads on 16 cases. For strongest + continuous, the heads alone took **4.66 ms** median. The CLI flag `--wire-input strongest-soft` selects that version. The CLI defaults to `strongest-binary`. [Controlled comparison](BENCHMARK_PROGRESS.md#integrated-vote-and-accuracy-checks)

| Strongest + continuous | BA | Overall accuracy | Decoded to decision, median / p95 | File to decision, median / p95 |
|---|---:|---:|---:|---:|
| Split 2 (75) | 63.19% | 62.67% | 1.456 / 1.670 s | 2.765 / 3.185 s |
| Split 3 (72) | 63.87% | 63.89% | 1.541 / 1.812 s | 2.400 / 2.651 s |
| Split 4 (52) | 69.35% | 69.23% | 1.543 / 1.731 s | 2.373 / 2.537 s |

Across splits 1–4 the strongest + continuous vote averaged **66.76% BA**, close to the original simpler vote's **66.66% BA**. File timings include reading and PNG decoding. [Cross-split results](BENCHMARK_PROGRESS.md#full-graded-wire-pipeline-on-splits-24)

### Geometry probes and DINOv2 hybrid

```text
Route and wire summary numbers → logistic regression or small MLP
Selected X-ray patches → frozen DINOv2 embeddings → transformer
Hybrid → add patch geometry and along-vessel attention bias
```

Split‑0 BA was **58.44%** for the series probe, **61.45%** for the series-only MLP, **62.25%** for the visual DINOv2 patch control, and **63.38%** for the vessel-biased hybrid. Per-arm decision latency is unreported. [Probe and hybrid results](BENCHMARK_PROGRESS.md#geometry-comparison-on-the-original-wire-features) · [Model variants](grp2/GEOMETRY_TRANSFORMER.md#arms)

## Frozen DINOv2 GRU, static MLP, and spatial grid

Tran's runs use DINOv2 Small/14 at 518 × 518. The frozen backbone returns either a 384-value image summary or a 37 × 37 array of patch features. The six original temporal and static trials used split 0, seed 0. The screened crop used 229 training cases and retained all 80 validation cases.

```text
Late-goal GRU: six [image384 + depth/time2] steps → GRU(64)
               → append goal384 → MLP(448 → 64 → 2)
Early-goal GRU: also append goal384 at each GRU step
Static MLP:    f6 summary384 + goal summary384 + depth/time12
               → MLP(780 → 64 → 2)
Spatial grid:  f6 and goal patch grids → pool each to 4 × 4
               → project each cell 384 → 16
               → flatten both, add depth/time → MLP(524 → 64 → 2)
Last-block adaptation: static MLP with DINOv2's final block also trainable
```

| Run | Validation BA | Overall accuracy | Per-decision latency |
|---|---:|---:|---|
| Late-goal GRU, Adam | 59.21% | 57.50% | Unmeasured |
| Same GRU, AdamW with weight decay | 57.48% | 61.25% | Unmeasured |
| Early-goal GRU | 60.87% | 62.50% | Unmeasured |
| Summary-static, marked full frames | **61.13%** | 65.00% | Unmeasured |
| Spatial grid | 59.65% | 63.75% | Unmeasured |
| Last-block adaptation | 57.03% | 62.50% | Unmeasured |
| Summary-static, raw 512 px crop, unmarked goal | ~61.1% | 66.3% | Unmeasured |
| Summary-static, screened logo-free crop | 60.10% | 62.50% | Unmeasured |

The adaptation attempt timed out after eight saved epochs. Its best saved result was epoch 3. The raw crop comparison also changed goal-marker visibility. A separate two-image DINOv2 component benchmark measured **46.83 / 46.96 ms median / p95** for preparation plus encoding, with no classifier or disk I/O. [Architectures and training settings](grp2/GRU_TRIAL.md#implemented-comparison-protocol) · [Checkpoint metrics](../tran/selected_metrics.csv) · [Crop comparison](grp2/PROGRESS.md#current-poster-comparison--december-6) · [Encoder timing](EVALUATION.md)

## Frozen ResNet-18 static, mean-history, and temporal attention

```text
Goal and selected full-view X-rays → 518 × 518 → frozen ResNet-18
Latest MLP: f6 embedding + goal embedding + depth/time → MLP
Mean MLP:   mean of six embeddings + goal embedding + depth/time → MLP
Attention: each history embedding + aligned depth/time → project to 64
           → add position → one four-head temporal attention layer
           → last-position summary + goal embedding → MLP
```

| Split‑0 model | BA | Median, decoded inputs to decision |
|---|---:|---:|
| Latest MLP | 59.7% | 33.07 ms |
| Mean-history MLP | 60.1% | 131.17 ms |
| Temporal attention | 50.0% | 132.24 ms |
| Goal + metadata MLP | 56.1% | Unreported |
| Latest + goal MLP, standardized features and LeakyReLU | 58.8% | Unreported |

The A100 timing repeats one case. Latest encodes two images and the history models encode seven, with no reuse of prior frame embeddings. The attention checkpoint predicted RETRACT for every validation case. A separate Group 1 CNN–GRU implementation projects each 512-value ResNet embedding to 64, adds aligned depth/time to the history inputs to a GRU, then merges the final 64-value history state with the projected goal for a `128 → 64 → 2` head. Its architecture is documented, and a comparable validation score and decision latency were not identified in the benchmark records. [CNN heads and timings](grp2/ATTENTION_EXPERIMENTS.md#completed-development-results) · [CNN–GRU implementation](grp1/ARCHITECTURE.md#what-the-code-does-today)

## Early linear probes

```text
Full-view images → frozen ResNet-18 or DINOv2 → fixed vectors
Selected image vectors and/or depth/time → fitted logistic regression
```

Split‑0 BA was **54.7%** for metadata only, **60.9%** for DINOv2 goal only, **57.0%** for DINOv2 latest + goal, and **54.7%** for ResNet latest + goal. The same-case two-image preparation and encoding medians / p95 were **46.83 / 46.96 ms** for DINOv2 and **33.87 / 34.24 ms** for ResNet. These are component times. [Full probe and timing tables](EVALUATION.md)

## nnU-Net wire segmentation pilot

```text
Latest grayscale X-ray + black top-hat wire-response image
  → 2D nnU-Net → pixelwise wire mask
  → optional detector input to the crop + geometry classifier
```

Suhani's Dataset 503 fold‑0 pilot measured **0.810 mean Dice** for mask overlap and **0.972 mean clDice** for centerline overlap on six validation images. These are segmentation scores. A matched out-of-fold-mask steering run and decision latency are unmeasured. The heuristic steering results above use the rule-based detector. [nnU-Net pilot and data](grp1/NNUNET_WIRE_PILOT.md)

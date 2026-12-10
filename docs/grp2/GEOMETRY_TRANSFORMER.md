# Geometry-aware DINOv2 transformer - architecture hypotheses

Status: proposal.
Nothing on this page has been implemented or run.

## Objective

Build a transformer that combines frozen DINOv2 image features with an explicit geometric description of the scene (guidewire, vessel centerlines, goal) and its change over the history window, and predicts ADVANCE or RETRACT.

The hypotheses follow three routes.

- **Route A, geometry:** what the model should see and relate within one moment.
- **Route B, temporal:** how the model should use the six history frames and the depth/time record.
- **Route C, existing state of the art:** which proven models (nnU-Net, segmentation and tracking foundation models, domain-pretrained DINOv2 variants, motion-forecasting architectures) can supply the geometry, tracks, features or architecture that Routes A and B need, instead of building each piece from scratch.

A short cross-route section covers how the routes are combined.
Each hypothesis isolates one architectural decision.

The task maps closely onto vectorized motion-forecasting transformers from autonomous driving.
The wire tip plays the role of the agent, vessel centerlines play the role of map lanes, and the goal plays the role of the destination.

## Shared base

Unless a hypothesis changes it, every variant uses the same components.

- **Image features.** Frozen DINOv2-S/14 patch features from the full view (37 × 37) and a native-resolution crop around the tip, for each frame used.
- **Geometric entities.** From the existing preprocessing: the wire as a polyline (tip plus points at fixed distances along the wire), vessel centerline segments with junctions, and the goal point.
  Each entity has a 2D pose (position and tangent angle) and a confidence value.
- **Metadata.** Relative depth and time for each history frame.
- **Transformer.** 2-4 layers, width 64-128, an action readout query and a binary head, with at most about 100k trainable parameters.

Each hypothesis changes one component and compares its arms at matched parameter counts.

## Route A - Geometry

These hypotheses use the latest frame only, so temporal design does not confound them.

### A1 - Token representation: patches, polylines, or both

**Claim.**
Describing the wire and vessels as polyline tokens gives the transformer thin-structure geometry that 14-pixel patches blur, with far fewer tokens.

**Arms.**
- (a) Patch tokens only: selected or pooled DINOv2 patches with positional encoding.
- (b) Polyline tokens only: geometry with no image features.
- (c) Hybrid: polyline tokens that also carry DINOv2 features sampled along each segment.

**Design.**
Encode each polyline with a VectorNet-style subgraph (a per-vector MLP followed by max-pooling within the polyline), giving one token per vessel segment or wire section.
Alternatively, represent the wire by B-spline control points as in SplineFormer.

**Prediction.**
(c) beats both (a) and (b).
If (b) matches (c), image features add nothing beyond the geometry.

### A2 - Reference frame: global, tip-centric, or query-centric

**Claim.**
Encoding the scene relative to the tip, or relative to each token's own local frame, makes the model invariant to where and at what angle the scene appears.
This invariance matters when there are only a few hundred training cases.

**Arms.**
- (a) Global image coordinates.
- (b) Tip-centric frame, as in HiVT: translate and rotate every coordinate so the tip is at the origin and the distal wire points along +y.
  Rotate the tip crop the same way.
  The vessel angle relative to the wire becomes a plain coordinate.
- (c) Query-centric frame, as in QCNet: each token is encoded in its own local frame, and pairwise relative pose (distance, relative bearing, relative heading) is supplied to attention.

**Prediction.**
(b) and (c) beat (a).
(c) is at least as good as (b) when the tip estimate is noisy, because no single frame depends on the tip tangent.

**Test.**
Score rotated and flipped copies of each case.
Invariant arms should give stable predictions.

### A3 - How geometry enters attention

**Claim.**
Putting relative geometry into the attention score lets each head attend by spatial relation, such as "ahead along the wire", "same branch" or "near a junction".
That is more than adding coordinates to token features.

**Arms.**
- (a) Absolute Fourier positional encoding added to tokens.
- (b) 2D rotary position embedding (RoPE) on queries and keys.
- (c) Learned relative-pose bias: `score_ij = q_i·k_j / √d + g_h(r_ij)`, where `r_ij` holds distance and the cosine and sine of relative bearing and relative heading (GeoTransformer, QCNet).
- (d) GTA-style SE(2) attention: transform queries, keys and values by the relative pose between tokens, so attention is exactly invariant to rotation and translation without extra learned parameters.

**Prediction.**
(c) and (d) beat (a).
(d) matches (c) with fewer parameters.
Unlike position-only RoPE, (c) and (d) use each token's orientation, which the wire and vessel tangents supply.

### A4 - Topology-aware attention

**Claim.**
Vessel connectivity, not image distance, should decide which tokens interact.
A wire in one branch should not be treated as close to a goal in a parallel branch that only looks nearby in the projection.

**Arms.**
- (a) Fully connected attention.
- (b) Graphormer-style spatial encoding: an attention bias from distance along the vessels and path attributes (junction count, cumulative turning).
- (c) Hierarchical masking: early layers attend only within a few graph hops, later layers attend globally (the local-then-global pattern of VectorNet and HiVT).

**Design.**
Keep ambiguous 2D crossings as soft edges weighted by confidence instead of forcing a single graph.

**Prediction.**
(b) helps most near junctions and when the goal lies in a nearby but disconnected branch.

### A5 - Grounding geometric tokens in DINOv2 features

**Claim.**
How each geometric token reads image evidence matters more than how many patches are kept.

**Arms.**
- (a) Bilinear sampling of patch features at each token's position.
- (b) Anchored cross-attention: each token acts as a query positioned at its anchor and attends to nearby patches with relative positions (DAB-DETR anchors, Deformable DETR reference points).
- (c) Deformable sampling: learn a few offsets around each anchor.
- (d) Multi-scale: full-view and tip-crop patches together, with scale embeddings.
- (e) Higher-resolution features: a 1036-pixel input (74 × 74 grid) or LoftUp upsampled features.

**Prediction.**
(b) beats (a) when tip localization error spans a few patches.
(c) helps only if (b) already helps.
(d) or (e) matter most for the tip and distal wire.

### A6 - Goal and route conditioning

**Claim.**
The goal should shape what the model looks for, not just be one more input token.

**Arms.**
- (a) A goal token in the token set.
- (b) Goal-relative encoding: each token's pose relative to the goal enters attention, together with its distance to the goal along the vessels.
- (c) Route-conditioned queries, as in MTR's intention queries: readout queries are initialized from the candidate branches at the next junction, and each judges whether the wire is progressing along its branch.
  The action head reads the query for the goal's branch.
- (d) Cross-attention from current-scene tokens to reference-image tokens around the goal, in shared coordinates.

**Prediction.**
(c) helps most on RETRACT cases where the wire has entered the wrong branch.

### A7 - Reliability-aware attention

**Claim.**
Geometric tokens come from imperfect estimators, so the transformer should down-weight uncertain tokens instead of trusting them fully.

**Arms.**
- (a) No confidence input.
- (b) Confidence as a token feature.
- (c) Confidence as an additive bias on attention to that key, `+ log c_j`.
- (d) Missing tokens masked and replaced with a learned "missing" token, plus token dropout during training.

**Prediction.**
(c) and (d) degrade gracefully as tip-position error grows.

**Test.**
Perturb tip and vessel estimates at the measured detector error and at larger errors.

## Route B - Temporal

Earlier GRU and temporal-attention heads in this project consumed one whole-image DINOv2 summary per frame, and none clearly beat the static latest-plus-goal head.
The latest-frame summary alone scored below chance in the frozen probe.
These hypotheses ask whether temporal modelling works once it tracks local, geometric state instead of global summaries, and once the depth record is treated as the operator's past actions.

### T1 - The unit that evolves over time

**Claim.**
Temporal models failed because they tracked whole-image summaries.
Tracking tip-local appearance and geometric state gives the temporal model a signal to follow.

**Arms.**
- (a) One global DINOv2 class token per frame, which reproduces the earlier GRU and attention inputs.
- (b) Tip-local appearance: DINOv2 patch features sampled around the tip in each frame.
- (c) Geometric state per frame: tip pose, distal curvature, route progress and branch membership.
- (d) Both (b) and (c).

**Prediction.**
(c) and (d) beat (a).
If every arm matches the latest-frame-only model, six frames over a few seconds carry little extra information, and Route B should stop here.

### T2 - Explicit versus implicit motion

**Claim.**
With 416 labeled cases, giving the model explicit changes beats asking attention to infer them from absolute per-frame states.

**Arms.**
- (a) Absolute per-frame states only.
- (b) Per-interval changes: Δpose, Δroute progress and Δdepth, each divided by Δt.
- (c) Both (a) and (b).
- (d) Feature-space motion tokens: differences of DINOv2 patch features around the tip between consecutive frames.
- (e) Pixel-space motion: consecutive tip crops differenced, then encoded by DINOv2.

**Prediction.**
(b) or (c) performs best.
(d) is the cheapest alternative that needs no tracking.

### T3 - Correspondence across frames

**Claim.**
Temporal attention works best along physical correspondences, meaning the same point on the wire or the same place on a vessel, not the same pixel location.

**Arms.**
- (a) Same grid position: patch tokens attend over time at a fixed location (TimeSformer divided attention).
- (b) Trajectory attention (Motionformer): attention follows implicitly learned motion paths.
- (c) Explicit wire tracks: wire points indexed by distance from the tip, or tracked with CoTracker3 or DINO-Tracker, with temporal attention along each track.
- (d) Vessel-anchored tokens: tokens fixed at vessel locations attend over time, so the model sees the wire arrive at or leave a branch.

**Prediction.**
(c) beats (a) because the wire slides along the vessel rather than staying at one pixel.
(d) is strongest for detecting entry into the wrong branch.

### T4 - Space-time attention structure

**Claim.**
Splitting spatial and temporal attention is more sample-efficient than joint attention, and relative spacetime encoding makes motion a direct query-key relation.

**Arms.**
- (a) Joint space-time attention over all tokens of all frames.
- (b) Divided attention: spatial then temporal within each block (TimeSformer, Scene Transformer).
- (c) Factorized encoder: a per-frame spatial transformer, then a temporal transformer over per-frame summaries (ViViT model 2).
- (d) Relative spacetime bias, as in QCNet: relative pose and time offset both enter the attention score, so "the tip moved 3 mm along the route in 0.8 s" is a single relation.

**Prediction.**
(b) and (d) beat (a) at equal parameter counts.
(c) loses the per-entity detail that motion depends on.

### T5 - Time representation and order

**Claim.**
History spacing is irregular, so continuous time should be encoded, and the model should demonstrably use frame order.

**Arms.**
- (a) Frame-index positional encoding.
- (b) Δt as a token feature.
- (c) Continuous-time embedding (Time2Vec or mTAN).
- (d) Relative-time attention bias that decays with |Δt| (ALiBi-style).

**Test.**
Shuffle frame order at evaluation time.
A model that loses nothing is not using temporal order, which was a concern with the earlier mean-history results.

**Prediction.**
(c) or (d) beats (a), and only those arms are hurt by shuffling.

### T6 - Depth as past actions, and the copycat problem

**Claim.**
The depth record is the operator's past action sequence.
When it enters as an ordinary input, a model can learn to copy the previous action.
Copying fails exactly on reversals, such as RETRACT after the wire advanced.
That would fit the two split-0 summary-static runs, which had high ADVANCE recall (87-96%) and low RETRACT recall (26-35%).
The first GRU run showed the opposite split, so this pattern is not universal across the recorded heads.

**Arms.**
- (a) Depth changes concatenated to each frame's features (current approach).
- (b) Interleaved observation and action tokens with a causal mask (Decision Transformer).
- (c) (b) plus copycat mitigation: adversarially remove previous-action information from the representation (Wen et al. 2020), or drop the action history at random during training.
- (d) Keyframe weighting: upweight training cases whose label differs from the most recent depth direction (Wen et al. 2021).

**Prediction.**
(c) and (d) raise recall on reversal cases at a small cost to ADVANCE recall.
Report reversal and non-reversal recall separately.

### T7 - Temporal context length and sampling

**Claim.**
The right amount of history is an architectural choice.
Six frames may miss the start of a maneuver, or the newest two may already carry everything.

**Arms.**
- (a) Latest two frames.
- (b) Latest three frames.
- (c) All six frames.
- (d) Extended context from other frames of the same episode at or before decision time, which other cases already supply.
- (e) Multi-rate sampling: dense recent frames plus sparse older frames.

**Prediction.**
Performance peaks below six frames if the action depends mainly on the current state.
It rises with (d) or (e) if it depends on how the maneuver began.

### T8 - Temporal model family

**Claim.**
With six steps, the input representation matters more than the temporal model family.
A transformer earns its place only when each frame contributes several entity tokens rather than one vector.

**Arms.**
At fixed inputs and parameter count, compare a temporal transformer, a GRU, a temporal convolution, and an MLP over flattened per-interval changes.
Run each with one vector per frame and with multiple entity tokens per frame.

**Prediction.**
All families tie on one vector per frame.
The transformer leads only with multiple entity tokens.

## Route C - Building on existing state-of-the-art models

Routes A and B depend on components that the project currently builds by hand: wire and vessel extraction, tracking, image features, and the transformer itself.
Each hypothesis below swaps one of those components for a proven external model and measures whether the downstream policy improves.

All training and inference on project data stays on Perlmutter.
External weights and external datasets are imported there; their licenses need checking before use.

| Component | Current approach | State-of-the-art candidates | Feeds |
|---|---|---|---|
| Wire and vessel masks | Black top-hat, recurrence, Frangi filter | nnU-Net, VasoMIM, DeNVeR, vesselFM | A1, A4, A6 |
| Wire tracks over time | Per-frame detector | SAM 2, MedSAM2, CoTracker3, DINO-Tracker, guidewire tip trackers | T1, T3 |
| Wire shape | Fragment chain from the detector | SplineFormer B-spline prediction | A1 |
| Image features | Frozen DINOv2-S/14 at 518 px | DINOv2 with registers, RAD-DINO, larger DINOv2, LoftUp, DINOv3 for reference | A5, T1 |
| Backbone adaptation | Frozen, or full last-block fine-tuning | LoRA, ViT-Adapter | A5 |
| Second encoder | None | nnU-Net encoder or VasoMIM features fused with DINOv2 (OpenVLA pattern) | A5, C2 |
| Transformer | Custom small transformer | QCNet, HiVT or Wayformer encoder, downsized | A2, A3, T4 |

### S1 - nnU-Net as the geometry front end

**Claim.**
A 2D nnU-Net trained on the project's frames extracts the wire and vessels more accurately than the current heuristic filters.
Better masks give better polylines, graphs and route features for Route A.

**Why nnU-Net.**
nnU-Net configures preprocessing, architecture and training automatically from the dataset.
Its 2024 revisit found that CNN U-Nets inside the nnU-Net framework, including residual-encoder variants, still set the state of the art once validation pitfalls are removed.
That makes it the strongest default baseline for a new segmentation task with little tuning effort.

**Arms.**
- (a) The existing heuristic detector and Frangi vessel filter.
- (b) nnU-Net 2D with the residual-encoder preset, trained on detector pseudo-labels that have been manually corrected on a subset.
- (c) (b) with a clDice loss term to preserve wire and vessel connectivity.
- (d) nnU-Net pretrained on external guidewire masks (for example CathAction), then fine-tuned on project frames.

**How outputs are used.**
- Skeletonize the probability maps into wire polylines and vessel graphs (A1, A4).
- Optionally pass the probability maps as an extra input view to DINOv2, or sample them as features on geometric tokens.

**Measures.**
Tip error, centerline overlap and junction recall on the 68 labeled frames and the 60 reviewed vessel maps, followed by the downstream policy result.

**Constraint.**
Training needs dense masks.
Vessel masks exist for 60 maps; wire masks must be created from corrected pseudo-labels or imported from an external dataset.

### S2 - Vessel-specific foundation models

**Claim.**
Models built for angiographic vessels extract the vessel tree better than a generic Frangi filter, especially at junctions.

**Arms.**
- (a) Frangi filter (current).
- (b) nnU-Net from S1.
- (c) A VasoMIM-pretrained encoder fine-tuned on the 60 vessel maps.
  VasoMIM pretrains on X-ray angiograms with masking guided by Frangi-derived vessel anatomy.
- (d) DeNVeR, which segments vessels in X-ray angiography video without labels by separating moving vessel layers from the background.
  It fits episodes with a dye sequence at or before decision time.
- (e) vesselFM zero-shot, as a reference only: it was built for 3D volumes, so its transfer to 2D projections is unverified.

**Prediction.**
(c) or (d) gives the most connected vessel graphs.
Graph quality matters most for A4 and A6.

### S3 - Promptable video segmentation for the wire

**Claim.**
Prompting a video segmentation model once and propagating through the history frames gives more temporally consistent wire masks than detecting the wire independently in each frame.

**Arms.**
- (a) Per-frame detector (current).
- (b) SAM 2 prompted with the detector's wire points on the newest frame and propagated backward through f1-f6.
- (c) MedSAM2, the medical fine-tune of SAM 2, used the same way.

**Risk.**
SAM-style models are weaker on structures only 3-4 pixels wide.
Compare mask continuity and tip error against (a) before using them downstream.

### S4 - State-of-the-art point tracking for wire tracks

**Claim.**
Learned point trackers give more reliable wire correspondences across frames than re-detecting the wire and matching by distance from the tip.

**Arms.**
- (a) Matching by distance along the wire from the tip (current plan in T3).
- (b) CoTracker3 seeded with wire points on the newest frame.
- (c) DINO-Tracker, which refines DINOv2 features for tracking and can reuse the project's backbone.
- (d) A guidewire-specific tip tracker, such as the Siamese or transformer tip trackers reported for fluoroscopy.

**Prediction.**
(b) or (c) gives smoother tracks when the wire buckles, where matching by distance along the wire breaks down.
This feeds T3 arm (c) directly.

### S5 - Parametric wire shape from SplineFormer

**Claim.**
Predicting the wire as B-spline control points gives a compact, smooth shape representation, with curvature available analytically.

**Arms.**
- (a) Polyline from the detector or nnU-Net skeleton.
- (b) B-spline control points fitted to that polyline.
- (c) A SplineFormer-style transformer that predicts control points directly from the image, trained on project pseudo-labels.

**Prediction.**
(b) already gives most of the benefit for A1.
(c) helps only if mask-based extraction often fails.

### S6 - Backbone choice within the DINOv2 family

**Claim.**
A DINOv2 variant with cleaner dense features or X-ray pretraining gives better patch features for thin structures.

**Arms.**
- (a) DINOv2-S/14 (current).
- (b) DINOv2-S/14 with registers, which removes high-norm artifact tokens and smooths patch feature maps.
- (c) RAD-DINO, a ViT-B continued from DINOv2 training on about 880,000 chest X-rays.
  Fluoroscopy differs from chest radiographs, so the domain gain is a hypothesis.
- (d) DINOv2-B or DINOv2-L at the same input size.
- (e) Any of the above with LoftUp feature upsampling.
- (f) DINOv3 as an out-of-family reference, since its Gram-anchoring training targets dense feature quality.

**Prediction.**
(b) and (c) improve tip and wire tokens in A5 at little cost.
Keep all backbones frozen so the comparison isolates feature quality.

### S7 - Parameter-efficient backbone adaptation

**Claim.**
The earlier full last-block fine-tune was cut short by its time budget, so it does not settle whether adaptation helps.
Low-rank or adapter-based adaptation changes far fewer parameters and may train stably on 416 cases.

**Arms.**
- (a) Frozen backbone.
- (b) LoRA (rank 4-8) on the attention projections of the last few blocks.
- (c) A ViT-Adapter-style side branch that injects convolutional spatial priors into the ViT.

**Prediction.**
(b) helps only once the geometric head from Route A is in place, because the action label alone gives a weak signal for adapting the features.

### S8 - Dual-encoder fusion

**Claim.**
A second encoder with high-resolution, task-specific features complements DINOv2's semantic patch features, as OpenVLA found when fusing DINOv2 with SigLIP for robot control.

**Arms.**
- (a) DINOv2 only.
- (b) DINOv2 plus the nnU-Net encoder from S1, with features concatenated per patch location.
- (c) DINOv2 plus a VasoMIM or RAD-DINO encoder.

**Prediction.**
(b) helps most around the tip, where the nnU-Net encoder keeps full-resolution detail.

### S9 - Reusing a proven motion-forecasting transformer

**Claim.**
An existing open-source motion-forecasting encoder, already tuned for agents moving along map polylines, beats a hand-built transformer of the same size.

**Arms.**
- (a) The custom transformer assembled from the Route A and Route B winners.
- (b) A downsized QCNet encoder with the wire tip as the agent, vessel polylines as the map, and a binary action head in place of the trajectory decoder.
- (c) The same with a HiVT or Wayformer encoder.

**Prediction.**
(b) or (c) matches or beats (a) with less design effort.
If they lose, the domain differences (thin projected 2D structures, few cases) outweigh the benefit of their tuning.

## Cross-route hypotheses

### C1 - Composition order of geometry and time

**Claim.**
The order in which spatial and temporal relations are resolved changes what the model can express.

**Arms.**
- (a) Geometry first: a spatial transformer per frame (Route A winner), then temporal attention over per-entity outputs.
- (b) Time first: a temporal transformer per entity track (Route B winner), then spatial attention across entities.
- (c) Joint: alternating spatial and temporal blocks with relative spacetime bias.

**Prediction.**
(c) is best if motion only matters in relation to the route; (a) is best if the latest geometry dominates.

### C2 - Fusion strategy and capacity control

**Claim.**
With 416 labeled cases, early fusion of all token types through a small latent-query bottleneck generalizes best.

**Arms.**
- (a) Late fusion: separate encoders for image, geometry, temporal and metadata, concatenated at the head.
- (b) Early fusion: one token set with shared self-attention (Wayformer's finding).
- (c) Hierarchical fusion: per-modality encoders followed by cross-modal attention.
- Each arm is run with and without a bottleneck of 8-16 latent queries (Perceiver Resampler, Wayformer latent queries).

**Prediction.**
(b) with latent queries generalizes best.
(a) may overfit less but misses cross-modal interactions.

## Dependencies

- **Route A.** A1 fixes the token types. A2 and A3 fix the positional machinery that A4 and A6 build on. A5 can run alongside A2 and A3. A7 tunes the assembled model.
- **Route B.** T1 decides what is tracked and gates the rest of the route. T2, T5 and T6 can run in parallel after T1. T3 and T4 need T1's token choice. T7 and T8 come last.
- **Route C.** S1-S5 supply inputs to Routes A and B, so their extraction quality can be measured first and upgraded as they mature. S6-S8 can run alongside A5. S9 needs winners from Routes A and B to compare against.
- **Cross-route.** C1 needs a winner from Routes A and B. C2 tunes the final assembly.

Routes A and B are independent until C1, so they can run in parallel, with Route C components swapped in as they become available.

## References

**Geometric attention and positional encoding**

- [GeoTransformer (arXiv 2202.06688)](https://arxiv.org/abs/2202.06688) - pairwise distance and angle embeddings inside self-attention. A3.
- [GTA: A Geometry-Aware Attention Mechanism for Multi-View Transformers (arXiv 2310.10375)](https://arxiv.org/abs/2310.10375) - relative geometric transformations applied inside attention with no extra parameters. A3.
- [Rotary Position Embedding for Vision Transformer (arXiv 2403.13298)](https://arxiv.org/abs/2403.13298) - 2D RoPE for ViTs. A3.
- [Graphormer (arXiv 2106.05234)](https://arxiv.org/abs/2106.05234) - graph distance and edge features as attention bias. A4.
- [Kaba et al., Equivariance with Learned Canonicalization Functions (arXiv 2211.06489)](https://arxiv.org/abs/2211.06489) - canonical poses for non-equivariant backbones. A2.

**Vectorized scene transformers from motion forecasting**

- [VectorNet (arXiv 2005.04259)](https://arxiv.org/abs/2005.04259) - polyline subgraphs followed by a global interaction graph. A1, A4.
- [HiVT (CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_HiVT_Hierarchical_Vector_Transformer_for_Multi-Agent_Motion_Prediction_CVPR_2022_paper.html) - agent-centric local frames and rotation-invariant spatial learning. A2, A4.
- [QCNet, Query-Centric Trajectory Prediction (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhou_Query-Centric_Trajectory_Prediction_CVPR_2023_paper.pdf) - per-element local spacetime frames with relative positional encoding. A2, A3, T4.
- [Wayformer (arXiv 2207.05844)](https://arxiv.org/abs/2207.05844) - early, late and hierarchical fusion, factorized attention and latent queries. T4, C2.
- [Scene Transformer (arXiv 2106.08417)](https://arxiv.org/abs/2106.08417) - factorized attention across agents and time. T4, C1.
- [MTR, Motion Transformer (arXiv 2209.13508)](https://arxiv.org/abs/2209.13508) - static intention queries plus dynamic searching queries. A6.

**Video and space-time attention**

- [TimeSformer (arXiv 2102.05095)](https://arxiv.org/abs/2102.05095) - divided space-time attention. T3, T4.
- [ViViT (arXiv 2103.15691)](https://arxiv.org/abs/2103.15691) - factorized spatial and temporal encoders. T4.
- [Motionformer, Trajectory Attention in Video Transformers (arXiv 2106.05392)](https://arxiv.org/abs/2106.05392) - attention along implicitly learned motion paths. T3.

**Tracking and correspondence**

- [CoTracker3 (arXiv 2410.11831)](https://arxiv.org/abs/2410.11831) - point tracking across frames. T3.
- [DINO-Tracker (arXiv 2403.14548)](https://arxiv.org/abs/2403.14548) - point tracking built on refined DINOv2 features. T3.

**Time encoding**

- [Multi-Time Attention Networks (arXiv 2101.10318)](https://arxiv.org/abs/2101.10318) - continuous-time embeddings for irregular sampling. T5.
- [Time2Vec (arXiv 1907.05321)](https://arxiv.org/abs/1907.05321) - learnable periodic and linear time representation. T5.
- [ALiBi (arXiv 2108.12409)](https://arxiv.org/abs/2108.12409) - distance-proportional attention bias. T5.

**Actions in sequence models and imitation**

- [Decision Transformer (arXiv 2106.01345)](https://arxiv.org/abs/2106.01345) - interleaved state and action tokens with a causal mask. T6.
- [Wen et al., Fighting Copycat Agents in Behavioral Cloning from Observation Histories (arXiv 2010.14876)](https://arxiv.org/abs/2010.14876) - learners copying the previous action, and adversarial removal of that information. T6.
- [Wen et al., Keyframe-Focused Visual Imitation Learning (arXiv 2106.06452)](https://arxiv.org/abs/2106.06452) - upweighting action changepoints. T6.

**Anchored queries and image grounding**

- [Deformable DETR (arXiv 2010.04159)](https://arxiv.org/abs/2010.04159) - attention around reference points with learned offsets. A5.
- [DAB-DETR (arXiv 2201.12329)](https://arxiv.org/abs/2201.12329) - anchor positions used directly as queries. A5.
- [Flamingo, Perceiver Resampler (arXiv 2204.14198)](https://arxiv.org/abs/2204.14198) - learned latent queries over frozen features. C2.
- [LoftUp (arXiv 2504.14032)](https://arxiv.org/abs/2504.14032) - coordinate-based feature upsampler for DINOv2-S. A5.
- [DINOv2 (arXiv 2304.07193)](https://arxiv.org/abs/2304.07193) - the frozen backbone.

**Segmentation front ends**

- [nnU-Net (Nature Methods 2021)](https://www.nature.com/articles/s41592-020-01008-z) - self-configuring segmentation framework. S1.
- [nnU-Net Revisited (arXiv 2404.09556)](https://arxiv.org/abs/2404.09556) - residual-encoder nnU-Net presets remain state of the art under rigorous validation. S1.
- [clDice (arXiv 2003.07311)](https://arxiv.org/abs/2003.07311) - topology-preserving loss for tubular structures. S1.
- [VasoMIM (arXiv 2508.10794)](https://arxiv.org/abs/2508.10794) - vessel-anatomy-guided masked image modeling for X-ray angiograms. S2, S8.
- [DeNVeR (arXiv 2406.01591)](https://arxiv.org/abs/2406.01591) - unsupervised vessel segmentation in X-ray angiography video. S2.
- [vesselFM (arXiv 2411.17386)](https://arxiv.org/abs/2411.17386) - foundation model for 3D vessel segmentation. S2 reference.
- [SAM 2 (arXiv 2408.00714)](https://arxiv.org/abs/2408.00714) - promptable image and video segmentation with memory. S3.
- [MedSAM2 (arXiv 2504.03600)](https://arxiv.org/abs/2504.03600) - SAM 2 fine-tuned for medical images and videos. S3.
- [CathAction (arXiv 2408.13126)](https://arxiv.org/abs/2408.13126) - catheter and guidewire masks for pretraining; license unchecked. S1.

**Guidewire tip tracking**

- [Real-Time Guidewire Tip Tracking Using a Siamese Network (arXiv 2507.00051)](https://arxiv.org/abs/2507.00051) - fluoroscopic tip tracker. S4.
- [Towards Real-Time Autonomous Navigation: Transformer-Based Catheter Tip Tracking in Fluoroscopy (arXiv 2605.14253)](https://arxiv.org/abs/2605.14253) - transformer tip tracker. S4.

**Backbones and adaptation**

- [Vision Transformers Need Registers (arXiv 2309.16588)](https://arxiv.org/abs/2309.16588) - register tokens remove DINOv2 feature-map artifacts. S6.
- [RAD-DINO (arXiv 2401.10815)](https://arxiv.org/abs/2401.10815) - DINOv2 continued on chest X-rays. S6, S8.
- [DINOv3 (arXiv 2508.10104)](https://arxiv.org/abs/2508.10104) - Gram anchoring for dense features. S6 reference.
- [LoRA (arXiv 2106.09685)](https://arxiv.org/abs/2106.09685) - low-rank adaptation. S7.
- [ViT-Adapter (arXiv 2205.08534)](https://arxiv.org/abs/2205.08534) - spatial-prior adapter for dense prediction with plain ViTs. S7.
- [OpenVLA (arXiv 2406.09246)](https://arxiv.org/abs/2406.09246) - fused DINOv2 and SigLIP features for robot policies. S8.

**Guidewire geometry**

- [SplineFormer (arXiv 2501.04515)](https://arxiv.org/abs/2501.04515) - the guidewire as B-spline parameters predicted by a transformer. A1.
- [Karstensen et al., stEVE benchmark environments (arXiv 2410.01956)](https://arxiv.org/abs/2410.01956) - wire state as points at fixed spacing from the tip. A1, T3.
- [A 2D Image Feedback-Based Autonomous Endovascular Navigation Method (arXiv 2610.21481)](https://arxiv.org/pdf/2610.21481) - tip progress, deviation and direction along a labeled centerline graph. A4, A6.
- [Relationformer (arXiv 2203.10202)](https://arxiv.org/abs/2203.10202) - image-to-graph extraction, a possible source of the vessel graph. A4.

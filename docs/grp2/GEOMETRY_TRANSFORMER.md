# Wire-vessel geometry transformer

See [training commands](../../README.md#geometry-transformers) and the [matched detector comparison](../grp1/DETECTOR_PIPELINE.md#split-0-matched-steering-comparison).

## Split-0 recall comparison

The matched run used the same cached features, 267 training cases, 80 validation cases and three seeds. Both arms used the same spatial geometry and vessel-distance bias. The second arm kept depth and time as its sequence summary and removed the derived route and wire-motion measurements from that summary branch.

| Arm | Balanced accuracy | RETRACT recall | ADVANCE recall | ROC AUC |
|---|---:|---:|---:|---:|
| Full geometry | 63.60% | 76.47% | 50.72% | 0.645 |
| Spatial geometry with depth and time | 65.84% | 68.63% | 63.04% | 0.631 |

Balanced accuracy improved by 3.2, 0.6 and 2.9 points across the seeds. The absolute recall gap fell from 28.6 to 4.6, 32.4 to 7.5, and 16.2 to 4.6 points. The summary branch affected the operating point on this split. These runs changed the derived summaries as a group, so they do not isolate an individual feature.

## Crop latency and next experiments

The separate Perlmutter GPU crop benchmark (job `63060774`) produced identical crop coordinates on all 16 cases. Median crop-stage time went from 814.8 ms to 801.0 ms. The median per-case saving was 19.9 ms. Batched preprocessing took 795.6 ms at the median, and midpoint selection took 10.7 ms. This benchmark timed crop localization. The later detector-pipeline timer measured a separate batch-one crop+geometry path and did not time the trained geometry-transformer models. See the [grouped evaluation](../grp1/DETECTOR_PIPELINE.md#completed-five-fold-geometry-comparison) for trained vote timings.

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

## References

- [Frangi et al. on multiscale vessel enhancement](https://doi.org/10.1007/BFb0056195)
- [Graphormer on graph distance in attention](https://arxiv.org/abs/2106.05234)
- [DINOv2 visual features](https://arxiv.org/abs/2304.07193)

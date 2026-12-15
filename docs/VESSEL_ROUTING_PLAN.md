# Vessel routing plan · Vessel visibility, gaps and branch choice

**Current handoff.** Verify the two P1 run summaries and select a candidate using paired validation results. Then use the [saved-head latency command](#handoff-for-the-current-runs) to time that candidate against the matched six-frame C refit.

The [training-case viewer](#training-case-viewer) describes the gallery, and the [original implementation order](#original-gallery-implementation-order) records how it was built.

| Variant | Vessel evidence | Route from tip to goal | Question |
|---|---|---|---|
| C baseline | Standard Frangi on the latest frame, f6 | Existing strict connected path | Where does today's model lose a route? |
| **P1 · Layered map** | Flatten background, attenuate narrow lines, reinforce with one clearer aligned earlier frame when available | Same strict path algorithm | Does the map reveal real vessels and reduce shortcuts along the wire? |
| **P1 · Keep thin lines** | Layered map with narrow-line attenuation disabled | Same strict path algorithm | Does preserving narrow vessel detail improve routes or introduce wire shortcuts? |
| **P1 · Closest reachable** | Same layered map as strict P1 | Keep strict successes and trace a supported partial route for an unmatched or disconnected goal when the tip snaps | Does the partial path follow a plausible vessel toward the goal? |
| **P2 · Layered map with gap tolerance** | Exactly the same map as P1 | Keep P1 successes. For disconnected endpoints, try one short bridge supported by nearby vessel evidence | Can we recover a plausible path without jumping to an adjacent vessel? |
| **P3 · Branch and entry check** | Same layered map, tip and wire heading | Preserve P2’s path or failure. Check the current branch first. Only look for nearby entry when the tip lacks local support. | Is the route ahead, does it lead back toward a fork, or is the map inconclusive? |

**Status.** Tran reported completing the gallery on 12 real split 0 training cases. P1 looked best in the informal review, P2’s bridge did not appear to help, and some goals appeared off-vessel. Scored counts, real timing, run revision and resolved settings remain unverified. No new classifier results were reported.

## Closest-reachable P1 fallback

If strict P1 snaps the tip but the goal is unmatched or disconnected, select the supported point on the snapped tip’s connected component closest to the original goal in Euclidean distance. Trace to it using P1’s supported cells. Record an explicit partial-route status, the supported route length and initial heading angle when defined, and the remaining Euclidean distance from the endpoint to the original goal as a separate value. If the closest point is the snapped tip itself, record zero progress and leave the route angle unavailable. Keep the original goal visible and use zero bridges. An unmatched tip still yields no route.

First, compare strict P1 and the fallback visually on the same training cases, with the original goal, reachable endpoint and remaining distance marked. Check whether the partial route follows a plausible vessel toward the goal or ends on a nearby wrong branch. If the visual review supports it, run a paired ablation of strict P1 versus P1 with the fallback, holding the map, detector and cases fixed.

## Next-session implementation and training plan

**Current state.** The worktree has an updated five-column gallery and a companion paired training command. The existing six-frame geometry classifier uses a baseline Frangi trace and reduces it to four numbers among 38 inputs. The 11 history summaries come from a separate calculation. Treat the 12-case visual preference as a reason to try P1. Select the model using paired validation results.

### Route and feature definitions

1. Start with the strict P1 result. For an unmatched goal or disconnected endpoints with a valid snapped tip, use the existing weighted graph search from the tip. Among finite-cost cells minimize distance to the **original goal**; break exact ties by path cost then stable cell index. Reconstruct the supported path from predecessors. Record the original strict failure reason privately. Draw the reachable endpoint and label the residual distance to the pink goal. A residual segment is a measurement and contributes zero route length. Preserve strict successes and existing same-cell handling. Missing or unmatched tips have no fallback. A one-cell partial result has zero route length, a valid residual and missing angle.
2. Fit the original 38-input baseline and strict P1 first as a parity and map comparison. For the factorial comparison use the same **40-column basic schema** for both routers. Preserve the strict-success flag at position 12. Positions 13–15 contain the selected path length and entrance angle using the existing scaling, followed by the existing flag for a missing angle. Append a partial-result flag and endpoint-to-original-goal distance divided by the image diagonal. Use the residual for both complete and partial paths. When neither flag is set, fill residual with zero. The status bits distinguish this fill from a real zero. All non-route columns retain their original definition and order.
3. For the **44-column richer schema**, append four values to those 40. Measure (a) distance from original goal to route start minus distance to the point 24 px along the path, divided by image diagonal, and (b) angle between the first and second 24 px path segments divided by 180. Interpolate points at arc lengths 0, 24 and 48 px on the ordered polyline. Append a validity bit per measurement and fill unavailable values with zero. A negative first value means following the vessel initially takes the wire farther from the goal. The second measures an upcoming turn. The existing wire-to-route angle already expresses whether following this route starts back along the shaft. Keep heading out of endpoint selection so this evidence survives. These quantities describe one proposed path; identifying a competing anatomical branch would require a separately validated junction detector.
4. For the **50-column vessel-response schema**, append the routing grid’s cell response at the actual detected tip, the response at the original goal, and the 10th percentile response of the selected path's cells when it contains at least two cells. Each value has its own validity bit. An endpoint is invalid if missing or in a blocked grid cell. An open weak cell may have a valid response of zero. Read all three values from the same map the arm uses for routing.

### Comparisons to run together

| Router | Original 38 | Basic 40 | Richer 44 | Vessel response 50 |
|---|---|---|---|---|
| Existing f6 Frangi | Refitted model C control | | | |
| Strict layered P1, keep thin lines | `keep38`, same strict map and route as the gallery control | | `keep44` | `keep50` |
| Strict layered P1, attenuate thin lines | `strict38`, map change only | Strict endpoint and residual | Same strict routes with early progress and bend | |
| Closest-reachable layered P1, attenuate thin lines | | Partial routes and residual | `closest44`, partial routes with early progress and bend | `closest50` |

Compare `keep38` with `strict38` to isolate thin-line attenuation and compare each with the baseline to measure the effect of the layered map. Compare the two attenuated routers within the same schema for the endpoint change. Compare `keep38` → `keep44` → `keep50` and `closest44` → `closest50` to measure the effect of added information while holding each route fixed. Compare strict 38 to strict 40 to measure the residual/schema change. Defer P2 bridging and P3 entry guesses for this round. If the fallback repeatedly picks an adjacent projected branch, retain strict results and examine the failed cases before expanding it.

### Review and train

- The gallery and trainer share the closest-reachable trace in `guidewire/diagnostics/vessel_routes.py`. The companion `guidewire.pipeline.train_p1` command uses the named feature schemas in `guidewire/pipeline/p1.py`, with the model C extraction on the same device maps for the refitted control. Application integration and deployment timing remain follow-up work if validation supports a P1 arm.
- Verify a straight path, a Y with the wire facing away from the selected branch, a disconnected closer vessel, an off-map-support goal, an unmatched tip, same-cell and stationary fallbacks, ties, and short paths around 24 and 48 px. Check strict feature parity and cached versus fresh inference. Reopen the same 12 training examples in the extended viewer, retaining case order. Score tip credibility, plausible partial routes, wrong branches, unreadable cases and how often the fallback stays at the tip. If these 12 contain too few eligible cases, inspect additional training failures and report their counts separately.
- Once the paired overlays are credible, freeze the definitions. The trainer extracts all ten recipes in one pass per partition, sharing detection and layered map construction across arms. The closest-reachable trace reuses the attenuated strict P1 search, and the three Keep recipes share one strict trace on the keep-thin-lines map. The trainer saves ordered feature names, training and validation vectors and case order, per-seed weights and validation probabilities, and aggregate validation metrics in a fresh private directory per split. Use paired case order when comparing predictions and verify baseline parity against the recorded model C run.
- Run split 0 and split 1 independently on Tran's allocated compute. Each split fits ten arms on seeds 0–2, for 30 fits per split and 60 total, including six refitted baseline heads. Keep outputs private and reserve test partitions.
- Compare per-seed and mean validation balanced accuracy, ADVANCE and RETRACT recalls, and paired prediction changes, including gains and losses in the same baseline-no-route cases. Report subgroup denominators, partial-route frequency, residual distributions, angle/bend availability and per-split tradeoffs. Prefer the simplest arm with consistent gains across splits and seeds. Time the candidate against baseline using the paired decision-latency protocol below, including map construction.

From the repository root on a Perlmutter compute node with the project environment active, use the [gallery command](#original-gallery-implementation-order) for the training-only review.
Then fit and time C and the selected P1 recipes from inside a GPU allocation with one A100 and 32 CPUs.

```bash
conda activate final_project_env
scripts/p1/run.sh          # splits 0 and 1
scripts/p1/run.sh 0        # one split
```

The default recipes are the C refit, `keep40` and `closest38`.
`keep40` adds the strict endpoint flag and endpoint-to-goal residual to the Keep route.
`closest38` keeps the 38-input schema but takes its route inputs from the closest-reachable trace, so a partial route contributes its length and angle while `route_found` stays false.
Set `RECIPES` to fit others, for example `RECIPES="keep38 keep40 closest38 closest44" scripts/p1/run.sh`.
To test each P1 recipe on its own against C, run `scripts/p1/keep38.sh`, `scripts/p1/keep40.sh`, `scripts/p1/keep44.sh`, `scripts/p1/keep50.sh`, `scripts/p1/closest38.sh`, `scripts/p1/closest40.sh`, `scripts/p1/closest44.sh`, or `scripts/p1/closest50.sh` with the same split arguments.
Each one fits only C and that recipe, and its parity check and benchmark cover only those two.

The script refuses to start without `final_project_env` active or without a visible GPU.
It runs the P1 unit tests once and the CPU parity check before split 0.
For each split it then trains, updates `$PSCRATCH/waldo-p1-split<N>-<recipes>-latest` (for example `waldo-p1-split0-keep40-latest`), and writes the latency report to `benchmark.json` in that run.
Different recipe sets keep separate links, so the two single-recipe scripts can run in separate allocations at the same time.
A failed test, replay mismatch or training error stops the script.
The full output is saved under `$PSCRATCH/waldo-p1-logs`.

Each training run prints its output directory, the extraction time per partition and the mean validation balanced accuracy by arm.
Real review of the new gallery column and real classifier results are pending.

### Device extraction

C, Keep, faded and closest-reachable rows now come from `guidewire/pipeline/p1_maps.py`, which runs every image filter on the device.
Refilling, Frangi filtering, history ranking, background texture, flattening, fading and fusion run in Torch.
The cursor scan, the half-resolution alignment correlation and routing stay on the CPU.
Detection and the history masks share one wire pass instead of two.
Training extracts one case per worker process, eight by default (`--workers`).
Each worker decodes, filters on the shared GPU and routes on its own CPU core, so routing on one case overlaps filtering on others.
Rows do not depend on the worker count and are collected in dataset order.
Extraction builds only the maps the requested recipes need, and the history series no longer computes a wire response that the detector masks replace.
Both the trainer and the latency benchmark default to `--device cuda`.

Fitting and single-recipe decisions call the same functions with the same tensor shapes.
Cleaning, flattening, fading and Frangi filtering run one frame at a time, so a decision that builds only one map reproduces the fitting row bit for bit on the same device.
Each run writes `extraction.json` with the map version, device and GPU name, and `benchmark_p1` refuses to replay saved rows on a different device.

The CPU gallery stays the visual reference.
Torch convolutions round differently from SciPy, so device rows are close to the gallery rows but not identical.
`p1_parity` measures this on evenly spaced training cases before fitting.
It reports the per-case time of the original CPU extraction and the device extraction, how many rows per recipe move beyond `rtol=1e-5, atol=1e-6`, how many `route_found` values flip, and the largest change.
It exits with an error if any single-recipe row differs from its fitting row.
A few flipped routes near the 0.20 support threshold are expected.
Many flips would mean the device maps no longer match the reviewed gallery and should be investigated before fitting.

The device rows also change the refitted C control slightly, since its f6 refill now runs in Torch instead of SciPy.
The paired comparison within each run is unaffected.
Comparisons with the previously recorded model C runs carry this small preprocessing difference.

### Handoff for the current runs

Perlmutter jobs `63195942` and `63195943` launched the split 0 and split 1 experiments with the ten-arm trainer at `4261729`.
Those runs used the CPU maps and predate `extraction.json`, so `benchmark_p1` cannot replay them with the device maps.
Their summaries remain useful as a CPU reference for the device refits. The [launch milestone](grp2/PROGRESS.md#vessel-routing-visual-review--december-14-2026) records the logs and evidence available at startup. Tran can share the two aggregate summaries from the saved run directories. Real inputs, saved heads, masks, and case-level artifacts stay on Perlmutter. Reserve both test partitions.

1. Verify ten recipes and seeds 0–2 in each `summary.json`. For each split compute three-seed means and same-seed differences in balanced accuracy, overall accuracy, ADVANCE recall, and RETRACT recall against that split's `baseline` refit. Compare `keep38` → `keep44` → `keep50`, `strict44` versus `closest44`, and `closest44` versus `closest50`. Report the split means and how many seeds improve, tie, or regress. If gains are inconsistent, retain C and record the tradeoffs.
2. If validation supports a P1 candidate, set `P1_VARIANT` to its recipe name and run both commands from the branch checkout on a Perlmutter compute node with one A100 and the project environment active. Set `DATA_DIR` if using a nondefault dataset path. Replace the run paths with the directories printed by the device refits.

   ```bash
   python -m guidewire.pipeline.benchmark_p1 --split-position 0 \
     --run "${P1_RUN0:?set the split 0 device run}" --variants "${P1_VARIANT:?set the selected P1 recipe}"
   python -m guidewire.pipeline.benchmark_p1 --split-position 1 \
     --run "${P1_RUN1:?set the split 1 device run}" --variants "${P1_VARIANT:?set the selected P1 recipe}"
   ```

The command defaults to CUDA and must run on the device recorded in the run's `extraction.json`. Use the same device and thread settings on both splits. Each arm picks the saved seed with the highest validation balanced accuracy on that split, with the lowest seed breaking ties. The runner reports median and p95 from decoded inputs to action, plus route-frame scan, latest-frame map and route times from a separate pass. It includes P1 history fusion and verifies fresh features and decisions against the saved validation artifacts. Record aggregate timings and replay mismatch counts alongside the accuracy comparison.

## Why start here?

The [completed comparison](MODEL_ARCHITECTURES.md#four-frame-and-encoder-comparison) favors six-frame model C for this study. It had the highest mean balanced accuracy across splits 0 and 1 (68.71%) and uses the same explicit geometry as model A. A remains the application default. The [component audit](MODEL_COMPONENTS.md#how-often-the-route-fails) found the following.

| Six-frame validation | Split 0 | Split 1 |
|---|---:|---:|
| Latest frame lacked a connected path | 68/80 | 56/73 |
| True ADVANCE cases without a path | 38/46 | 30/39 |
| History reported positive progress despite no path | 57/68 | 40/56 |
| C ADVANCE recall with / without a path | 66.7% / 72.8% | 70.4% / 55.6% |

The detector always returned a tip. Its location may still be wrong. Only eight and nine true ADVANCE cases respectively had a path. These numbers motivate an investigation. They do not show that more connections will improve recall.

**Keep two questions separate.** Does the line follow the visible vessel toward the goal? Does the wire point along that line? A wire pointing down a different branch may be useful evidence for RETRACT. Forcing the path to agree with the wire could erase that evidence. Use the tip to anchor the search and the heading to evaluate its result.

## Data flow and scope

```text
f1…f6, depth, mask ─── shared wire detector ───── tip, heading, wire masks
f6 ────────────────── standard vessel map ────── strict trace ────── C
f1…f6 ─────────────── layered vessel map ─────── strict trace ────── P1
                                                   └─ if disconnected
                                                      try one gap ── P2
layered map + tip + heading ── local support check + P2 result ───── P3
                         same tip + goal_xy feed every trace
                                         ↓
              compare paths, failure reasons and overlays on training cases
                                         ↓ later, only if justified
11 shared wire values + 4 route values + 11 history values + 12 depth/time values
                                         ↓
                  38 inputs → 64 hidden units → 2 action scores
```

### 1. Case reader and preparation

| Input | Processing | Output or use |
|---|---|---|
| Six chronological full-resolution X-rays, f1 oldest and f6 latest | [Read six frames](../guidewire/data/dataset.py#L96) with `marked_goal=False`. Use the original image sizes. | Six frames, typically 1,050 rows × 1,065 columns. Image indexing is [y, x], points are (x, y) in native pixels. |
| Separate unmarked reference and `goal_xy` | Use the supplied target in f6 coordinates. Check bounds. | Same target for every variant. The unmarked reference is also used by the unchanged history features later. |
| Six relative depths in mm, six time offsets in seconds | Preserve order, signs and actual spacing. | Two length-six vectors ending at the current decision. |
| Episode and case metadata | Use internally for split selection, matching and reproducibility. | Private bookkeeping. Exclude identifiers, action labels and marked goal pixels from path construction. |

Use split 0 training only for the gallery. Fit the detector's static overlay mask on that training partition, using the current [preprocessor](../guidewire/pipeline/features.py#L40). Separately, preserve the latest-frame tracer's [existing cleaning and ignore mask](../guidewire/diagnostics/single_frame_geometry.py#L227) for both maps. These two mask recipes differ. Replacing either would change the baseline.

### 2. One wire estimate shared by all variants

- **Inputs** are six history frames, relative depths and a training-fitted static mask. The current endpoint rule uses distance to the image border even though the function accepts depth. Time offsets go to the classifier.
- Run [heuristic detection](../guidewire/pipeline/detect.py#L117) once per case. It ranks recurring thin pieces in f6 and currently picks the endpoint farther from the image edge. Compute the unit heading from the nearby wire toward the selected tip, using the current 24 px window and minimum 8 px support. Read the [exact heading calculation](../guidewire/pipeline/detect.py#L216) before factoring it out.
- **Outputs** include the latest binary wire mask, estimated tip, centroid, mask area fraction, estimated heading when available, and validity flags. The existing per-frame masks remain the source for the history calculation. The gallery can skip that calculation.
- **Failure behavior** depends on the missing signal. If the tip is missing, show the maps and report no tip. Position features may use the existing centroid or center fallback. Never start a trace from that fallback. If only heading is missing, trace the path and flag the angle as unavailable.

Inspect the chosen tip on the original f6 **before** comparing routes. A false endpoint invalidates a comparison of route quality from the physical tip, but still counts in end-to-end failure totals. The supplied steering metadata has target coordinates only. Use verified training hand marks if available, otherwise record visual judgments and uncertainty.

### 3. Vessel maps

**C · reference map.** Input is cleaned f6 and its ignore mask. Keep [cleaned_vesselness](../guidewire/data/image_filters/vessel_enhancement.py#L78) on the current device and precision. It combines dark-tube responses at scales 3, 4.5, 6 and 8 px. Output is a continuous H × W response in [0, 1], with ignored pixels suppressed. Brightness measures filter response. Treat it as uncalibrated.

**P1 through P3 · shared layered map.** Reuse the map functions from [Tran's earlier implementation at 3fcf156](https://github.com/tnt07-t/waldo-guidewire-policy/blob/3fcf156/guidewire/diagnostics/vessel_maps.py). Freeze its settings for the first comparison.

| Step | Inputs and operation | Output and risk |
|---|---|---|
| Flatten | Divide cleaned f6 by its Gaussian background (σ = 60 px, denominator floor 0.001), multiply by 0.5 and clip to [0, 1]. | More uniform background. Check for amplified noise. |
| Attenuate narrow dark lines | Add 0.7 times the seven-pixel black top-hat response to the flattened image, clip, then apply Frangi. | Current layered response. Can remove wire shortcuts and also weaken thin vessels. |
| Choose history | Rank all six cleaned frames at half resolution by valid area with vessel response ≥ 0.15 using shared within-case sensitivity. Consider only earlier frames scoring above f6, highest first. | Candidate prior frames. A high score can also mean clutter. |
| Align | Cross-correlate masked background texture with f6. Accept the first candidate with correlation ≥ 0.55, peak margin ≥ 0.05 and translation ≤ 16 native px on each axis. | One prior frame and shift (dy, dx), or none. Translation cannot correct local deformation. |
| Fuse | Process the prior like f6 and shift it into f6 coordinates. Where both frames are valid and current response ≥ 0.08 or a neighbor within 5 px has response ≥ 0.20, use max(current, 0.75 × shifted prior). Require joint validity for either condition. | One H × W map plus history-used flag, selected frame and shift. Otherwise keep the current response. With no accepted prior, keep processed f6. |

Compute the layered map once and share it across P1, P2 and P3. Never brighten a line along the detected wire or toward the goal. Either can create a convincing false vessel.

**Why keep a thin-line control?** The tracer makes strong lines cheap to follow. A wire can highlight a real branch, but it can also dominate a faint vessel or connect two branches that only overlap in projection. Softening thin lines can erase a real vessel too. Always retain the original X-ray and wire detection. For the 12 cases, cache a P1-only toggle **Fade thin lines / Keep thin lines**. For Keep, skip attenuation on both f6 and the selected prior. Reuse the same flattening, prior selection, alignment, fusion rule and strict tracer. Compare both overlays against the raw frames, counting wire shortcuts removed and plausible vessel segments lost. Use the cached comparison for P3’s disagreement warning. Toggling the display never recomputes the main columns.

### 4. Strict routing for C and P1

**Inputs** are the chosen map, f6 ignore mask, shared tip and goal. Use [the existing graph and tracer](../guidewire/diagnostics/single_frame_geometry.py#L88) with turn cost zero.

1. Pool into 3 px grid cells by maximum response. Block cells touching ignored pixels. Eligible cells have strength ≥ 0.20.
2. Match each endpoint to its nearest eligible center within 12 native pixels. Record both offsets. C and P1 may snap to different cells because their evidence differs.
3. Search eight neighboring directions with the existing diagonal mask rule. Dijkstra minimizes the sum of each step's length divided by the mean strength of its two cells. Report the 2D path length in pixels separately from this search cost.
4. A route needs at least two points. Estimate its entrance direction over the first 24 px when at least 8 px are available. Compare the wire heading with this direction **after** choosing the path. Keep the stronger-threshold check at 0.35 for warnings.

**Outputs** include the ordered path, endpoint offsets, length, initial direction, angle, and a failure category. Distinguish missing tip, no eligible cell near tip, near goal or near both, same snapped cell, disconnected graph and success. Record masked endpoints, unavailable directions, weak support and threshold sensitivity separately. Preserve existing C behavior even when a warning fires.

### 5a. P2 · one bounded gap on the P1 map

**Design choice for the first implementation.** Make P2 a conservative fallback. Return a P1 success unchanged, including its path and warnings. If P1 has no tip, cannot snap either endpoint, or puts both on one cell, report the same failure. Only a pair of disconnected, valid snapped endpoints qualifies. This isolates gap repair from moving endpoints.

**Proposed algorithm.** All distances below refer to native pixels. The initial limits are untested.

1. Reuse P1's grid, snapped cells and costs. Find supported cells reachable from the tip and from the goal with two shortest-path distance and predecessor arrays. Reuse the source search when available.
2. From a tip-side boundary cell, look along the eight grid directions for a goal-side cell across **one to three intervening weak cells**. Limit center-to-center length to 12 px. Require every intermediate cell to be below 0.20 and at least one to reach 0.08. Reject blocked cells, crossings of masked pixels and diagonal shortcuts through blocked corners. Stop at the first supported cell along each ray. No chaining or unrestricted background travel.
3. Check continuity with the vessel segments on each side. Use the incoming and outgoing supported subpaths in tip-to-goal order. Estimate each direction over the nearest 6 px of supported path. Reject insufficient support or a turn exceeding 45° on either side of the bridge. This uses **vessel continuity**, independently of the wire heading.
4. Rank surviving candidates by supported cost from tip to bridge, plus bridge cost, plus supported cost from bridge to goal. Start with `bridge cost = 2 × sum(step length / max(mean endpoint response, 0.05))` over bridge steps. Break ties by shorter gap, then stable cell order. Reconstruct the winning path including weak cells. If there is no candidate, preserve the failure.

**Outputs** include the same path measurements as P1 plus attempted and accepted flags, candidate count, rejection reasons, gap length and fraction of total length, support along the gap, and turns at both ends. Color the inferred segment distinctly. A rescued route stays labeled as bridged even when it looks smooth. Never imply the strict high-threshold check confirmed a bridge.

**Worked example with invented values.** Suppose the only break between two well-supported, aligned segments is this row of 3 px cells.

```text
Tip side ── 0.42 ── 0.34 ── 0.13 ── 0.09 ── 0.31 ── 0.46 ── Goal side
                      └───── two weak cells ─────┘
                             9 px center to center
```

P1 stops because 0.13 and 0.09 are below 0.20. P2 can join 0.34 to 0.31 if both endpoints snapped, the bridge is clear of masks and the directions agree on both sides. If both weak values are 0.02, the route needs a second gap, or the proposed bridge turns 90° into another branch, P2 leaves the path missing. The wire may still point away from an accepted path. Keep that angle as evidence.

**Limits.** A true sharp bend, blank gap or multiple gaps can still fail. Nearby parallel branches can still produce false bridges. If endpoint failures dominate, report the limited number of eligible cases and investigate endpoint localization separately. Increasing the snap radius silently would confound this comparison.

### 5b. P3 · check the current branch before suggesting entry

**Purpose.** A vessel just ahead in the image may be on a different branch. A missing route can mean a faint vessel, an incorrect tip, a disconnected map or a goal that failed to match. It cannot establish that the wire is outside a vessel. Retain P2’s path, failure reason and bridge flags unchanged.

1. **Check local evidence.** Use P1’s grid and the actual tip. Show the tip cell, nearest supported cell and offset. If the tip cell is supported (≥ 0.20), treat it as apparent overlap. If support is only within the 12 px snap radius, label the placement uncertain. If P1 loses a tip match that C or the Keep control retains, flag **map disagreement**. The thin line could be wire or vessel. Also flag masked tips and ambiguous crossings. Suppress new entry suggestions in all these cases. Missing tip or heading makes the direction check unavailable.
2. **When the tip appears on a vessel**, compare the wire heading with P2’s initial route direction. Show the angle. If the route heads back along the shaft (proposed angle ≥ 135°), flag **possible wrong branch**. Highlight the initial reverse section and let the reviewer locate the first visible fork where the route diverges from the shaft. Mark the fork uncertain if obscured or if the route relies on a bridge there. With no usable route, report **branch unresolved**. Never jump sideways to a nearby vessel. A reverse angle alone cannot identify a fork.
3. **When the tip has no supported match within 12 px and no uncertainty flags**, look up to 24 native px ahead within ±45° of the heading. Exclude masked crossings. Group contiguous supported cells locally and mark the closest point per group, up to three. Distinguish projection hits from off-axis candidates. Show distance, angle to the point, local vessel-axis alignment when clear, strength and whether that group connects to the snapped goal on the strict graph. Goal connectivity is unknown if the goal failed to match. Flag competing candidates or no evidence. Keep these marks separate from the path.

**Example.** A tip on the right arm of a Y can point toward a nearby left arm on the image. If the goal route goes back to the fork before turning left, show that route and flag the reversal. With no local match and a ridge 18 px straight ahead, show a possible entry and retain “no path”. Neither observation assigns an action.

### 6. Features, classifier and outputs

The visual study saves diagnostics, including the four encoded route values for each variant in the private case record. The gallery summary counts cases whose four values differ from C. This count measures how often classifier inputs would change. A later classifier comparison should first hold the [38 inputs of C](../guidewire/pipeline/features.py#L14) fixed in meaning and order. **Only four values can change per case** between C, P1 and P2. P3 initially shares P2’s 38 values. Only test a separate group of branch or entry features with validity flags if visual review supports it. Skip duplicate fits.

| Positions, one-based | Inputs to the classifier | How they are computed |
|---|---|---|
| 1–7 | Missing tip, tip x/y, centroid x/y, centroid found, wire mask area | Use resolved positions, x and y divided by width minus one and height minus one, area as a frame fraction. |
| 8–11 | Tip minus goal x/y, centroid minus goal x/y | Signed offsets scaled by the same axes. |
| **12–15** | **Route found, length, heading angle, angle missing** | Length divided by image diagonal, angle in degrees divided by 180. No path gives `[0, 0, 0, 1]`. A path with unknown angle keeps its length and sets the last two entries to `0, 1`. |
| 16–17 | Latest vessel-weighted distance and straight-line distance | Closest selected wire pixel under each measure, transformed with `log1p(distance / 100)`. |
| 18–20 | Vessel-distance gain over f1→f6 and f5→f6, straight-line gain over f1→f6 | Earlier minus latest, divided by 100. |
| 21–24 | Depth changes over both intervals, then vessel-distance gain per depth change for each | Latest minus earlier depth in mm. Divide unscaled gain by absolute depth change plus 1. |
| 25–26 | Latest wire overlap with vessel evidence, fraction of frames with a wire | Use the existing six per-frame masks. |
| 27–38 | Six relative depths followed by six time offsets | Preserve the original mm and seconds. |

**Important separation.** The [history branch](../guidewire/pipeline/features.py#L83) uses the maximum vessel response over the raw reference and history. It finds the cheapest distance from any selected wire pixel and can cross weak areas at a cost. Keep this branch unchanged. A future comparison could measure progress from independently tracked tips instead. Missing history measurements use the [existing fill rules](../guidewire/geometry/descriptors.py#L71).

**Head for a later controlled test.** No marked crop, ResNet or DINOv2. The [two learned layers](../guidewire/pipeline/evaluate.py#L58) map 38 → 64 → 2 with ReLU and training-only dropout 0.1. Output order is RETRACT, ADVANCE. Use softmax and predict ADVANCE at probability ≥ 0.5. Keep the [original fit](../guidewire/temporal/evaluation.py#L127), seeds 0–2, inverse-frequency weighted cross-entropy, AdamW, learning rate and weight decay both 0.001, batch 32, at most 100 epochs, patience 15 and earliest best validation balanced accuracy.

### 7. Additional measurements to consider

Keep these **outside the 38 inputs** in the first comparison. Compute cheap measurements from the saved paths where possible. Distinguish unavailable measurements from genuine zeros.

| Group | What to record or consider | Decision it informs |
|---|---|---|
| Reliability · first priority | Endpoint offsets, failure type, weaker evidence, changes at 0.35, bridge fraction, angle validity, history accepted | Can the classifier tell strong evidence from a fragile connection? |
| Bends · after path review | Smooth the ordered path and resample by equal arc length. Measure maximum local heading change near the tip, distance to the first substantial turn, total absolute turning and length divided by endpoint distance. Mark too-short paths or zero chord invalid. | Does knowing the next turn add information beyond the initial angle? |
| Branches · later | Distance to the next credible junction, angle to the goal-directed branch versus the wire, cost difference to a genuinely distinct branch | Does the tip appear to follow a competing branch? Adjacent grid routes need not be separate vessels. |
| Motion · later | Compare tip-based progress with the existing nearest-wire progress, explicitly recording missing or unstable tip tracks. | Is the shaft generating apparent progress while the tip moves elsewhere? |

Test reliability as one small group first, then bends only if path quality supports them. Keep the map and router fixed during each feature comparison. Branch extraction and tip tracking are separate experiments.

## Original gallery implementation order

### First deliverable · training-only visual comparison

1. **Start from this branch.** The classifier implementation is `71af31e` and results are at `fa53b8c`. Inspect the donor files read-only with `git show 3fcf156:guidewire/diagnostics/vessel_maps.py` and `git show 3fcf156:guidewire/diagnostics/review_vessels.py`. Reuse the map logic selectively. The earlier gallery defaults to an Appearance tip, uses `read_recent` and imports helpers absent here. The earlier 267-panel gallery compared detectors. It provides no P1–P3 result.
2. **Isolate shared calculations.** In [detect.py](../guidewire/pipeline/detect.py), share the current tip-heading calculation if needed. In [single_frame_geometry.py](../guidewire/diagnostics/single_frame_geometry.py), expose strict trace diagnostics without changing default results. A separate helper can collect the snap status and path. Reuse existing functions for the grid, tracing and angle. Keep the original two-value return contract for existing callers.
3. **Add the comparison helpers.** Adapt `guidewire/diagnostics/vessel_maps.py` for the layered map and thin-line control. Keep P2’s bounded fallback and P3’s local checks separate. Reuse NumPy, SciPy and Torch. Use comparable device settings. Leave alternate detectors, automatic junction extraction and training out of this build.
4. **Build the review command and viewer.** Add `guidewire/diagnostics/review_vessels.py` using the current dataset and detector. Restrict selection to split 0 training. Prefer episodes also in split 1 training to reduce overlap with later validation. Use a fixed seed and one case per distinct episode where possible. Choose cases without looking at actions or successes. Preserve selection order privately. Report later targeted failure samples separately.
5. **Verify with a few invented examples.** Check strict parity against `geometry_from_detection` including the four encoded values. A clean path must be unchanged by P2. A supported short break should bridge. A blocked, long, cross-branch or second break must not. Check no tip, no snap, same-cell and missing-angle outputs. Check that a Y with a backward route suppresses entry, while an unsupported tip facing a ridge 18 px away can show a candidate without changing P2. If only fading removes the tip match, expect uncertainty. One synthetic panel should verify identical tip/goal across columns and layered-map sharing. Run relevant existing detector tests only if shared code changes.

**Run the gallery.** From the updated source root on a Perlmutter compute node with the project environment active, run the five-column CPU comparison. Tran manages allocations. The command reads `DATA_DIR` when set and otherwise uses `$PSCRATCH/CS5470_FinalProject/shorthorizon2`.

```bash
python -m guidewire.diagnostics.review_vessels --count 12 --seed 0 --workers 8
```

The command creates a fresh private directory under `$PSCRATCH` and prints the notebook path. Open it in SSH-connected VS Code and select **Run All**. The notebook uses its saved cache and can reopen without a compute allocation. If widgets are unavailable, set `CASE = 1` in the final cell and run it.

## Training-case viewer

**Goal.** Within a few seconds, Tran should be able to tell whether the tip looks right, what changed between methods and where a recovered path crosses a gap. Generate once and browse the saved results on Perlmutter without a GPU or another extraction.

### One screen per case

Use the existing [remote notebook workflow](LOADER.md#L72). Open the run's review notebook and choose **Run All** once. Start on the first case. Replace the current view in place when navigating. Use this layout with permanent column titles and a shared legend. The example below uses invented values.

```text
Split 0 · Train      [Previous]  03 / 12  [Next]    [Jump]   [All ▾]
Original f6   |   Reference + target   |   [Show history f1 → f6]

C · Current       P1 · Layered       P2 · Gap repair      P3 · Branch / entry
Full overlay      Full overlay       Full overlay         P2 + local evidence
Tip close-up      Same tip zoom      Same tip zoom        Same tip zoom
No path           No path            No path              No path
Tip unmatched     Tip unmatched      No bridge eligible   Candidate 18 px ahead

[Show vessel maps]  [Hide overlays]  [P1 thin-line control]  [Show measurements]
```

- **Keep comparisons aligned.** Use identical framing, brightness and zoom across columns. Center the same native-pixel crop on the shared tip, padding at borders. If the tip is missing, say so and keep the full view. Never present a fallback point as a detected tip.
- **Make every mark identifiable.** Cyan outline and arrow for the wire and heading, a ring for the tip, pink cross for the goal, solid green for the supported path and dashed orange for a bridge. Use labeled endpoint connectors distinct from bridges. Show the reason for no path and use “unavailable” for missing measurements. In P3 use a white dotted projection and numbered hollow markers for entry candidates. Label a reverse route with a back arrow. Keep its supported and bridged portions distinguishable.
- **Keep detail optional.** The map view compares standard and layered responses at one scale and labels the map shared by P1–P3. The history strip shows f1–f6 with depth and time, separate from the reference. Measurements show snap distances, length, heading angle, prior frame used, P3 evidence and warnings. Hide action labels during visual review.
- **Find informative cases fast.** Filter by All, P1 gained or lost a path, P2 bridged, Still no path, P3 possible wrong branch, P3 possible entry or Uncertain. Compare P1 with C and use P2 for final route status. Show counts and stable case numbers.

### Processing outline

```text
Once per run    Fit training mask → choose cases → assign stable display numbers
Per case        Detect once → compute C and layered maps → trace C and P1
                P1 → P2 fallback when eligible
                Local support + map disagreement check + P2 result → P3 overlay
Save privately  Images, overlays and measurements → ordered index + summary
On navigation   Filter index → load selected case → redraw all columns together
```

Parallelize across cases with CPU workers bounded by allocated CPUs. The launcher defaults to eight workers with one Torch thread each. The P3 local check can run alongside tracing. Combine it with P2 when ready. Avoid nested worker pools. Cache the optional P1 control separately. Keep display order independent of completion order. Use a thin output-free notebook template with a private copy in the run directory. If widgets are unavailable, use one page-selection cell with the same saved panels. Avoid a separate web service.

**Done when** Tran can open one file, flip through 12 cases, compare all five columns at full view and close range, inspect the strict and closest-reachable P1 results, toggle the P1 control and reopen the gallery without running the detector. The gallery workflow stops for visual review before using the separate training command.

The gallery uses CPU float32 throughout. The reverse overlay highlights the initial backward section; the fork is left for visual inspection. The entry check uses local direction spread as a conservative ambiguity signal. Projected crossings and genuine branches can look alike, so inspect the original X-rays before judging either signal.

### Review output and decision

The private record keeps the shared tip and goal, ordered paths, settings, map provenance, warnings, measurements and timings. The aggregate summary counts missing tips, snap failures by endpoint, same-cell and disconnected cases, paths gained/lost, measurable angles, prior frames used and bridges attempted/accepted. Include denominators and median/p95 stage times. Keep human judgments separate from automatic counts.

**Review each case in this order.** Mark the tip credible, wrong or uncertain. Then judge each trace plausible, wrong, absent or unreadable. Record wire shortcuts, false branches, visible gaps, masked regions and implausible crossings. Count visually plausible routes over the same readable cases with credible tips. Separately report coverage over all cases and how many were excluded from the visual judgment. A missing line on an unreadable vessel is not evidence of a wrong branch.

- For **P1 versus C**, toggle the overlays off and check faint segments against f6 and the aligned earlier image. Count plausible routes gained, plausible routes lost and new wrong branches. Use the thin-line control to isolate the effect of attenuation. A brighter map alone earns no credit.
- For **P2 versus P1**, count eligible disconnected pairs, accepted bridges and visually plausible rescues. Any clearly wrong shortcut needs review before promotion. If no eligible gaps occur, report the comparison as inconclusive. Check the dominant failure reason before expanding the sample.
- For **P3**, inspect the original image and history first. On apparent overlap, count reverse flags with a visible return to a fork, false flags and uncertain cases. Check for visible reversals the method missed. For unmatched tips, count plausible entries, incorrect nearby branches, ambiguous candidates and absent suggestions. Report each group’s denominator. Never count an entry candidate as a recovered route. If no relevant examples occur, report that limitation.
- **Proceed only with evidence.** A small gallery is a screen. If promising, use a broader training-only comparison to verify paired gains, wrong connections and latency. More connected lines alone do not justify retraining.

## Later classifier comparison

Once the visual review supports a candidate, freeze its settings and compare against the recorded C runs on splits 0 and 1. Keep training and validation separate within each split. Report any overlap between reviewed training episodes and the other split's validation episodes as a limitation. Leave test partitions reserved.

- Verify the original case order, split, detector, feature names and preprocessing before reusing any saved values. Preserve unchanged columns. The current caches omit the polyline, heading and failure reasons, so new tracing needs source images. Write variant-specific caches in a fresh directory keyed by split, window, map, router, settings and revision. Never overwrite baseline caches or use `--reuse-run` to substitute a new feature recipe.
- If the same 38 inputs are used, replace only positions 12–15. Record how many rows actually changed. Fit each distinct candidate with the fixed training settings above. Use saved C metrics as the control. Report per-seed and mean overall accuracy, balanced accuracy, both recalls, confusion counts and persistent ADVANCE misses. Compare against the same baseline failure groups so a rescued case does not silently leave the denominator.
- For timing, select the trained seed by validation BA. Use [the existing protocol](grp1/DETECTOR_PIPELINE.md#paired-architecture-experiments-on-trans-branch) with two warmups, 16 evenly spaced validation cases, one GPU and fresh processing from decoded inputs to action. Include candidate map construction and routing, plus any P3 checks actually used for the decision. Verify zero differences from the corresponding saved decisions. Record median and p95, with separate map and routing times. Shared gallery runtime cannot establish decision latency.
- Prefer a candidate that improves plausible path coverage and ADVANCE recall while preserving RETRACT recall, balanced accuracy and feasible latency. Report tradeoffs per split and keep the baseline if gains are inconclusive. These are development comparisons on small, potentially overlapping sets.

**Original gallery handoff.** Deliver the review command, focused verification and a way to open the gallery. Report what ran locally and what still needs Perlmutter. Keep images, overlays, private records, predictions and weights on Perlmutter. Share aggregate evidence only.

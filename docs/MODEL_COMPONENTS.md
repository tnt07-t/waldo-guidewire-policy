# Model components · Wire tip, vessel paths and ADVANCE errors

**The classifier sees a summary of the path.** A straight approach and a sharp upcoming bend can share the same initial heading. The model has no explicit measure of where the path turns. Even when the tip trace fails, a separate history calculation can report progress.

Scope covers [models A–D and their results](MODEL_ARCHITECTURES.md#four-frame-and-encoder-comparison) at implementation `71af31e`. The label records an inferred operator action. It does not establish the correct vessel branch or the optimal action.

## What reaches the classifier

```text
Full history + unmarked reference + goal coordinates
    ├─ Latest wire and vessel trace ─────────────── 15 numbers
    └─ Wire movement across the history ─────────── 11 numbers
Relative insertion depth + time per frame ───────── 12 or 8 numbers
Optional wire-centered crops of marked goal and f6
    └─ Frozen ResNet-18, 512 values per image ───── 1,024 numbers
                         ↓
       Join inputs → 64 units → ReLU → 10% dropout → 2 scores
                         ↓
       ADVANCE if its probability is at least 0.5, else RETRACT
```

| History | With ResNet | Without ResNet |
|---|---|---|
| Six frames, f1–f6 | A · 1,062 inputs, default | C · 38 inputs |
| Four frames, f3–f6 | B · 1,058 inputs | D · 34 inputs |

All four use X-rays to compute geometry. Only the two linear layers learn. Dropout randomly disables 10% of hidden activations on average during training. The loss gives more weight to the less frequent training class. [Input assembly](../guidewire/pipeline/evaluate.py#L259) · [Training](../guidewire/temporal/evaluation.py#L127)

## Where the tip comes from

**Verified on Perlmutter.** Every checked `cases.jsonl` record and adjacent `metadata.json` matched the [14 documented fields](DATASET.md#case-schema). This covered training and validation on split 0 (267 and 80) and split 1 (271 and 73). The only supplied point is `goal_xy`, the **target**. There was no tip field. The 267 split 0 training folders had no extra files beyond the expected images and metadata. Test partitions stayed reserved.

The [detector](../guidewire/data/wire_localization.py#L463) selects the strongest recurring thin piece in f6 and picks the endpoint farther from the image border. It can pick the wrong end or a different structure even when `missing_tip = 0`.

If the tip is missing, the [pipeline](../guidewire/pipeline/detect.py#L84) uses the wire centroid or, failing that, the frame center for position features. It sets the missing flag and skips the tip-based trace. The `tip_xy` in a [saved geometry cache](../guidewire/pipeline/evaluate.py#L149) is a detector estimate.

Separate sources include [team hand traces](grp1/NNUNET_WIRE_PILOT.md#dataset-503-shared-team-annotations) and a [reported long-horizon package](DATASET.md#independent-tip-and-crop-audit-on-perlmutter) with 68 labeled frames for tip and branch-point checks. The example tip CSV was absent at the documented scratch location. The auxiliary package lookup was inconclusive. Verify availability, episode overlap, frame alignment and coordinate conventions before scoring tips. Keep holdouts reserved.

## What happens when no route is found?

**1. Latest frame, starting at the predicted tip.** The [tracer](../guidewire/diagnostics/single_frame_geometry.py#L186) searches the Frangi vessel map for a connected path. It looks for vessel evidence within 12 pixels of each endpoint. The [15 latest-frame values](../guidewire/pipeline/features.py#L14) include seven wire measurements, four horizontal and vertical offsets to the goal, and these four path measurements.

| Field | Meaning | If no path |
|---|---|---:|
| `route_found` | A path with at least two points exists | 0 |
| `route_length` | Traced length divided by image diagonal | 0 |
| `angle_degrees` | Angle between wire heading and the start of the path, divided by 180 | 0 |
| `angle_missing` | Either direction could not be measured | 1 |

A valid path can still lack an angle. The missing flag distinguishes an unknown angle from perfect alignment. The classifier receives neither the path coordinates nor the reason for failure. A missing path can reflect a faint vessel, a disconnected map or a missed tip. It is not a RETRACT label.

**2. History, starting at any detected wire pixel.** The [history calculation](../guidewire/pipeline/features.py#L83) combines the strongest vessel evidence at each pixel across the unmarked goal and history. It measures the cheapest path to the goal from **any** pixel on each selected wire piece. Crossing weak or absent vessel evidence costs more but remains possible. A shaft pixel can be closer than the tip. This number can therefore improve while the tip trace fails.

| [History inputs](../guidewire/geometry/model.py#L95) | Count | What they measure |
|---|---:|---|
| Distance remaining | 2 | Latest route cost and straight-line distance to the goal |
| Progress | 3 | Route gain over the window and last interval, plus straight-line gain over the window |
| Insertion | 2 | Depth change over each interval |
| Progress relative to insertion | 2 | Route gain divided by absolute depth change in mm plus one |
| Wire evidence | 2 | Latest overlap with vessel evidence and fraction of frames with a detected wire |

[Missing wire detections](../guidewire/geometry/descriptors.py#L71) reuse an earlier distance or the first later one. If all frames lack a wire, fallback distances yield zero apparent progress.

## How often the route fails

**The latest-frame trace failed in most validation cases.** The detector returned a tip on every training and validation case in both windows. Tip accuracy remains unknown. Six-frame models A and C share the same geometry.

| Six-frame validation | No connected route | ADVANCE without route | RETRACT without route | Positive history gain despite no route |
|---|---:|---:|---:|---:|
| Split 0 | 68/80 (85.0%) | 38/46 | 30/34 | 57/68 |
| Split 1 | 56/73 (76.7%) | 30/39 | 26/34 | 40/56 |

Counts come from the saved geometry and crop caches after verifying case order. The four-frame windows had the same validation route counts by class. Six-frame training produced usable traces on just 50/267 and 50/271 cases. A bend feature extracted only from these traces would be missing for most examples.

### ADVANCE recall by route availability

| Split and model | Trace found | No trace | Missed by all three seeds | Mean misses per seed in [0.40, 0.50) / all misses |
|---|---:|---:|---:|---:|
| 0 · A with ResNet | 79.2% | 53.5% | 14/46 | 6.3 / 19.3 |
| 0 · C numeric | 66.7% | 72.8% | 8/46 | 7.0 / 13.0 |
| 1 · A with ResNet | 70.4% | 43.3% | 9/39 | 12.0 / 19.7 |
| 1 · C numeric | 70.4% | 55.6% | 8/39 | 8.7 / 16.0 |

A lost about 26–27 recall points when a trace was unavailable. C showed mixed results. Only 8 and 9 true ADVANCE cases had a trace, so a few cases can shift these means. Missing routes were also common for RETRACT. These results show an association and leave the cause open.

Two other checks help narrow the investigation. The goal fell outside A's crop for 34/46 and 25/39 ADVANCE cases, but recall outside the crop was higher on split 0 and lower on split 1. Last depth increased for 44/46 and 37/39 ADVANCE cases **and** 30/34 and 34/34 RETRACT cases. Past insertion alone poorly separates the next actions.

**Latency.** Across the two splits, A spent a median 2.94–2.96 s on geometry, 1.44–1.61 s on detection, 0.70–0.79 s preparing crops and 4.49–4.60 ms encoding them. The main opportunity is in detection and geometry. [The timer](../guidewire/pipeline/latency.py) measures 16 decoded validation cases per arm. Stage medians need not sum to the total.

## Check the existing data on Perlmutter

Run in a Perlmutter login shell. These checks need no GPU. Keep raw records, coordinates, images and predictions on Perlmutter.

**Check the supplied fields.** This reads only split 0 training records and their adjacent metadata. It prints field names and coverage counts without values. A missing metadata file is a coverage gap.

```bash
python3 - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["PSCRATCH"]) / "CS5470_FinalProject/shorthorizon2"
train = set(json.loads((root / "splits.json").read_text())[0]["train"])
rows, meta = set(), set()
checked = 0
for i, line in enumerate((root / "cases.jsonl").open()):
    if i not in train:
        continue
    row = json.loads(line)
    rows.update(row.keys())
    path = (root / row["paths"][0]).with_name("metadata.json")
    if path.is_file():
        meta.update(json.loads(path.read_text()).keys())
        checked += 1
print("cases.jsonl fields", sorted(rows))
print("metadata.json checked", checked, "of", len(train), "fields", sorted(meta))
PY
```

**Check whether missing paths coincide with missed ADVANCE actions.** Compare A and C first. Replace `frames6` with `frames4` for B and D.

```bash
for report in "$PSCRATCH"/waldo-pipeline/recovery-split[01]-*/frames6/summary.md; do
  echo "$report"
  grep -E '^## ADVANCE|^Mean misses|^\| (missing_tip|route_found|Target |Last depth)' "$report"
done
```

These groups contain true ADVANCE cases only. Compare counts and recall for `route_found yes` and `no` within each split. An absent row means no cases in that group. Groups overlap. Check missing tips, last depth change and crop coverage before attributing errors to the route. The summary also separates misses near the cutoff from cases missed by every seed. [Diagnostic calculation](../guidewire/pipeline/evaluate.py#L334)

## What to try next · proposals only

Start with the [four-column vessel routing plan](VESSEL_ROUTING_PLAN.md). Compare C, P1 and P2 traces with a fixed tip. P3 checks branch direction and possible entry while preserving P2’s path or failure.

1. **Check route reliability first.** On training examples, compare the chosen endpoint with hand marks where available. Count failures to match the tip or goal to a vessel separately from disconnected paths. Keep the failure reason and whether the path disappears or changes when the vessel threshold rises from 0.20 to 0.35. The tracer already checks this. Use separate flags for missing or unmeasurable values.
2. **Test shape on usable traces.** Smooth the path and sample at equal distances to avoid counting grid steps as bends. Start with the largest heading change near the tip, distance to the first substantial bend, and path length divided by straight-line endpoint distance. Mark short or degenerate paths as unavailable. Choose distances and thresholds on training data only.
3. **Compare with C in stages.** Hold splits, seeds, loss and cutoff fixed. Compare C, C plus reliability, then add bend features. Check both recalls, balanced accuracy and decision latency. The current caches lack the path points and warnings. New features require revisiting the trace. Consider competing branches only after checking whether the detected paths are trustworthy.

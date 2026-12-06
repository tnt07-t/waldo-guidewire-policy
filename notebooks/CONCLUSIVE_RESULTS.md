# Conclusive results: the preprocessing flow we are certain of

This file holds only what is settled in the preprocessing flow.
Its source is [the explorations findings](../docs/grp1/PREPROCESSING_EXPLORATIONS_FINDINGS.md) of 2026-12-06, sections 2 to 4, with numbers from [the phase 1 review](../docs/grp1/PREPROCESSING_PHASE1_REVIEW.md) section 6.
Everything still open is tested in [the phase 3 notebook](preprocessing_phase_3.ipynb), and a result moves here only after its numbers are recorded.

## 1. Scope and limits

- All evidence comes from training split 0: 267 cases, 76 episodes.
- The findings call these decisions proposals for the group until agreed.
- The flow is final as a **diagnostic pipeline**.
  Whether cleaned frames, or any channel below, should be the model input is not settled (section 6).
- Aggregates only, following [DATASET.md](../docs/DATASET.md).
  Images, masks, marks and tables stay on Perlmutter.

## 2. The flow at a glance

| Step | What we do | Setting | Code |
|---|---|---|---|
| 1 | Ignore the frame edge | 15 px margin | `fs.edge_mask`, `fs.EDGE_MARGIN` |
| 2 | Mask the fixed overlays with whole boxes | Automatic boxes plus five manual boxes, padded by `SHIFT_PAD = 2` | `ex.overlay_boxes`, `ex.box_mask`, `ip.dilate` |
| 3 | Keep the warning-text box in every episode | `TEXT_PIXELS = 30` is the level that counts as visible text | Manual box `warning text` |
| 4 | Find the cursor only outside the edge and the boxes | `fs.CURSOR` defaults | `fs.ignore_mask` |
| 5 | Refill every ignored pixel from its surroundings | Normalized convolution, sigma 3 | `fs.clean_frame` |
| 6 | Flatten the background | Pixel over its Gaussian blur, sigma 60, with the edge ignored | `fs.flat_channel` |
| 7 | Wire response | 7 px black top-hat, blur 0.7, on the cleaned frame | `fs.wire_response` |
| 8 | Locate the wire piece | `strongest`: the recurring thin piece with the most contrast times length, with no catheter | `ex.relative_stages`, `ex.select_wire` |
| 9 | Vessel filter scale | Frangi `c` from the 0.995 quantile of the Hessian norm | `ex.vessel_response(c_quantile=0.995)` |
| 10 | Dye score, as a ranking inside one episode only | Share of usable pixels with vesselness of at least 0.15, at one fixed `c` | `ex.dye_area` |

Here `fs` is `guidewire/diagnostics/frame_structures.py`, `ex` is `structure_explorations.py` and `ip` is `image_probes.py`.

## 3. Each step, with its evidence

### 3.1 Edge margin

- The margin is 15 px on every side.
- The dark band measured on the mean frame is 14 px on the left, 1 px on the right, 16 px at the top and 13 px at the bottom.
- With the margin, the border no longer responds in the top-hat.

### 3.2 Overlay mask

- The main mask is whole boxes.
  The spread mask (`fs.StaticPixels`, spread of at most 2/255, grown by 2 px) stays as a backup and is the input of the automatic boxes.
- It is built once per split, from the newest history frame of one case per training episode.
- The automatic step gives 8 boxes on split 0, and none is dropped as too large.
- The five manual boxes, as (left, top, right, bottom) in original pixels:

| Box | Coordinates |
|---|---|
| eye | (945, 20, 1026, 84) |
| stopcocks | (900, 210, 1065, 282) |
| circle icon | (1022, 243, 1065, 280) |
| logo | (766, 970, 1065, 1050) |
| warning text | (10, 1005, 475, 1050) |

- Every box is padded by `SHIFT_PAD = 2`.
  The overlay shift between episodes was measured in all 76 episodes: 0 px in 74% and 2 px in 26%, never more.
- With padding the boxes cover 5.83% of the frame.
- Evidence, as medians over 76 episodes of the 99.9th-percentile top-hat response:

| Setup | Near overlays | Elsewhere | Ratio |
|---|---:|---:|---:|
| Phase 1 spread mask | 0.355 | 0.056 | 6.37 |
| Automatic boxes | 0.318 | 0.056 | 5.45 |
| All boxes | 0.037 | 0.056 | 0.70 |

- The response near the overlays falls while the response elsewhere stays fixed, so the gain is real cleaning and not a smaller measurement region.

### 3.3 Warning-text box

- The box is kept in every episode, although text is visible in only 2 of 76.
- In the episodes without text, the frames checked by eye showed minimal anatomy and no wire-like line inside the box.

### 3.4 Cursor rule

- The cursor is a small, compact, near-white blob: gray of at least 0.92, 15 to 800 pixels, at most 48 px wide or tall, grown by 3 px.
- It is searched only outside the edge and the boxes, so it no longer fires on icons and lettering.
- The median is 283 cursor pixels per frame, consistent with one cursor.

### 3.5 Cleaning and flattening

- A cleaned frame is the gray frame with every ignored pixel (edge, boxes, cursor) refilled from its unmasked neighbours.
- Every filter below runs on the cleaned frame and returns zero on ignored pixels.
- Flattening divides the cleaned frame by its Gaussian blur at sigma 60 and scales the result to a mean of 0.5.
  The edge and the overlays are refilled before the blur, so they do not leak into the background estimate.

### 3.6 Wire response

- The response is the 7 px black top-hat of the cleaned frame after a light blur of 0.7 px.
- A 7 px window lights the 3 to 4 px wire and not wider lines.
- The strongest piece built on this response contains the wire in every figure seen.

### 3.7 Wire piece

- The piece is chosen with no catheter: among thin pieces that recur across the six history frames, take the one with the largest total response.
- Thresholds are shares of the frame's 99.9th-percentile response (`ex.RELATIVE_WIRE`: 0.45 high, 0.20 low, width 2 to 6 px, length of at least 20 px).
- Evidence on 19 tune tips: `strongest` is within 10 px on 5, against 1 for phase 1 and 2 each for the two catheter variants.
- In phase 2, wrong-structure errors fell from 6 of 11 (phase 1) to 1 of 11.
- The chosen structure was right in 3 of 3 figures.
- **This locates the piece and not the tip.**
  Which end is the tip is open (section 6).

### 3.8 Vessel filter scale

- The filter is multi-scale Frangi for dark tubes at sigmas 3, 4.5, 6 and 8.
- Its `c` is half the 0.995 quantile of the Hessian norm over usable pixels, in place of half the largest norm.
- This was the largest single gain: goals within 10 px of the mask rose from 9% to 47%, with chance at 5% and 14%.
- Only the scale is settled.
  The mask built on the response is open (section 6).

### 3.9 Dye score, usable with limits

- The score is the share of usable pixels whose vesselness is at least 0.15, at half resolution, with one `c` for the whole dataset (0.0343 on split 0).
- **It ranks frames inside one episode.**
  A blind audit of 30 of the 76 episodes agreed with the score on 95.5% of pairs (63 of 66), and on 22 of 22 comparisons of the lowest against the highest frame.
- It is not a dyed or undyed classifier, and it does not compare frames of different episodes.

## 4. The flow as code

```python
from guidewire.diagnostics import frame_structures as fs
from guidewire.diagnostics import image_probes as ip
from guidewire.diagnostics import structure_explorations as ex

# Once per split: newest_frames holds the newest history frame of one case per training episode.
stats = fs.StaticPixels()
for gray in newest_frames:
    stats.add(gray)
STATIC = stats.mask()
EDGE = fs.edge_mask(STATIC.shape, fs.EDGE_MARGIN)
auto_boxes, _ = ex.overlay_boxes(STATIC, EDGE)
BOXES = ip.dilate(ex.box_mask(STATIC.shape, [*auto_boxes, *MANUAL_BOXES.values()]), 2)  # SHIFT_PAD
STATIC_FINAL = STATIC | BOXES

# Per frame.
gray = ip.gray_array(image)
ignore = fs.ignore_mask(gray, static=STATIC_FINAL, margin=fs.EDGE_MARGIN, cursor=fs.CURSOR)
clean = fs.clean_frame(gray, ignore)
flat = fs.flat_channel(clean, ignore)
response = fs.wire_response(clean, ignore)
vessels = ex.vessel_response(clean, ignore, c_quantile=0.995)
dye = ex.dye_area(clean, ignore, c=DYE_C)  # rank within one episode only

# Per case, over the six cleaned history frames.
stages = ex.relative_stages(cleans, ignores)
piece = ex.select_wire(stages, depths)["seed"]  # the piece, not the tip
```

These settings live in the notebooks.
They are not yet the defaults of `frame_structures.py`, and the model preprocessors in `guidewire/data/preprocessing.py` do not apply them.
Integrating them is step 5 of the findings and row 8 of review section 7.1.

## 5. What we are certain we are not doing

| Dropped | Reason |
|---|---|
| Phase 1 wire rule and catheter anchoring (`clean + dye`, two-sided catheter) | Right on 1 to 2 of 19 tune tips; the detector sits on bone and misses the real catheter |
| `+ depth` and `+ depth + extend` piece choice | No gain on 19 tips (4 of 19), and more wrong-structure errors in phase 2 (5 against 1 of 11) |
| Border rule for choosing the tip end | Picks the end farther from the frame edge, which is unrelated to the wire |
| Global dye cutoff (0.061) as a dyed or undyed classifier | No valley in the histogram; wrong on borderline frames in both directions |
| Goal-centred crop as the only image input | Holds about 18% of marked tips at 512 px and about 51% at 768 px |
| Predicted-tip survey as crop evidence | Superseded by the hand marks |
| Phase 1 spread threshold as the main overlay mask | Leaves most overlay outlines unmasked |

`+ extend` is dropped unless the full tune set says otherwise (4 of 19 against 5 of 19 for `strongest`).
The "no wire" answer is deprioritized, because 49 of the 50 planned cases have a visible tip.
The difference channel stays deferred.

## 6. Not settled, so not in the flow

Each row is tested in [the phase 3 notebook](preprocessing_phase_3.ipynb).

| Open item | Notebook section |
|---|---|
| Marking convention of the hand marks, which every tip result depends on | 3 |
| Tip end rule, and cutting pieces that overrun into a vessel | 4 |
| Vessel mask variant and the subtraction reference | 6 |
| Crop design: goal crop plus context, or plus a wire-centred crop | 7, 10 |
| Whether true tip-to-goal geometry predicts the label at all | 8 |
| Model input: no image input has been shown to beat metadata alone | 10 |

## 7. Points to check before freezing the code defaults

- **Top band and margin.**
  The dark band at the top measured 16 px, one more than the 15 px margin.
  The findings keep the margin as final, and the padded boxes do not cover the top edge.
- **"Flattened" in the wire response.**
  The findings describe the wire response as a top-hat on the flattened, cleaned frame.
  In the code the top-hat runs on the cleaned frame, and flattening is a separate channel.
  This file follows the code.
- **Cursor pixels.**
  The median of 283 px and the phase 2 mean of about 736 px differ, so a minority of frames holds far more cursor pixels.
  The rule is final, and the worst frames are inspected in section 1b of the phase 3 notebook.
- **The boxes hide some real anatomy.**
  In one figure a tube appears to pass under two of them, so any tracing that follows a tube must expect gaps there.

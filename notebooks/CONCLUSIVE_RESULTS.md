# Conclusive results: the final preprocessing

This file is the final record of the preprocessing work on training split 0.
It holds the flow we keep, the evidence for each step, and the decision on every item that was open.
Its sources are [the explorations findings](../docs/grp1/PREPROCESSING_EXPLORATIONS_FINDINGS.md) of 2026-12-06, [the phase 1 review](../docs/grp1/PREPROCESSING_PHASE1_REVIEW.md) section 6, and the owner-run output of [the phase 3 notebook](preprocessing_phase_3.ipynb) from the same day.
The phase 3 numbers are recorded here directly.
Where this file disagrees with the findings, this file is the newer reading.

## 1. Verdict

- **The cleaning flow is final and unchanged.**
  Phase 3 changed no setting in section 3.
- **It stays a diagnostic pipeline.**
  No preprocessing output becomes a model input, because no image input beat metadata alone with an interval that excludes zero (section 5.7).
- **The wire piece is located, and the tip is not.**
  An end of the chosen piece is within 25 px of the marked tip on 20 of 30 tune cases, but every end rule then picks the right end only 8 to 10 times (section 5.2).
- **The dye score ranks frames inside one episode, and does nothing else** (section 5.3).
- **Tip, vessel and crop work stops.**
  True tip-to-goal geometry was not shown to beat metadata, and a crop centred on the wire added nothing to the probe (sections 5.5 and 5.7).
- **What is left is not research.**
  It is moving the settings into the code defaults (section 8) and closing the gaps in the record (section 9).

## 2. Scope and limits

- All evidence comes from training split 0: 267 cases, 76 episodes.
  Validation was not read in phase 3.
- The hand marks cover 50 planned cases, one per episode, and 49 have a visible tip.
  That is 30 tune tips (13 RETRACT, 17 ADVANCE) and 19 holdout tips (6 RETRACT, 13 ADVANCE).
  All 30 tune marks have two or more points.
- Counts are small.
  One or two cases of 30 mean nothing, so shares carry Wilson intervals and probe scores carry bootstrap intervals.
- The decisions are proposals for the group until agreed.
- Aggregates only, following [DATASET.md](../docs/DATASET.md).
  Images, masks, marks and tables stay on Perlmutter.

## 3. The flow at a glance

| Step | What we do | Setting | Code |
|---|---|---|---|
| 1 | Ignore the frame edge | 15 px margin | `fs.edge_mask`, `fs.EDGE_MARGIN` |
| 2 | Mask the fixed overlays with whole boxes | Automatic boxes plus five manual boxes, padded by `SHIFT_PAD = 2` | `ex.overlay_boxes`, `ex.box_mask`, `ip.dilate` |
| 3 | Keep the warning-text box in every episode | `TEXT_PIXELS = 30` is the level that counts as visible text | Manual box `warning text` |
| 4 | Find the cursor only outside the edge and the boxes | `fs.CURSOR` defaults | `fs.ignore_mask` |
| 5 | Refill every ignored pixel from its surroundings | Normalized convolution, sigma 3 | `fs.clean_frame` |
| 6 | Flatten the background | Pixel over its Gaussian blur, sigma 60, with the edge ignored | `fs.flat_channel` |
| 7 | Wire response | 7 px black top-hat, blur 0.7, on the cleaned frame | `fs.wire_response` |
| 8 | Locate the wire piece, not its tip | `strongest`: the recurring thin piece with the most contrast times length, with no catheter | `ex.relative_stages`, `ex.select_wire` |
| 9 | Vessel filter scale | Frangi `c` from the 0.995 quantile of the Hessian norm | `ex.vessel_response(c_quantile=0.995)` |
| 10 | Dye score, as a ranking inside one episode only | Share of usable pixels with vesselness of at least 0.15, at one fixed `c` | `ex.dye_area` |

Here `fs` is `guidewire/diagnostics/frame_structures.py`, `ex` is `structure_explorations.py` and `ip` is `image_probes.py`.

## 4. Each step, with its evidence

### 4.1 Edge margin

- The margin is 15 px on every side.
- The dark band measured on the mean frame is 14 px on the left, 1 px on the right, 16 px at the top and 13 px at the bottom.
- With the margin, the border no longer responds in the top-hat.

### 4.2 Overlay mask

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
- The padding does not move the wire.
  On the 30 tune tips the tip tables with and without it are identical, and 0 of 30 `strongest` tips move by more than 10 px.

### 4.3 Warning-text box

- The box is kept in every episode, although text is visible in only 2 of 76.
- In the episodes without text, the frames checked by eye showed minimal anatomy and no wire-like line inside the box.

### 4.4 Cursor rule

- The cursor is a small, compact, near-white blob: gray of at least 0.92, 15 to 800 pixels, at most 48 px wide or tall, grown by 3 px.
- It is searched only outside the edge and the boxes, so it no longer fires on icons and lettering.
- The median is 283 cursor pixels per frame, consistent with one cursor.

### 4.5 Cleaning and flattening

- A cleaned frame is the gray frame with every ignored pixel (edge, boxes, cursor) refilled from its unmasked neighbours.
- Every filter below runs on the cleaned frame and returns zero on ignored pixels.
- Flattening divides the cleaned frame by its Gaussian blur at sigma 60 and scales the result to a mean of 0.5.
  The edge and the overlays are refilled before the blur, so they do not leak into the background estimate.

### 4.6 Wire response

- The response is the 7 px black top-hat of the cleaned frame after a light blur of 0.7 px.
- A 7 px window lights the 3 to 4 px wire and not wider lines.
- The strongest piece built on this response contains the wire in every figure seen.

### 4.7 Wire piece

- The piece is chosen with no catheter: among thin pieces that recur across the six history frames, take the one with the largest total response.
- Thresholds are shares of the frame's 99.9th-percentile response (`ex.RELATIVE_WIRE`: 0.45 high, 0.20 low, width 2 to 6 px, length of at least 20 px).
- A piece is found in all 267 training cases.
- On the 30 tune tips, an end of the piece is within 25 px of the marked tip on 20 (67% [49%-81%]), and the piece is on the wrong structure on 3.
- Its midpoint is a median of 83 px from the marked tip, and within 224 px of it on 27 of 30 (90% [74%-97%]).
- Earlier evidence against the catheter rules: on 19 marked tips `strongest` was within 10 px on 5, against 1 for phase 1 and 2 each for the two catheter variants (section 9.1 covers which 19 tips these were).
  In phase 2, wrong-structure errors fell from 6 of 11 (phase 1) to 1 of 11.
- **This locates the piece and not the tip.**
  The tip the function returns is right on about 3 cases in 10 and must not be used as a tip (section 5.2).

### 4.8 Vessel filter scale

- The filter is multi-scale Frangi for dark tubes at sigmas 3, 4.5, 6 and 8.
- Its `c` is half the 0.995 quantile of the Hessian norm over usable pixels, in place of half the largest norm.
- This was the largest single gain: goals within 10 px of the mask rose from 9% to 47%, with chance at 5% and 14%.
- Only the scale is settled.
  The mask built on the response is closed without a choice (section 7).

### 4.9 Dye score, usable with limits

- The score is the share of usable pixels whose vesselness is at least 0.15, at half resolution, with one `c` for the whole dataset (0.0343 on split 0).
- **It ranks frames inside one episode.**
  A blind audit of 30 of the 76 episodes agreed with the score on 95.5% of pairs (63 of 66), and on 22 of 22 comparisons of the lowest against the highest frame.
- It does not compare frames of different episodes: 62% of the variance of the log score lies between episodes (section 5.3).
- It is not a dyed or undyed classifier, with a global cutoff or with a cutoff on the excess over the episode's lowest frame.

## 5. Phase 3: how each open item closed

### 5.1 Marking convention

The marks are ordered tip first.
Two automatic readings were taken at both marked ends of the 30 tune marks.

| | Marked tip stops cleanly | Marked tip continues | Similar | All |
|---|---:|---:|---:|---:|
| Marked tip moves with depth | 2 | 4 | 6 | 12 |
| Other end moves with depth | 2 | 6 | 0 | 8 |
| Depth unclear | 4 | 4 | 2 | 10 |
| All | 8 | 14 | 8 | 30 |

- **Depth does not confirm the convention, and does not refute it.**
  The marked tip is the end that moves with depth in 12 of the 20 decided cases (60% [39%-78%]), and the interval includes 50%.
  Depth changed by at least 1 mm in all 30 cases, so the 10 unclear cases are not explained by a still wire.
- **The top-hat response continues past the marked tip more often than it stops.**
  It continues in 14 cases and stops cleanly in 8.
- **Both cues were given the true wire ends, and neither finds the marked tip.**
  Depth points at the marked tip 12 times and at the other end 8 times, and continuation points at it 8 times and at the other end 14 times.
  This bounds what the depth-end and clean-stop rules of section 5.2 can do, whatever piece they start from.
- A reading that fits the clean-stop count, not tested: the dark piece is the wire's dense end section, its tip lies in a dyed vessel that carries on, and its other end fades into the faint wire body.
- The convention was accepted by eye.
  The holdout cell ran, and the notebook allows that only with `CONVENTION_OK = True`.
  The judged counts were not supplied (section 9.3).

### 5.2 Tip rules on the full tune set

Every variant starts from the strongest piece.
The table is on the 30 tune tips, and `right` is within 25 px.

| Variant | Median px | Within 10 px | Within 25 px | Wrong end | Past or short of tip | Wrong structure | Right, RETRACT (of 13) | Right, ADVANCE (of 17) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strongest | 145 | 8 | 9 | 11 | 7 | 3 | 2 | 7 |
| strongest, depth end | 134 | 7 | 10 | 10 | 7 | 3 | 4 | 6 |
| strongest, clean stop | 171 | 4 | 8 | 12 | 7 | 3 | 3 | 5 |
| + extend | 161 | 7 | 8 | 12 | 7 | 3 | 1 | 7 |
| cut, cut end | 170 | 9 | 10 | 15 | 2 | 3 | 6 | 4 |
| cut, clean stop | 164 | 9 | 10 | 15 | 2 | 3 | 5 | 5 |
| bound: nearer end of the strongest piece | 11 | 13 | 20 | - | - | - | - | - |
| bound: nearer end after the cut | 5 | 21 | 25 | - | - | - | - | - |

No variant returned a missing tip.

- **No end rule separates from another.**
  All six are right on 8 to 10 of 30 (27% to 33%, each interval about 14% to 51%).
- **End choice is a coin flip.**
  The piece has an end at the marked tip on 20 of 30 cases, and the four variants without a cut pick that end on 8 to 10 of those 20.
- **Errors are still all-or-nothing.**
  Only 1 of 30 `strongest` tips lies between 10 and 25 px from the mark.
- **The clean-stop lead of phase 2 did not hold.**
  It was right on 7 of 11 tips there, and is right on 8 of 30 here, with the fewest tips within 10 px of any row (4).
- **`+ extend` is dropped for good**: 8 of 30 against 9 of 30 for `strongest`.

The overrun cut splits a piece where its top-hat response drops and stays low.
It cut 146 of 267 pieces (55% [49%-61%]), and 20 of the 30 tune pieces.
Its settings (`drop` 0.5, `min_run` 16) are starting values and were not tuned.

| Change on the 20 cut tune cases, from `strongest, clean stop` | cut, cut end | cut, clean stop |
|---|---:|---:|
| Past or short of tip to right | 5 | 0 |
| Wrong end to right | 1 | 2 |
| Right to wrong end | 4 | 0 |
| Past or short of tip to wrong end | 0 | 5 |
| Unchanged | 10 | 13 |

- **The cut finds the tip position, and the end rules then waste it.**
  With the cut, an end is within 25 px of the mark on 25 of 30 (83% [66%-93%]) against 20 of 30 without, and overruns fall from 7 to 2.
  The rules still choose the wrong end on 15 of 30, so the count of right tips moves only from 8 to 10.
- **The cut cannot tell a vessel beyond the tip from a faint wire body behind the dark segment.**
  Read as the tip, it fixes 5 overruns and breaks 4 right tips.
  Read with clean stop, the same 5 overruns all turn into wrong ends.

The choice was locked as `strongest`, and the holdout was scored once.

| Set | n | Median px | Within 10 px | Within 25 px | Wrong end | Past or short of tip | Wrong structure |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tune | 30 | 145 | 8 | 9 (30% [17%-48%]) | 11 | 7 | 3 |
| Holdout | 19 | 204 | 5 | 5 (26% [12%-49%]) | 8 | 4 | 2 |

**Decision.**
`strongest` stays as the piece locator, and no tip rule is adopted.
The cut is not adopted either: it is the first thing to tune if tip work ever resumes, together with an end cue that neither depth nor continuation provides.
Section 9.1 covers a caveat on the holdout line.

### 5.3 Dye score

The recorded lines, on the final cleaning:

| Quantity | Value |
|---|---|
| `c`, global cutoff, Otsu separation | 0.0343, 0.0610, 0.70 |
| History scores, 5% / 50% / 95% | 0.0414 / 0.0664 / 0.0879 |
| History frames within 12% of the cutoff | 31.3% |
| History frames above the cutoff | 60.9% |
| History frames the phase 1 rule calls dyed | 0.0% |
| Cases with every frame above / none / mixed | 37.5% / 19.1% / 43.4% |
| Episodes with every frame above / none / mixed | 16 / 15 / 45 of 76 |
| Distinct goals above the cutoff | 77.6% of 76 |
| Goal above and newest frame below / the reverse | 21.3% / 0.0% of cases |

The floor reading, tested:

| Quantity | n | Valley depth | Smaller side | Otsu separation |
|---|---:|---:|---:|---:|
| History score | 1602 | 0.00 | 0% | 0.70 |
| History excess over the episode's lowest frame | 1525 | 0.19, at 0.0023 | 11% | 0.76 |
| Goal excess over the episode's lowest frame | 267 | 0.00 | 0% | 0.61 |

Valley depth is 0 for one group and near 1 for two separated groups.

- **The score is mostly an episode floor.**
  62% of the variance of the log score lies between episodes, and 70% between cases.
- **The excess over the floor has no usable valley either.**
  Its histogram is one mass with a long, flat lower tail, and the valley found is shallow (0.19) with 11% of frames below it.
- **The global cutoff stays dropped.**
  The raw score has no valley, and almost a third of the frames lie within 12% of the cutoff.
- **The phase 1 rule is dropped on its own numbers.**
  It calls no history frame dyed.
- **Goal frames are more dyed than the history.**
  Every goal scores above its episode's lowest history frame, by a median of 0.56 times that floor.

**Decision.**
The score is final as a ranking inside one episode, and no dyed or undyed label is derived from it.

### 5.4 Crop coverage

Marked tip to goal, as Chebyshev distance on the 49 visible tips:

| Label | n | 10% | 50% | 90% |
|---|---:|---:|---:|---:|
| RETRACT | 19 | 248 px | 369 px | 700 px |
| ADVANCE | 30 | 156 px | 332 px | 537 px |

- A goal-centred crop needs 575 px of reach to hold 90% of the tips, which is a 1213 px crop on a 1065 x 1050 frame.
- The 768 px rule of review 7.4 fails: the lower bound of its coverage is 37%, where the rule asks for 90%.

Tips held on the 30 tune cases, with a 32 px inner margin.
The wire-centred crop is centred on the midpoint of the strongest piece.

| Crop centre | Label | 256 | 512 | 768 | 1024 |
|---|---|---:|---:|---:|---:|
| Goal | all | 1 of 30 | 5 of 30 | 17 of 30 | 23 of 30 |
| Goal | RETRACT | 1 of 13 | 1 of 13 | 6 of 13 | 9 of 13 |
| Goal | ADVANCE | 0 of 17 | 4 of 17 | 11 of 17 | 14 of 17 |
| Wire midpoint | all | 21 of 30 | 27 of 30 | 28 of 30 | 28 of 30 |
| Wire midpoint | RETRACT | 11 of 13 | 13 of 13 | 13 of 13 | 13 of 13 |
| Wire midpoint | ADVANCE | 10 of 17 | 14 of 17 | 15 of 17 | 15 of 17 |
| Either | all | 21 of 30 | 28 of 30 | 29 of 30 | 29 of 30 |

- **A wire-centred 512 crop holds the tip where a goal crop does not**: 90% [74%-97%] against 17% [7%-34%].
- It does this without any tip rule, because it needs only the piece.
- It did not help the probe (section 5.7), so it is recorded as a working diagnostic and not as a model input.

Do tips repeat across episodes?

| Points, one per episode | Another within 10 px | Another within 25 px |
|---|---:|---:|
| Hand marks, tune and holdout | 2 of 49 | 15 of 49 |
| Goals of the same cases | 2 of 49 | 12 of 49 |
| Hand marks, tune | 2 of 30 | 4 of 30 |
| `strongest` tip, tune | 0 of 30 | 8 of 30 |
| `strongest` midpoint, tune | 0 of 30 | 2 of 30 |

- Marked tips rarely repeat within 10 px (4% [1%-14%]).
- On the tune cases, `strongest` tips repeat within 10 px on 0 of 30 against 2 of 30 for the marks, and within 25 px on 8 against 4.
  No difference can be read at this size.
- Over all training cases, 80 of 267 `strongest` tips (30% [25%-36%]) have another episode's tip within 10 px.
  That set is about five times denser than the marks, so the two rates cannot be compared, and the question of real repeated positions against one fixed structure stays unanswered.
- The cluster just outside the 768 limit is not there.
  4 of 49 marks lie 355 to 370 px from the goal, and none of them has another tip within 25 px.

### 5.5 Oracle test: does true geometry beat metadata?

The label is fitted from the hand-marked tip-to-goal offset on the 49 marked cases (19 RETRACT, 30 ADVANCE).
Balanced accuracy is pooled over out-of-fold predictions of 50 reshuffled five-fold runs at `C = 1.0`, as set in the notebook.

| Input | Features | Pooled BA, 95% | Against metadata, 95% |
|---|---:|---|---|
| metadata (six depths, six offsets) | 12 | 0.545 [0.430, 0.666] | - |
| depth trend | 2 | 0.392 [0.340, 0.443] | -0.153 [-0.279, -0.025] |
| true offset | 3 | 0.575 [0.448, 0.698] | +0.030 [-0.160, +0.203] |
| true offset + depth trend | 5 | 0.560 [0.443, 0.673] | +0.015 [-0.159, +0.180] |
| true offset + heading + depth trend | 7 | 0.496 [0.385, 0.608] | -0.049 [-0.226, +0.116] |
| true offset + metadata | 15 | 0.604 [0.491, 0.708] | +0.059 [-0.036, +0.154] |
| other marked end + depth trend | 5 | 0.336 [0.286, 0.390] | -0.209 [-0.328, -0.088] |
| shuffled offset + depth trend, five seeds | 5 | 0.322 to 0.553, mean 0.425 | -0.224 to +0.008 |

- **True geometry is not shown to beat metadata.**
  The planned row gives +0.015 [-0.159, +0.180], and the best geometry row +0.059 [-0.036, +0.154].
- **It is not above its own control.**
  Two of the five shuffled seeds reach 0.522 and 0.553, against 0.560 and 0.575 for the true offset.
- **The test is weak at 49 cases.**
  The intervals span about 0.17 on each side, and inputs without information land anywhere from 0.32 to 0.55.
  Three of the five shuffled rows lie below 0.4, so 0.5 is not the chance level of this table.
- The other marked end scores 0.336, inside the shuffled range.
  That is a hint that the marked tip carries more than the other end, and it cannot be separated from the spread of the shuffles.

**Decision.**
Under the rule set before the run, the test does not pass, and the tip and vessel work stops.
This is an absence of evidence at 49 cases, not a proof that geometry is useless.

### 5.6 Segmenter

Five folds inside the 30 tune marks, 1500 steps each.
The loss fell from between 0.15 and 0.29 to between 0.055 and 0.066.

| Method | Median px | Within 10 px | Within 25 px |
|---|---:|---:|---:|
| segmenter, brightest tip pixel | 172 | 5 of 30 | 5 of 30 |
| segmenter, tip on the predicted piece | 167 | 6 of 30 | 7 of 30 |
| bound: nearer end of the predicted piece | 7 | 19 of 30 | 26 of 30 |
| rule: `strongest` | 145 | 8 of 30 | 9 of 30 |

- **The segmenter finds the piece and not the end, like the rules.**
  Its predicted piece has an end within 25 px of the mark on 26 of 30, more than the 20 of 30 of the strongest piece and about the 25 of 30 after the cut.
- Its chosen tip is right on 5 to 7 of 30, which is no better than the rule.
- Tying the tip to the piece moves 5 of 30 tips by more than 25 px and gains 2 right tips.
- The rule row is flattered, because the rule was selected on these marks.

**Decision.**
The segmenter is not adopted.

### 5.7 Does any input beat metadata?

Frozen ResNet-18 inside the training partition: 267 cases, 76 episodes, 20 reshuffled five-fold runs on episode folds, `C = 0.1`.
Predictions are pooled out of fold, intervals resample whole episodes, and differences are paired on the same folds and cases.
Every crop is raw, and uses the newest history frame and the goal unless the row says otherwise.

| Input | Pooled BA, 95% | Against crop 512, 95% | Against metadata, 95% |
|---|---|---|---|
| metadata only | 0.553 [0.494, 0.619] | -0.051 [-0.119, +0.022] | - |
| full frame (marked goal) | 0.477 [0.427, 0.523] | -0.126 [-0.181, -0.076] | -0.076 [-0.160, -0.000] |
| crop 512 | 0.603 [0.557, 0.647] | - | +0.051 [-0.022, +0.119] |
| crop 768 | 0.541 [0.495, 0.590] | -0.062 [-0.123, -0.003] | -0.011 [-0.087, +0.062] |
| context only | 0.478 [0.431, 0.524] | -0.125 [-0.195, -0.063] | -0.075 [-0.161, +0.007] |
| crop 512 + context | 0.546 [0.508, 0.585] | -0.057 [-0.094, -0.021] | -0.006 [-0.080, +0.059] |
| wire-centred 512 | 0.542 [0.493, 0.590] | -0.061 [-0.126, +0.007] | -0.010 [-0.097, +0.071] |
| crop 512 + wire-centred 512 | 0.589 [0.542, 0.636] | -0.014 [-0.055, +0.027] | +0.037 [-0.044, +0.116] |
| random-centre control, five seeds | 0.468 to 0.521, mean 0.507 | -0.135 to -0.083, every interval below zero | -0.084 to -0.032 |
| crop 512, goal only | 0.531 [0.488, 0.575] | -0.072 [-0.117, -0.030] | -0.022 [-0.098, +0.050] |
| crop 512, newest frame only | 0.567 [0.526, 0.613] | -0.036 [-0.076, +0.007] | +0.015 [-0.064, +0.091] |
| crop 512 + metadata | 0.613 [0.566, 0.656] | +0.009 [-0.010, +0.028] | +0.060 [-0.007, +0.123] |

Fold noise is 0.018 to 0.030 for every row.
On the original five folds the mode split gives 0.597 for newest frame plus goal, 0.513 for the goal only and 0.554 for the newest frame only.

| `C` | Crop 512 against metadata | Crop 512 against full frame |
|---|---|---|
| 0.01 | +0.049 [-0.017, +0.119] | +0.123 [+0.072, +0.180] |
| 0.1 | +0.051 [-0.022, +0.119] | +0.126 [+0.076, +0.181] |
| 1.0 | +0.061 [-0.007, +0.127] | +0.128 [+0.078, +0.181] |

- **No input beats metadata with an interval that excludes zero.**
  The closest are crop 512 plus metadata at +0.060 [-0.007, +0.123] and crop 512 at +0.051 [-0.022, +0.119], at every `C`.
- **The raw goal crop is the best image input, and its position matters.**
  It beats the full frame, the context view and all five random-centre controls, which sit at chance (mean 0.507).
- **The signal is at the goal and not at the wire.**
  The wire-centred crop holds the tip on 90% of tune cases and scores 0.542, and adding it to the goal crop changes nothing (-0.014 [-0.055, +0.027]).
- **More context does not help.**
  Crop 768 and crop 512 plus context both score below crop 512.
- **The goal frame alone is not enough.**
  It scores 0.072 below the pair, with an interval that excludes zero, so the newest frame adds something.
- Limits of this table:
  - Every number is inside the training partition.
  - Crop 512 was already the row selected on these cases, and its one validation reading went the other way: 0.506 against 0.547 for the full frame ([CNN.md](../docs/grp1/CNN.md)).
  - Seventeen rows are compared, so intervals that only just exclude zero (crop 768, and full frame against metadata) should not be leaned on.
  - The encoder is frozen and pools globally, so this shows what the probe can use and not what a trained encoder could read from a 3 to 4 px wire.
  - The full frame uses the marked goal and the crops the unmarked one, so that row differs in more than the crop.

**Decision.**
`INPUT_CHOICE` stays unset, and preprocessing adds nothing to the model input.
The one candidate it hands to modelling is the raw goal-centred 512 crop of the newest frame and the goal, with metadata.
That is the existing `WirePreprocessor(512)`, so it needs no new code.

## 6. The flow as code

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
Integrating them is step 5 of the findings and row 8 of review section 7.1, and it is the only preprocessing work left.

## 7. Everything outside the flow

Nothing is open.
Each row is dropped, or closed without being adopted.

| Item | Decision | Reason |
|---|---|---|
| Phase 1 wire rule and catheter anchoring (`clean + dye`, two-sided catheter) | Dropped | Right on 1 to 2 of 19 marked tips; the detector sits on bone and misses the real catheter |
| `+ depth` and `+ depth + extend` piece choice | Dropped | No gain on 19 tips (4 of 19), and more wrong-structure errors in phase 2 (5 against 1 of 11) |
| `+ extend` | Dropped | 8 of 30 against 9 of 30 for `strongest` |
| Tip end rules: border, depth end, clean stop | Not adopted | 8 to 10 of 30 right, a coin flip on the 20 pieces that have an end at the tip |
| Overrun cut | Not adopted | Raises the bound from 20 to 25 of 30, but right tips only from 8 to 10; untuned |
| Segmenter | Not adopted | 5 to 7 of 30 right against 9 of 30 for the rule |
| Marking convention | Accepted by eye | Neither automatic cue confirms or refutes it (60% [39%-78%] by depth) |
| Global dye cutoff (0.061) and the phase 1 dye rule | Dropped | No valley; the phase 1 rule calls no frame dyed |
| Cutoff on the excess over the episode's lowest frame | Dropped | Valley depth 0.19 with 11% on the smaller side |
| Vessel mask variant and subtraction reference | Closed without a choice | The oracle test did not pass, and the mask fed only diagnostics; the section 6 output was not supplied |
| Goal-centred crop as the way to see the tip | Dropped | Holds 5 of 30 tune tips at 512 px and 17 of 30 at 768 px; on all 49 marks the 768 lower bound is 37% |
| Wire-centred crop, context view, crop 768 as model input | Not adopted | None improves on crop 512 in the probe |
| Cleaned frames and the top-hat channel as model input | Not adopted, untested with a trained encoder | No gain in the frozen probe (0.569 and 0.558 against 0.597); a fair test is a modelling task |
| Predicted-tip survey as crop evidence | Dropped | Superseded by the hand marks |
| Phase 1 spread threshold as the main overlay mask | Dropped | Leaves most overlay outlines unmasked |
| "No wire" answer | Dropped | 49 of the 50 planned cases have a visible tip, and a piece is found in 267 of 267 cases |
| Difference channel | Deferred, outside preprocessing | No new evidence |
| Edits, transplants, occlusion tests, matched control crops | Closed as not needed | They depended on a tip or vessel choice, and the oracle test did not pass |

## 8. Before freezing the code defaults

- **Top band and margin.**
  The dark band at the top measured 16 px, one more than the 15 px margin.
  The findings keep the margin as final, and the padded boxes do not cover the top edge.
- **"Flattened" in the wire response.**
  The findings describe the wire response as a top-hat on the flattened, cleaned frame.
  In the code the top-hat runs on the cleaned frame, and flattening is a separate channel.
  This file follows the code.
- **Cursor pixels.**
  The median of 283 px and the phase 2 mean of about 736 px differ, so a minority of frames holds far more cursor pixels.
  The rule is final, but the check of the worst frame in section 1b of the phase 3 notebook was not reported (section 9.3).
- **The boxes hide some real anatomy.**
  In one figure a tube appears to pass under two of them, so any tracing that follows a tube must expect gaps there.
- **Do not expose the tip.**
  `ex.select_wire` returns a tip next to the piece, and section 5.2 shows it is right on about 3 cases in 10.
  A frozen default should return the piece and its midpoint only.

## 9. Gaps in the record

### 9.1 The holdout was most likely read before phase 3

- The holdout line of section 5.2 is n 19, median 204 px, 5 within 10 px and 5 within 25 px.
- The explorations table recorded as "19 tune tips" has the same four numbers for `strongest`.
- 19 is the number of visible holdout tips, and the tune set had at least 20 tips by then, because the segmenter section of the same run needs 20.
- The explorations notebook prints the same table for the holdout when `EVALUATE_HOLDOUT` is set.
- So that table was most likely the holdout table, and the comparison that dropped the catheter and depth variants was read on holdout cases.
- To confirm on Perlmutter, rerun explorations section 4a on the current marks: the tune table must show n 30.
- The effect on this file is small.
  `strongest` is the baseline and has no fitted setting, the phase 1 rule also failed on the phase 2 tune marks (6 of 11 on the wrong structure), and no tip rule is adopted on the strength of the holdout.
  The holdout line is still a second look and not a first one.

### 9.2 The phase 2 table on 11 tune tips is superseded

- Phase 2 recorded `strongest` at 1 within 10 px and 4 within 25 px on 11 tune tips, so 3 tips between 10 and 25 px.
- The full tune set, which contains those cases, has 1 of 30 in that band.
- The padding is ruled out as the cause (section 4.2), so the marks or the code changed after that table.
- With section 9.1, this accounts for the first two inconsistencies listed in findings section 9.
  The third, on cursor pixels, stays open (section 9.3).

### 9.3 Output that was not supplied

| Notebook section | Missing | Consequence |
|---|---|---|
| 1b | Cursor quantiles, blob shares, judgement of the worst frame | The cursor rule is final on the earlier evidence only |
| 2 | The mark table by role and label | The counts in section 2 are rebuilt from the other tables |
| 3 | The judged counts and the value of `CONVENTION_OK` | The convention is recorded as accepted because the holdout ran |
| 5b | The judgement of the frames nearest the excess cutoff | The excess cutoff is dropped on the histogram alone |
| 6 | Everything: view check, both vessel tables, removed-pixel judgements | No vessel mask is chosen |
| 7a | The pooled coverage rows by label | Only the 768 lower bound of 37% is recorded for the 49 marks |
| 8 | The header line with the case counts, the repeats and `C` | Those values are read from the notebook's constants |

None of these blocks the verdict.
Sections 1b and 6 are the two worth pasting in if the numbers still exist.

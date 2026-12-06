# Preprocessing phase 1 and follow-up experiments

This review covers training split 0 in [the phase 1 notebook](../../notebooks/preprocessing_phase_1.ipynb), [the explorations notebook](../../notebooks/preprocessing_explorations.ipynb) and [the phase 2 notebook](../../notebooks/preprocessing_phase_2.ipynb). Sections 2–5 preserve the phase 1 evidence. Section 6 records the follow-up results (explorations, then phase 2), and section 7 sets out the next comparisons. Only aggregate results and qualitative observations are included, following [DATASET.md](../DATASET.md).

The 2026-12-06 rerun of the explorations notebook, with the resulting decisions and remaining work, is in [PREPROCESSING_EXPLORATIONS_FINDINGS.md](PREPROCESSING_EXPLORATIONS_FINDINGS.md); where the two disagree, that note is newer.

## 1. Summary

| Question | What the evidence supports | Next decision |
|---|---|---|
| H1. Can we remove overlays without losing the wire? | Keep flattening, the edge margin, `SHIFT_PAD = 2` and the 7 px top-hat. Prefer **all boxes**: phase 2 leftover ratio 6.34 → 0.69 with elsewhere fixed at 0.056; measured overlay shift ≤ 2 px (never hit the 4 px cap). Fair cursor counts outside all boxes stayed ~736. Warning text is rare (2/76); extreme crops looked safe. | Keep all boxes + pad 2. Dye audit can stay at 30/76 unless vessels need a fuller undyed-reference rate. |
| H2. Can we identify dye and locate the wire tip? | Dye ranking (30/76): pairs 95.5%, low-vs-high 100%. Tip marks **17/50** (11 tune + 6 holdout; 16 visible tip, 1 empty pending revisit). On 11 visible-tip tune cases, **strongest + clean stop** leads (median 12 px; 7/11 within 25 px); phase 1 was mostly wrong structure (median ~478 px). | Finish the remaining marks before locking `WIRE_CHOICE` or running holdout. Do not treat n=11 as final. |
| H3. Can we recover vessels near the goal? | Across 76 episodes, goal hits rose from 9% to 86% with all four changes. On 31 eligible episodes, response subtraction roughly halved the mask area while retaining an aggregate hit rate of 87%. | Inspect what subtraction removes and test percentile `c` plus hysteresis together. |
| H4. How much context does the policy need? | A 768 px goal crop held about 57% of the fallback detector’s predicted tips. True tip coverage and any benefit for action prediction remain open. | Measure crop coverage on hand marks, then compare crop and wider-context inputs on the same episode folds. |

Wire edits, transplants, tip occlusion and distance-matched controls still depend on locating the real wire. The phase 1 examples show those operations altering anatomy. Interpret their effects on model predictions only after verifying the edited structure.

## 2. Phase 1 evidence and limits

| Source | Coverage |
|---|---|
| Figures for sections 1, 2, 3 and 5 | Three example cases |
| Figures for sections 6 and 7 | One of those three cases |
| Survey statistics | All 267 training cases of split 0 |
| Farthest-tip figures | Three distinct cases seen (one of the four supplied was a repeat) |
| Code | `frame_structures.py`, `realistic_edits.py`, and the explorations notebook |

Limits:

- The detailed phase 1 observations distinguish **Code** (follows from reading the code), **Seen** (visible in the figures) or **Hypothesis** (likely, not tested).
- Distances to the real wire were estimated by eye, so treat them as accurate to a few tens of pixels.
- All three example cases are labelled ADVANCE.
  No RETRACT case was looked at in sections 1, 2, 3, 5, 6 or 7.
- The three farthest-tip cases were selected because their *false* tip was far away, so they are not a random sample.
- Explorations section 1a/1b later supplied band widths, box coverage and the three-way leftover/cursor table (see §6.1). Dye scores and transplant labels from phase 1 were still not supplied for that earlier review pass.
- The phase 1 observations and the follow-up aggregates came from supplied outputs. Neither notebook was rerun for this review.

## 3. Status at the end of phase 1

| Component | Status | Reason |
|---|---|---|
| 15 px edge margin | Keep | Covers the dark border with room to spare |
| Background flattening, edge ignored | Keep | Removes the bright band near the border |
| 7 px top-hat with blur | Keep after the overlay fix | The wire is the strongest non-overlay structure |
| Frangi response | Keep | Continuous vessels, little overlay response |
| Frangi mask at 0.15 | Fix | Misses thin vessels, admits tubes and bone |
| Static icon mask | Fix | Most overlay outlines are unmasked |
| Cursor detector | Fix | Also fires on icons and letters |
| Dye check | Replace | The floor swallows the scores |
| Difference channel | Hold | Dominated by motion, brightness and dye |
| Catheter detector | Replace or drop | Mostly selects bone |
| Wire mask and chaining | Replace | Dropped the true wire in all three examples |
| Tip rule | Replace | Wrong in six of six checked cases |
| Tip survey and crop advice | Diagnostic only | Predicted tip distances cannot establish coverage of the real wire |
| Wire edits, transplant | Invalid for now | Edits landed on anatomy |
| Vessel move of the marking | Fails for the case shown | The vessel mask does not reach the goal |
| Occlusion grid and patches | Mechanics work | Fill texture and goal design need changes |
| Distance-matched control | Invalid for now | Distance was measured to bone |

## 4. Phase 1 findings by section

### 4.1 Frame cleaning

**What worked**

- The margin removes the border response from the top-hat. (Seen)
- The cursor ghosts scattered over the spread map confirm that the cursor needs per-frame handling. (Seen)
- With the cleaned frame, the dark distal wire stands out from vertebral endplates, dyed vessels and rib edges. (Seen)

**What did not**

- The threshold 2/255 (about 0.0078) cuts through the static peak, which sits near 0.0055 and has a tail to about 0.012. (Seen)
- The eye icon, lettering, crosshairs, bracket outlines and logo dots are only partly masked. (Seen)
- The cursor detector covers the white parts of the eye and lettering, because its rule is "small, compact, near white". (Seen, Code)
  This hides the gap in the static mask, inflates cursor counts and makes cleaning differ between frames.
- Overlay outlines that survive are as bright as the wire in the top-hat. (Seen)
- A warning text appears only in some episodes, so a spread-based mask cannot catch it reliably. (Seen)
- The overlay looks shifted by about 2 px between episodes. (Hypothesis)
  If so, outlines have a high spread even though they are fixed within an episode, and raising the threshold will not fix them.

**Lesson**

A spread threshold is the wrong main tool for overlays in known places.
Whole boxes are simpler and more robust, with the spread mask as a backup.

### 4.2 Wire mask

**What happened**

- The kept "wire" consisted of vertebral edges, rib edges, vessel segments and tubes. (Seen)
- The real wire appeared as "not chained": it passed the shape and recurrence stages and was then dropped. (Seen)
- The old top-1% mask did contain the dark wire in all three cases, along with a lot of clutter. (Seen)

**Why**

1. **The catheter detector finds bone.**
   It looks for long dark tubes that are present in every frame it is given, and static bone fits that description. (Code, Seen)
2. **Real tubes may be filtered out.**
   A catheter piece must recur within 4 px in all the other frames given.
   Tubes move with breathing while bone moves less, so the test may favour bone. (Hypothesis)
3. **The chain trusts the catheter without checking.**
   One wire-like piece within 12 px of the "catheter" makes it the anchor, and the largest-piece fallback never runs. (Code)
4. **The visible wire does not touch the catheter.**
   The dark distal segment starts well away from the visible catheter, with a faint body or a vessel in between.
   Chaining in 12 px steps cannot bridge that. (Seen)
5. **Recurrence does not separate wire from anatomy.**
   Bone and dyed vessels also come back in the same place. (Seen)
6. **The goal frame is weaker still.**
   Its wire mask has no recurrence check, because it is a single frame. (Code)

**Lesson**

The wire's most reliable property here is contrast, not its connection to a catheter.
Anchoring on an unreliable detector turned a good candidate list into a wrong answer.

### 4.3 Vessel filter

**What worked**

- The Frangi response follows main vessels continuously and ignores the frame border. (Seen)
- The old mask was mostly border, logo and icons, at about 38,000-39,000 px in every panel. (Seen)
  The new one is 9,000-22,000 px and mostly follows vessels.

**What did not**

- Thin distal branches, which is where the goals lie, are missed. (Seen)
- The scale `c` is half the largest Hessian norm in the frame, so one strong edge pushes thin vessels under the fixed 0.15 cutoff. (Code)
- Tubes, rib edges, the contrast-filled catheter region and one icon get in. (Seen)
- Subtracting the wire mask may cut vessels, because that mask is itself wrong. (Hypothesis)

### 4.4 Dye check

- The rule accepts a frame if its score is at most 1.5 x the lowest score + 0.01. (Code)
- The highest scores in the three examples were 0.009, 0.009 and 0.013. (Seen)
- A frame scoring 0.009 always passes, whatever the lowest score is.
  At 0.013, a frame is flagged only if the lowest score is below 0.002. (Code)
- All six frames were called undyed in all three examples, although dyed frames are obvious by eye. (Seen)
- Each example does contain at least one nearly undyed frame, so a working check would have something to use. (Seen)

### 4.5 Tip survey

Reported on all 267 training cases:

| Quantity | Reported value |
|---|---|
| Cases with a tip | 267 of 267 |
| Tip found by the catheter rule | 266 |
| Chebyshev quantiles, 50 / 75 / 90 / 95 / max | 384 / 566 / 719 / 822 / 936 px |
| Tip held, 256 crop | 7.9% (RETRACT 10.3%, ADVANCE 6.5%) |
| Tip held, 512 crop | 24.0% (RETRACT 28.9%, ADVANCE 21.2%) |
| Tip held, 768 crop | 44.2% (RETRACT 48.5%, ADVANCE 41.8%) |

**These numbers do not measure the wire tip.**

- 266 of 267 tips come from the catheter rule that failed in every case checked. (Seen)
- A tip in every case is not a success.
  It means something was always kept, and the "no wire" path never ran. (Code)
- About 16 cases pile up near 820-840 px, which would fit a fixed structure being picked repeatedly. (Hypothesis)
- The RETRACT and ADVANCE difference is not evidence of anything yet.

By eye, the real tips in the six checked cases are about 250-370 px from the goal.

| Crop | Limit with the 32 px margin | Estimated tips held, of six |
|---|---|---|
| 512 | 224 px | 0 |
| 768 | 352 px | 5 (the sixth is inside the crop but not inside the margin) |

### 4.6 Channels

- **Flattening:** the new version removes a bright band in one example and changes little in the other two. (Seen)
- **Top-hat:** where the wire is in view it is the brightest structure. (Seen)
  Speckle looks stronger in the new column, but each column has its own colour scale, so the panels cannot settle this.
- **Difference:** old and new look identical, as expected when all six frames are in the median. (Seen, Code)
  Red and blue double edges on tubes, diaphragm and bone show anatomy motion, and one frame also differs in overall brightness.
  Fixing the dye check alone will not make this channel clean.
- **Crop:** the 512 px goal crop shows no wire in any history frame of two examples, and only the hook at the edge in the third. (Seen)
  A model trained on that crop would mostly see the target and anatomy.

### 4.7 Edits

- The refill figure was centred on a false tip on bone, so it did not test refilling a wire. (Seen)
- The edits did not touch the marking, so colour retention and the 3 px guard were not exercised. (Seen)
- "Darken" made the targets visible: bone, vessels and tube crossings, and not the same ones in each frame. (Seen)
- "Darken" looks beaded.
  It multiplies each pixel's darkness under a hard mask, so it amplifies noise and leaves ragged edges. (Code, Seen)
- The refill leaves a faint stripe when the structure is wider than the mask. (Seen)

**These edits should not be given to a model.**
A prediction change would come from altered anatomy, and no change would say nothing about the wire.

### 4.8 Tests

**Transplant**

- Almost nothing moves in the view shown, because the masks hold anatomy. (Seen)
- Donor frame k goes into recipient frame k at the same coordinates. (Code)
  The same vessel branch differed by roughly 35-40 px between the two cases, so a correct wire could land outside its vessel. (Seen)
- Dye differs between donor and recipient frames. (Seen)
- A donor with the other label is preferred but not guaranteed. (Code)
- The pair itself looked promising: the same view, and goals in nearly the same place. (Seen)

**Vessel move**

- Neither move was made. (Seen)
  The likely reason is that the goal is more than 24 px from the vessel mask; by eye it is about 110 px away.
- A visible dyed branch passes about 10-15 px from that goal, so the mask is at fault and not the test. (Seen)
- `snap` should not be widened to compensate, because it could land on another branch.
- The correct action for a moved target is unknown, so this test measures sensitivity, not accuracy.

**Occlusion**

- The grid covers the frame, patches reach all seven images, and brightness is kept. (Seen)
- The goal patch hides the marking as well as the anatomy.
  The code intends this, but the two effects cannot be separated. (Code, Seen)
- The fill looks flatter than the surrounding grain. (Seen)
  White noise is matched only in the fine band, so coarser grain is probably missing. (Hypothesis)
- The tip patch sat on bone. (Seen)

**Distance-matched control**

- Distances were measured to bone.
  By eye, the goal is about 270 px from the real wire, not about 50 px. (Seen)
- The premise that a random crop holds less wire than the goal crop failed here: the random crop held the wire and the goal crop held none. (Seen)
- The control crop held much less vessel and dye than the goal crop, so it was not matched in content either. (Seen)

## 5. Lessons that apply beyond these sections

1. **Check the mask before anything built on it.**
   One wrong detector invalidated the survey, the edits and the tests.
2. **A heuristic needs a reference.**
   Nothing in phase 1 could have noticed that the mask was wrong except a person looking at it.
3. **Full coverage is not correctness.**
   "267 of 267 found" hid the failure.
4. **Show the thing being tested.**
   Goal-centred views hid the wire, so wire edits could not be judged from them.
5. **Every edit needs a null edit.**
   Without one, the effect of editing cannot be separated from the effect of the change.
6. **Absolute constants need the scale of the score.**
   The dye floor was chosen without looking at the score range.

## 6. Follow-up results from preprocessing explorations

### 6.1 H1. Overlay boxes look well placed

Across three example frames, the automatic boxes covered most of the eye icon and parts of the control symbols and logo. Manual additions covered remaining visible outlines and lettering. The visible distal wire stayed clear in those examples. The warning-text strip still needs a frame with visible warning text to verify its extent. The displayed orange border shows the configured margin.

**Section 1a aggregates (explorations, split 0, one newest history frame per episode).** Dark-band widths on the mean frame were left 14, right 1, top 16, bottom 13 px (configured margin 15). Eight automatic boxes; none dropped as too large. Boxes covered 5.54% of the frame (static pixels alone 0.27%).

**Section 1b three-way cleaning (76 episodes, medians).** Elsewhere response stayed 0.056 in every setup, so the ratio change is driven by the near-overlay residual falling. Prefer **all boxes** (auto + manual).

| Setup | Near overlays | Elsewhere | Ratio | Cursor px |
|---|---:|---:|---:|---:|
| Phase 1 | 0.355 | 0.056 | 6.37 | 5828 |
| Automatic boxes | 0.318 | 0.056 | 5.45 | 1161 |
| All boxes | 0.037 | 0.056 | 0.70 | 283 |

A lower cursor count alone would be ambiguous, because a larger mask excludes more pixels from the cursor rule. Here `near` falls while `elsewhere` is unchanged, so the ratio drop supports better cleaning, not only a smaller measurement region. Phase 2 §1 repeats this comparison with padding and a fixed-area cursor metric; see §6.5.

### 6.2 H2. Dye threshold and wire selection

The new dye score is the share of usable pixels above a vesselness threshold at a common `c`. The history histogram had no clear valley at the Otsu cutoff near 0.061. Most plotted goal scores were above it. Among the eight history frames selected closest to the cutoff, a frame just below it showed clearer branching than a frame just above it. Moving the cutoff cannot correct that pair’s ordering. These deliberately borderline examples establish a failure mode. Catheter and bone edges are plausible contributors to the score.

Phase 2 blind ranking (first 30 of 76 episodes; full table in §6.5) finds within-episode order mostly agrees with the score (95.5% of comparable pairs; low-vs-high always agreed when both ends were placeable). That does **not** measure accuracy of the hard cutoff. Histogram shape was not re-recorded in the phase 2 write-up.

Across 267 cases the original catheter rule returned a nonempty mask in 267, and the two-sided rule retained one in 254 (95.1%). The 13 empty results could include either appropriate rejections or lost catheters. The run loaded zero nonempty tune tip marks, so section 4 skipped the accuracy ranking and displayed `+ depth + extend` by default. The gridded annotation image only shows that a frame is ready to mark.

The wire examples suggest two distinct errors. In two, the chosen curve followed a vertebral edge or a dyed vessel while a thin wire was visible elsewhere. In another, the trace appeared to follow part of the wire, then continued beyond its curl along a vessel. The red cross marks the navigation goal. Agreement with it cannot validate the predicted tip.

### 6.3 H3. Vessel masks recover more goal-adjacent branches

One goal frame per episode was evaluated. A hit places the goal within 10 px of the mask. Chance is the fraction of the frame within that same distance. The goal is a proxy for a point on a vessel. This test does not measure whole-mask anatomical accuracy. “Undyed area” averages the mask share on a history frame classified as undyed, where available. The available count for that column was not reported.

| Variant (76 episodes) | Mask area | Mean pieces | Hit | Chance | Hit − chance (percentage points) | Undyed area |
|---|---:|---:|---:|---:|---:|---:|
| Phase 1 vessel settings | 1.14% | 8.9 | 9% | 5% | +5 | 1.10% |
| No wire subtraction | 1.74% | 10.0 | 14% | 7% | +8 | 1.69% |
| Fine scales | 1.11% | 8.7 | 9% | 5% | +5 | 1.06% |
| Percentile `c` | 4.05% | 21.4 | 47% | 14% | +34 | 3.95% |
| Hysteresis | 2.98% | 12.3 | 36% | 10% | +26 | 2.66% |
| All four | 10.11% | 27.3 | 86% | 29% | +56 | 10.17% |

All rows use the follow-up cleaning. The notebook computes hit minus chance before rounding. Percentile `c` made the largest individual gain, followed by hysteresis. Fine scales alone produced no visible gain at the reported precision. Disabling wire subtraction helped modestly. The combined mask followed a faint branch to the goal in one example, also traced vertebral and rib edges, and still missed the goal in another. The figures omit wire subtraction in every panel, including the phase 1 and percentile-`c` panels. The table uses each variant’s own subtraction setting.

**Paired response subtraction.** Of the 76 episodes, 31 had both a goal classified as dyed and a history frame classified as undyed. Subtracting the median reference response from the goal response reduced mean mask area from 10.37% to 5.09%, pieces from 28.9 to 15.3, and chance coverage from 30% to 16%. Hits held at 87%, raising hit minus chance from +57 to +71 points. Individual episodes may have gained or lost hits. This comparison applies to those same 31 episodes, and its interpretation depends on reference-frame quality.

### 6.4 H4. Survey flags and crop coverage

All seven variants returned a tip in all 267 training cases. A repeat means another episode has a predicted tip within 10 px. The 4,300 px threshold is a rough check on wire-mask area. Neither flag supplies a reference tip.

| Wire variant | Near border | Near overlay | Repeats across episodes | Mask over 4,300 px |
|---|---:|---:|---:|---:|
| Phase 1 | 19% | 8% | 27% | 72% |
| Clean + dye | 7% | 1% | 23% | 76% |
| Two-sided catheter | 9% | 2% | 16% | 57% |
| Strongest | 0% | 0% | 29% | 0% |
| + extend | 1% | 0% | 27% | 4% |
| + depth | 4% | 1% | 22% | 0% |
| + depth + extend | 4% | 1% | 22% | 6% |

Cleaning and dye handling together reduced border and overlay flags while leaving frequent oversized masks. Strongest-piece selection sharply reduced mask area, yet had the highest repeat rate. Depth with and without extension had the same rounded location flags. Extension increased oversized masks from 0% to 6%. Only hand marks can show whether the extra pixels recover wire or follow anatomy.

The crop plot contains a single curve for the unranked `+ depth + extend` variant. With the notebook’s 32 px inner margin, a 512 px goal-centred square holds tips within 224 px Chebyshev distance of the goal, and a 768 px square holds tips within 352 px. About 31% and 57% of predicted tips, respectively, met those limits (read from the plot). The earlier visual estimates came from six selected cases. Neither source establishes population coverage. A distant prediction could mean the true wire is far from the goal or the detector picked a different structure. No hand-mark coverage, segmenter comparison or frozen-probe results were supplied.

### 6.5 Phase 2 notebook (owner run, split 0)

Preflight: unit tests OK. Setup: 267 training cases, 76 episodes, 32 workers; labels 97 RETRACT / 170 ADVANCE. Outputs under `$PSCRATCH/waldo-phase2`.

#### Cleaning (§1a–1c)

**Overlay shift.** Clear alignment (correlation ≥ 0.5): 100% (76/76). Largest shift component: 0 px in 74% (56/76), 2 px in 26% (20/76); never 1, 3 or 4 px. Largest measured shift **2 px**, below the 4 px search cap — so `SHIFT_PAD = 2` matches the data. Dark-band widths matched explorations (L/R/T/B 14/1/16/13, margin 15). Eight automatic boxes; none dropped.

**Three-way cleaning (padded boxes).** Elsewhere stayed 0.056. Prefer **all boxes**. Cursor pixels *outside all boxes* were essentially flat (~736), so the fair cursor metric does not improve further once overlays are boxed; the win is the near-overlay residual.

| Setup | Near | Elsewhere | Ratio | Overlay share | All masked | Cursor outside all boxes |
|---|---:|---:|---:|---:|---:|---:|
| Phase 1 | 0.354 | 0.056 | 6.34 | 0.27% | 6.43% | 736 |
| Automatic boxes | 0.298 | 0.056 | 5.06 | 1.91% | 7.64% | 736 |
| All boxes | 0.037 | 0.056 | 0.69 | 4.59% | 10.24% | 735 |

All boxes cover 5.83% of the frame. Example figures: overlays covered properly.

**Warning-text box** (`TEXT_PIXELS = 30`). Episodes with visible text: 3% (2/76). Among text-free episodes, an automated wire *candidate* fell inside the box in 84% (62/74), but extreme crops (least/most text) showed no warning text with minimal anatomy and no visible wire-like line, or warning text with no visible anatomy. Vessel-candidate share inside the box was 7.00% of usable box pixels vs 10.44% of the whole frame. Keep the box; treat automated in-box wire candidates as noisy unless a visual check shows real wire.

#### Dye audit (§2, partial)

`c = 0.0343`, Otsu cutoff `0.0610`, separation `0.70`. Histogram shape not recorded in this write-up. Blind low/mid/high audit on the **first 30 of 76** episodes:

| Check | Result |
|---|---|
| Pairs ordered as the score says | 95.5% (63/66); 3 disagreements |
| Low vs high per evaluable episode | 100% (22/22) |
| Ambiguous frames | 18% (16/90) |
| Episodes lacking a usable undyed reference | 3% (1/30) |

Preliminary: within-episode ranking agrees closely with the score, especially least vs most dyed. This does not measure classification at the cutoff. Remaining judgements are optional unless a fuller “no usable undyed reference” rate is needed for vessel subtraction.

#### Hand marks (§3, in progress)

| Role | Label | Planned | Marked | Visible tip | No visible wire |
|---|---|---:|---:|---:|---:|
| tune | RETRACT | 13 | 5 | 5 | 0 |
| tune | ADVANCE | 17 | 6 | 6 | 0 |
| holdout | RETRACT | 7 | 2 | 1 | 1 |
| holdout | ADVANCE | 13 | 4 | 4 | 0 |
| **total** | | **50** | **17** | **16** | **1** |

Tune 11/30 marked; holdout 6/20. One empty mark: a possible wire-like line was visible but the tip could not be identified confidently — revisit before treating it as confirmed wire-free. Holdout RETRACT has only 7 planned cases (below the notebook’s 8-case threshold for per-label reading). `NO_WIRE_BELOW` unset; visible-wire tune confidence span was about 0.022–0.082 (median 0.073) with **zero** marked wire-free tune cases so far, so no-wire performance is unmeasured.

#### Wire tip errors on marks (§4b, preliminary — 11 visible-tip tune cases)

All variants returned a tip on all 11. Wrong-structure errors fell from 6 (phase 1) to 1 (strongest). Adding **clean stop** cut wrong-end errors from 4 to 1. **Preliminary leader: `strongest, clean stop`** (median 12 px; within 10: 3/11; within 25: 7/11; right 7/11). Per label, that rule was right on 4/5 RETRACT and 3/6 ADVANCE. Depth/extend variants did not beat clean stop on this partial set. **Do not set `WIRE_CHOICE` or open holdout until the full tune set is marked.**

| Variant | Median px | Within 10 | Within 25 | Right | Wrong end | Past/short | Wrong structure |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 | 478 | 9% | 9% | 1 | 0 | 4 | 6 |
| Clean + dye | 436 | 9% | 9% | 1 | 0 | 4 | 6 |
| Two-sided catheter | 436 | 9% | 18% | 2 | 0 | 4 | 5 |
| Strongest | 193 | 9% | 36% | 4 | 4 | 2 | 1 |
| Strongest, depth end | 26 | 18% | 45% | 5 | 3 | 2 | 1 |
| Strongest, clean stop | 12 | 27% | 64% | 7 | 1 | 2 | 1 |
| + extend | 26 | 18% | 45% | 5 | 3 | 2 | 1 |
| + depth | 215 | 0% | 18% | 2 | 2 | 2 | 5 |
| + depth + extend | 215 | 9% | 27% | 3 | 1 | 2 | 5 |

## 7. Proposals

### 7.1 Order of work

| Priority | Comparison | What to record or decide |
|---|---|---|
| 1 | Finish the section 1b cleaning comparison and audit dye scores across episodes | **Cleaning: done.** **Dye audit: 30/76** — optional to finish; ranking already strong on the first 30. |
| 2 | Annotate the planned 50 cases, one per episode, without predictions (30 tune, 20 holdout) | **In progress: 17/50** (11 tune, 6 holdout; 16 visible tip). Finish marks; revisit the uncertain empty mark; watch holdout RETRACT thinness (7 planned). |
| 3 | Compare wire rules on identical tune cases, including phase 1 and depth with and without extension | **Preliminary on 11 tune tips:** leader `strongest, clean stop`. Recompute on full tune; inspect two-sided rejections; set `WIRE_CHOICE` once; evaluate holdout once. |
| 4 | Compare percentile `c` plus hysteresis with all four changes on the same 76 episodes | Report goal hits, chance, mask area and nominally undyed area. On the 31 matched pairs, inspect removed pixels and individual gained/lost hits, especially where reference frames contain visible branches. |
| 5 | Measure crop coverage on hand marks and predicted tips from the very same cases | Report counts, denominators and 95% intervals by crop size. Check coverage by action label. Use section 7.4 to decide between a goal crop alone and additional context. |
| 6 | With at least 20 visible tune tips, compare the segmenter against the rule on the same cases | Use five folds within the tune episodes. Keep in mind that the rule was selected on those marks. Decide whether more annotation is worthwhile. |
| 7 | Run the frozen action-prediction probe for crop size and context | Compare balanced accuracy and fold-level changes on the same five episode-grouped training folds. Full frame uses a marked goal and crops use an unmarked goal, so that comparison changes two factors. Confirm one setting once on validation. |
| 8 | Integrate verified improvements into the phase 1 defaults and rerun affected diagnostics | Check mask placement before revisiting edits, transplants and control crops. Use the controls in sections 7.5–7.6. |

Restart the kernel before rerunning phase 1.
Set `RERUN_SURVEY = True`, or the old survey table is read back.
Set `RERUN_WIRE = True` in the explorations notebook after changing an earlier setting.

### 7.2 Overlays and cleaning

- Use whole boxes as the main mask and the spread mask as a backup. **Decision: all boxes.**
- Pad the boxes enough to absorb a 2 px shift, and measure the shift by aligning the icons across episodes. **Measured max shift 2 px; keep `SHIFT_PAD = 2`.**
- Run the cursor detector only outside the boxes, and report cursor pixels per frame. Phase 2’s fixed-area “cursor outside all boxes” was flat across setups (~736); do not treat total-cursor drops from a larger mask as extra evidence.
- Confirm that the warning-text box does not cover anatomy in episodes without the text. **Extreme crops looked safe; automated in-box wire candidates are common and should not override the visual check.**
- The boxes hide some real tube and anatomy, so report the covered share of the frame (**5.83%** with pad in phase 2).

### 7.3 Wire and tip

- Use strongest-piece selection as a compact-mask baseline. Compare its tip errors and cross-episode repeats with the catheter and depth variants. **Partial marks: strongest already beats catheter/phase 1 on structure errors.**
- Compare the variants on the hand marks before adding more rules. **Wait for full tune before locking a choice.**
- Add one end-selection rule that is not in the explorations: the proximal end is the one with a faint continuation of the wire, and the distal end stops cleanly.
  Compare it with the depth-motion rule. **On n=11, clean stop leads depth end (7 vs 5 right; median 12 vs 26 px).**
- Report distances to both ends, so the survey bounds the answer even when the end is wrong.
- Allow "no wire" as an answer, and score it against the cases marked as having no visible wire. **Still blocked:** no wire-free tune marks yet; `NO_WIRE_BELOW` unset.
- Check that the marked set contains enough RETRACT cases.
  One case per episode does not guarantee it. **Holdout RETRACT planned count is already below 8.**
- If no variant is good enough, use the segmenter result to decide whether more marks are worth placing.

### 7.4 Crop choice

Compare a **768 px full-resolution crop** with 512 px and goal crop plus context. The predicted-tip survey leaves the choice open.

- Under the notebook’s proposed rule, use 768 alone if the lower bound of its hand-mark coverage interval clears 90%.
- Otherwise, use the goal crop plus `context_size`, as the notebook says.
- Shrinking 768 to 512 makes the 3-4 px wire about 2-2.7 px wide, so use it only if memory requires it.
- A 512 crop should stay as a baseline, not as the default.
- Also read coverage separately for RETRACT and ADVANCE, because a crop that loses the wire in one class would bias the model.

### 7.5 Edits

- **Gate:** require the edited pixels to overlap the hand-marked wire, and refuse to run otherwise.
- **Feather the mask** and smooth the darkness along the wire, so "darken" does not amplify noise.
- **Colour test:** use a case where the wire crosses the marking, or force a synthetic mask across it.
- **Views:** show every edit around the tip and around the goal.
- **Null edit:** apply the same refill to wire-free background of the same size.

### 7.6 Tests

| Test | Proposed change |
|---|---|
| Transplant | Align local anatomy, match dye state, require the other label, report goal distance, reject poor pairs |
| Transplant | Add a null transplant: the case's own wire put back through the same steps |
| Vessel move | Rerun after the vessel mask is fixed, keep `snap` at 24 px, report how many cases qualify |
| Occlusion | Separate three variants: marking only, anatomy only, both |
| Occlusion | Sample grain from a nearby textured region instead of white noise |
| Occlusion | Add same-size control patches away from the goal and the wire |
| Control crop | Match wire distance, vessel content, dye and brightness, and use several controls per case |
| All | Use several cases of each label, not one |

### 7.7 Channels

- Use flattening plus the 7 px top-hat as the first input set.
- Leave the difference channel out until motion and brightness are handled.
- If it is revisited, match brightness per frame, try local alignment, and compare against the undyed-only median.
- Measure the top-hat: mean response on hand-marked wire divided by a background percentile, for the old and new versions.

## 8. Open questions

1. Is the overlay really shifted between episodes? **Mostly answered (phase 2 §1a):** clear alignments show 0 px in 74% and 2 px in 26%; max measured 2 px; never hit the 4 px search cap.
2. What is the tip-to-goal distance on the hand marks, for each label?
3. Does the wire stay the strongest structure in RETRACT cases and in heavily dyed frames?
4. How often is no undyed frame available in a case? **Partial (phase 2 §2, 30 episodes):** 1/30 audited episodes lacked a usable undyed reference; finish the remaining judgements before quoting a full-rate.
5. Do the cases near 820-840 px in the old survey share a structure or an episode?
6. Does a correct wire mask change predictions at all, once null edits are subtracted?

## 9. Data handling

- Images, masks, marks, crops and survey tables stay on Perlmutter.
- Clear all notebook outputs before committing.
- Share only aggregates, with no case identifiers, coordinates or figures.
- This file deliberately omits case identifiers, so match the findings to cases only in the Perlmutter notebook.

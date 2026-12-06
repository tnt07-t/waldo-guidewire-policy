# Preprocessing explorations: findings and decisions (2026-12-06)

This note closes out the rerun of [the explorations notebook](../../notebooks/preprocessing_explorations.ipynb) on training split 0 (267 cases, 76 episodes).
It records what is final, what is dropped, and what still needs a result before preprocessing can be called finished.
It complements [the phase 1 review](PREPROCESSING_PHASE1_REVIEW.md) and [the phase 2 ledger](PREPROCESSING_PHASE2_LOOP.md), and where it disagrees with them, this note is the newer reading.

## 1. Sources and limits

- Every number comes from owner-run output of sections 1, 3, 4, 5, 6, 7, 8 and 9.
  Nothing was rerun for this note.
- Values marked "read off the plot" are approximate.
- Three outputs were not supplied: the printed lines of sections 3 and 3b, the section 8 table, and the section 7 crop table.
- Figure observations cover the three phase 1 example cases (all ADVANCE), eight borderline dye frames, and three held-out segmenter cases.
  They show failure modes and do not give rates.
- Decisions here are proposals for the group until agreed.
- Aggregates only, following [DATASET.md](../DATASET.md).

## 2. Decisions at a glance

| Component | Status | Basis |
|---|---|---|
| 15 px edge margin, background flattening | **Final** | Unchanged from the review; no new evidence against them |
| Overlay mask: all boxes, `SHIFT_PAD = 2`, text box kept | **Final** | Near-overlay response 0.355 to 0.037 with elsewhere fixed at 0.056; table reproduced exactly |
| Cursor rule outside the boxes | **Final** | Median 283 px per frame, consistent with one cursor |
| 7 px top-hat on the cleaned frame as the wire response | **Final** | The strongest piece built on it contains the wire in every figure seen |
| Strongest-piece selection, with no catheter, to locate the wire piece | **Final** | 5 of 19 right against 1 to 2 of 19 for catheter rules; right structure in 3 of 3 figures |
| Percentile `c` (0.995) for the vessel filter | **Final** | Largest single gain: goal hits 9% to 47% |
| Dye score as a within-episode ranking | **Usable with limits** | Phase 2 audit: 95.5% of pairs, 22 of 22 low against high |
| Phase 1 wire rule, catheter detector, `clean + dye`, two-sided catheter | **Dropped** | Wrong structure in every figure; the detector misses the real catheter |
| `+ depth`, `+ depth + extend` | **Dropped** | No gain here (4 of 19); more wrong-structure errors in phase 2 (5 against 1 of 11) |
| `+ extend` | **Dropped unless the full tune set says otherwise** | 4 of 19 against 5 of 19 for `strongest` |
| Border rule for choosing the tip end | **Dropped** | Picks the end farther from the frame edge, which is unrelated to the wire |
| Global dye cutoff (0.061) as a dyed or undyed classifier | **Dropped** | No valley; wrong on borderline frames in both directions |
| Goal-centred crop as the only image input | **Dropped** | Holds about 18% of marked tips at 512 and about 51% at 768 |
| Predicted-tip survey as crop evidence | **Dropped** | Superseded by the hand marks |
| "No wire" answer and `NO_WIRE_BELOW` | **Deprioritized** | 49 of the 50 planned cases have a visible tip |
| Difference channel | **Still deferred** | No new evidence |
| Tip end rule | **Open** | Depends on the marking convention and the full tune set |
| Vessel mask variant and subtraction reference | **Open** | "All four" is cluttered; the reference frames were chosen by the dropped cutoff |
| Model input design | **Open** | No image input has been shown to beat metadata alone |

## 3. What is final

These settings can be frozen and need no further work.

| Setting | Value |
|---|---|
| Edge margin | 15 px |
| Overlay mask | Automatic boxes plus the five manual boxes, padded by `SHIFT_PAD = 2` |
| Warning-text box | Kept, `TEXT_PIXELS = 30` |
| Cursor rule | Run only outside the boxes |
| Wire response | 7 px black top-hat on the flattened, cleaned frame |
| Wire piece | `strongest`: the recurring thin piece with the most contrast times length |
| Vessel filter scale | `c` from the 0.995 quantile of the Hessian norm |

Notes on what "final" covers:

- **Cleaning is final as a diagnostic pipeline.**
  Whether cleaned frames should be the model input is a separate, open question: the cleaned crop scored 0.569 against 0.597 for the raw crop in the frozen probe, a difference inside the noise.
- **The boxes hide some real anatomy.**
  They cover 5.83% of the frame with padding, and in one figure a tube appears to pass under two of them.
  Any tracing that follows a tube must expect gaps there.
- **Strongest-piece selection locates the piece and not the tip.**
  The tip is covered in section 5.

## 4. What is dropped

- **Catheter anchoring.**
  Phase 1 is right on 1 of 19 tune tips, and `clean + dye` and the two-sided variant on 2 of 19 each.
  In the figures the catheter masks sit on vertebral endplates, pedicle rings, rib edges and a wide grey band, and the real catheter is undetected in both coronary frames.
  The two-sided test keeps endplates because an endplate is a dark line with brighter tissue on both sides.
- **Depth and extension variants.**
  None beat `strongest` on 19 tips, and the depth variants raised wrong-structure errors in the phase 2 table.
- **The global dye cutoff.**
  See section 6.1.
- **A goal crop alone.**
  See section 6.3.
- **Two vessel columns as evidence.**
  "Undyed area" no longer measures bone, because the frames it uses were chosen by the dropped cutoff.
  "Hit minus chance" rewards large masks and should be read together with hit divided by chance.

## 5. Wire and tip (H2)

### 5.1 Results

Tip error on 19 tune tips (section 4a):

| Variant | Within 10 px | Within 25 px | Median px |
|---|---:|---:|---:|
| phase 1 | 1 of 19 | 1 of 19 | 367 |
| clean + dye | 2 of 19 | 2 of 19 | 234 |
| two-sided catheter | 2 of 19 | 2 of 19 | 446 |
| strongest | 5 of 19 | 5 of 19 | 204 |
| + extend | 4 of 19 | 4 of 19 | 204 |
| + depth | 4 of 19 | 4 of 19 | 207 |
| + depth + extend | 4 of 19 | 4 of 19 | 207 |

- **Errors are all-or-nothing.**
  Within-10 equals within-25 for every variant, so a tip is either within 10 px or hundreds of pixels away.
  The problem is selection, and threshold tuning will not fix it.
- **Two tip failures remain once the piece is right.**
  One is choosing the wrong end.
  The other is a piece that runs past the tip into a dyed vessel of similar width, seen in the most heavily dyed example at roughly 190 px past the apparent tip.
  No end rule can fix the second.
- **The segmenter shows the same split.**
  In three held-out cases its mask sat on the wire with only small stray specks, and it did not run on into vessels.
  Its one miss was the wrong end of the correct piece.
  Its tip is the brightest pixel of a separate output channel over the whole frame, and is not tied to the mask.

### 5.2 Open items, in order

1. **Marking convention.**
   In two figures the hand mark sits at the end where the dark segment meets a dyed vessel near the catheter, while the other end is free.
   In a third figure the mark is at the end farther along the vessel.
   This reading comes from downscaled figures and may be wrong.
   Check on Perlmutter by stepping through the six history frames with `depth_relative_mm`: the end that moves with depth is the tip.
   Until this is settled, every "wrong end" count and the segmenter's tip supervision are unreliable.
2. **Rerun phase 2 section 4b on the full tune set.**
   It is the only place with the clean-stop rule and the error classes.
   Clean stop led on 11 tips (7 right), and that has not been retested.
3. **Lock `WIRE_CHOICE`, then open the holdout once.**
4. **Cut pieces that overrun.**
   Split the chosen piece where the top-hat response along its centreline drops and stays low.
5. **Score the segmenter properly.**
   Record the section 8 table, then restrict the tip to the two ends of the predicted piece.

## 6. Dye, vessels and crop

### 6.1 Dye score (H2)

- **No valley.**
  The history histogram is one skewed mass with several narrow spikes, and the cutoff sits in dense mass.
  Roughly a quarter to a third of frames lie within about 12% of it (read off the plot).
- **A structural floor.**
  Almost all scores fall between about 0.04 and 0.09.
  Most of the score is bone, rib and tube edges, with dye adding a modest increment.
- **Wrong at the cutoff in both directions.**
  All four frames just below it show dye-filled branches.
  Of the four just above it, one shows no vessel and one shows little or none.
- **Separation 0.70 is uninformative.**
  The `otsu` docstring states that a single Gaussian-like group also scores 0.6 to 0.75.
- **Goals are mostly above the cutoff**, about 80 to 85% (read off the plot).

Reading, not yet tested: the floor moves with the anatomy of each episode, so the score ranks frames within an episode and does not compare across episodes.

To finalize:

1. Record the printed lines of sections 3 and 3b.
2. Measure the between-episode share of variance:

```python
L, ep = log(history_scores), np.array(episodes)
means = np.array([L[ep == e].mean() for e in ep])
between, within = means.var(), ((L - means[:, None]) ** 2).mean()
print(f'between-episode share of variance: {between / (between + within):.0%}')
```

3. If the share is high, replace the cutoff with the excess over the episode's lowest-scoring frame, and check that for a valley.

### 6.2 Vessel mask (H3)

| Variant | Area | Hit | Chance | Hit minus chance | Hit / chance |
|---|---:|---:|---:|---:|---:|
| phase 1 | 1.14% | 9% | 5% | +5 | 1.8 |
| percentile `c` | 4.05% | 47% | 14% | +34 | 3.4 |
| hysteresis | 2.98% | 36% | 10% | +26 | 3.6 |
| all four | 10.11% | 86% | 29% | +56 | 3.0 |
| 31 episodes, before subtraction | 10.37% | 87% | 30% | +57 | 2.9 |
| 31 episodes, dyed minus undyed | 5.09% | 87% | 16% | +71 | 5.4 |

- **Goal frames are roadmaps.**
  All three example goal frames are dyed, including one whose history frames are not.
  In that case the dyed vessel runs from the catheter through the wire's position to the goal.
- **"All four" is cluttered.**
  It also marks vertebral endplates, pedicle rings, rib edges, the wide grey band and streaks along the top border.
  In the spine example that is about half the mask.
- **Subtraction is the only step that improves both measures.**
  Its 31 episodes were selected by the dropped cutoff, so what it removed is unknown.
- **The gains are not additive.**
  Fine scales and wire subtraction add almost nothing alone.

To finalize:

1. Compare `c` plus hysteresis alone with "all four" (phase 2 section 5).
2. Choose the subtraction reference by within-episode rank (the least-dyed frame), which would cover nearly all 76 episodes.
   Confirm first that the view stays fixed across the frames used.
3. Inspect what subtraction removes (phase 2 section 5a).
4. Score each mask against other episodes' goals, for a chance level that accounts for goals clustering near the centre.

The mask currently feeds only diagnostics (vessel move, matched control crops).
Its improvement can wait unless the oracle test in section 7 shows that path geometry predicts the label.

### 6.3 Crop coverage (H4)

Hand marks, 49 visible tips, tune and holdout pooled, read off the plot:

| Goal-centred crop | Distance limit | Tips held |
|---|---:|---:|
| 512 | 224 px | about 18% (9 of 49; Wilson interval about 10 to 31%) |
| 768 | 352 px | about 51% (25 of 49; Wilson interval about 37 to 65%) |
| 1024 | 480 px | about 71% |
| 90% coverage | about 575 px | needs a crop larger than the frame |

- **The review's 768 rule fails.**
  It required the lower bound to clear 90%.
- **No crop size rescues a goal crop.**
  About 29% of tips are more than 480 px from the goal.
- **A cluster sits just outside the 768 limit.**
  About 8 marks, one per episode, fall between 355 and 370 px.
  That suggests several episodes share a scenario, so the 29% cross-episode repeat rate of `strongest` may reflect real repeated positions.

To finalize:

1. Report coverage by label with Wilson intervals (phase 2 section 6).
   The notebook's bootstrap interval collapses to a point when every tip is held.
2. Test a wire-centred second crop: the share of marked tips within a crop half-width of the strongest piece's midpoint.
   Piece selection is far more reliable than end selection, so this crop would not depend on the tip rule.
3. Compute the within-10-px repeat rate on the hand marks to test the shared-scenario reading.

## 7. Does any of this help prediction?

Frozen ResNet-18 probe, five episode-grouped folds inside the training partition (section 9):

| Input | Inner BA | Fold std |
|---|---:|---:|
| crop 512 | 0.597 | 0.052 |
| cleaned crop | 0.569 | 0.062 |
| crop + context | 0.568 | 0.108 |
| enhanced, 7 px top-hat | 0.558 | 0.025 |
| crop 768 | 0.550 | 0.078 |
| random-center control | 0.522 | 0.095 |
| context only | 0.496 | 0.049 |
| crop 256 | 0.485 | 0.088 |
| full frame | 0.477 | 0.044 |

- **The top row is not new.**
  0.597 for crop 512 is the selection already recorded in [CNN.md](CNN.md), which then scored 0.506 on split 0 validation against 0.547 for full frame.
- **The probe resolves about 0.1.**
  The same inputs move by 0.07 to 0.09 between inner folds and validation, in opposite directions.
  Every row here sits inside that range.
- **Metadata is the baseline to beat.**
  Depth and timing alone scored 0.547 on validation ([EVALUATION.md](../EVALUATION.md)).
  No image input has been shown to beat it.
- **The score does not track tip visibility.**
  The 256, 512 and 768 crops hold about 3%, 18% and 51% of marked tips and score 0.485, 0.597 and 0.550.
- **Cleaning and the top-hat channel show no gain.**
  A frozen ImageNet encoder cannot be expected to use a top-hat channel, so this is not a fair test of them.

To finalize, in order of value:

1. **Oracle test on the hand marks.**
   Fit the label from the true tip-to-goal offset plus the depth trend on the 49 marked cases.
   If true geometry cannot beat metadata, better wire localisation will not help the policy, and sections 5 and 6.2 can stop.
   This needs the marking convention settled first.
2. **Mode split on features already in memory.**
   Run `inner_cv(feature_sets['crop 512'], 'goal_only')` and `'latest'`.
   If goal-only matches 0.597, the history frame contributes nothing.
3. **A sharper instrument.**
   Use reshuffled repeated grouped folds, pooled out-of-fold predictions with an episode bootstrap interval, deltas against crop 512, and several control seeds.
4. **A fair test of the channels.**
   This needs a trainable encoder, and should wait for items 1 to 3.

## 8. Shortest path to closing preprocessing

| Step | Work | Closes |
|---|---|---|
| 1 | Check the marking convention with the depth test on the marks at vessel junctions | Unblocks every tip result |
| 2 | Rerun phase 2 sections 4b and 6 on the full marks; record the section 8 table | Tip rule, crop coverage by label, segmenter comparison |
| 3 | Run the oracle test and the mode split | Decides whether tip and vessel work continues |
| 4 | Compare full frame, goal crop plus context, and goal crop plus wire-centred crop with the sharper probe | Model input design |
| 5 | Integrate the section 3 settings into the phase 1 defaults (review 7.1 row 8) | Frozen cleaning pipeline |

Steps 1 to 3 need no new code beyond a few notebook lines.
If the oracle test fails, the dye score, the vessel mask, the edits, the transplants, the occlusion tests and the matched control crops can all be closed as diagnostics that were not needed.
If it passes, they resume in the order of the phase 2 ledger.

## 9. Inconsistencies in the record

- **Tune counts.**
  Section 4 scored 19 tune tips, section 7 pooled 49 visible tips, and section 8 ran, which needs at least 20 tune tips.
  The section 4 table predates the current marks and should be rerun.
- **Phase 2 against explorations.**
  On 11 tips phase 2 recorded `strongest` at 1 within 10 px and 4 within 25 px, and `+ extend` at 2 and 5.
  On 19 tips this notebook gives 5 and 5, and 4 and 4.
  A superset with unchanged tips cannot produce that.
  Candidate causes: marks edited since, a stale `wire_variants_split0.json` (this notebook's cache has no invalidation), or the 2 px box padding that only phase 2 applies.
- **Cursor pixels.**
  This notebook prints the median (283 px) and phase 2 prints the mean outside all boxes (about 736 px).
  A minority of frames therefore have far more "cursor" pixels, probably saturated white anatomy.
  Print the 75th, 90th and maximum values and look at the worst frame.

## 10. Data handling

- Images, masks, marks and tables stay on Perlmutter.
- This note holds aggregates and qualitative observations only, with no case identifiers or coordinates.
- Clear all notebook outputs before committing.

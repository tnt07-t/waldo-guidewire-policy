# Preprocessing phase 2 loop

This loop implements [the phase 1 review](PREPROCESSING_PHASE1_REVIEW.md) for testing in [the phase 2 notebook](../../notebooks/preprocessing_phase_2.ipynb).

## Loop definition

Start or resume it with:

```text
/loop Follow docs/grp1/PREPROCESSING_PHASE2_LOOP.md: run one iteration and continue until a stop condition holds.
```

Each iteration:

1. Read the review, this ledger and any aggregate results reported from Perlmutter.
2. Audit every ledger row against the code, not against this table.
3. Fix every gap or defect found, with an invented-input test for each new operation.
4. Audit the changed cells again: names exist, inputs match, gates hold, no result is dropped silently, and no holdout prediction is read early.
5. Update the ledger and repeat at once if the audit found anything.

Rules for every iteration:

- Do not run Python, tests or notebooks on the laptop. Hand off Perlmutter commands instead.
- Keep phase 1 and the explorations unchanged as baselines.
- Never invent a result. A setting stays `None` until real results support it.
- Never weaken a gate to make a section run.
- Keep images, marks, tables and identifiers on Perlmutter.

Stop when one of these holds:

- **Done:** one full audit finds no gap, and the owner reports passing tests and a complete notebook run.
- **Waiting on the owner:** one full audit finds no gap, and every open row needs a Perlmutter run, hand marks or a judgement. Resume when results are reported.
- **Stuck:** the same defect survives three iterations. Report it instead of trying again.

## Ledger

"Written" means the code exists and was read against the review. Owner-reported aggregates are summarised in [PREPROCESSING_PHASE1_REVIEW.md](PREPROCESSING_PHASE1_REVIEW.md) §6.5.

**Settings supported so far (not frozen into phase 1 defaults until row 8):** prefer **all boxes**, `SHIFT_PAD = 2`, `TEXT_PIXELS = 30`, dye `c = 0.0343` / cutoff `0.0610` (audit partial). **Do not set `WIRE_CHOICE` yet** — preliminary leader on 11 tune tips is `strongest, clean stop`.

| Review item | Notebook section | State | Waiting for |
|---|---|---|---|
| 7.1 row 1, cleaning | 1b | Owner-run; keep all boxes | — |
| 7.1 row 1, dye audit | 2 | Partial: 30/76 judged (pairs 95.5%, low–high 100%) | Optional remaining judgements |
| 7.1 row 2, hand marks | 3 | **17/50** (11 tune, 6 holdout; 16 visible tip, 1 empty revisit) | Remaining 33 marks |
| 7.1 row 3, wire rules and two-sided rejections | 4, 4a, 4b | Preliminary table on 11 tune tips; clean-stop leads | Full tune marks, then judgements |
| 7.1 row 3, holdout once | 4c | Written | Fixed `WIRE_CHOICE` after full tune |
| 7.1 row 4, vessels and paired subtraction | 5, 5a | Written | Run, inspection |
| 7.1 row 5, crop coverage | 6 | Written | Marks |
| 7.1 row 6, segmenter | 7 | Written | 20 visible tune tips, GPU |
| 7.1 row 7, frozen probe | 10b | Written | GPU run |
| 7.1 row 8, integrate and rerun phase 1 | 11 (status only) | Not started | Verified choices from rows 1-7 |
| 7.2 shift, padding, cursor, text box, covered share | 1a-1c | Owner-run; max shift 2 px; pad 2; text box kept | — |
| 7.3 clean-stop rule, both ends, no-wire answer | 4, 4b, 6 | Clean-stop looks best on n=11; `NO_WIRE_BELOW` unset | More marks (incl. wire-free if any) |
| 7.4 crop decision rule | 6 | Written | All planned marks |
| 7.5 gate, feathering, colour test, views, null edit | 8, 8a | Written | Wire choice, marks |
| 7.6 transplant and null transplant | 9a | Written | Donor marks |
| 7.6 vessel move | 9b | Written | Vessel choice |
| 7.6 occlusion parts, grain, controls | 9c | Written | Run |
| 7.6 matched control crops | 9d | Written | Wire and vessel choices |
| 7.7 first input set and top-hat measurement | 10a, 10b | Written | Marks, GPU run |
| 7.7 difference channel | None | Deferred by the review | Motion and brightness handling |
| 8, question 1 (overlay shift) | 1a | Answered: max 2 px | — |
| 8, questions 2-6 | 6, 10c, 11 | Written | Runs / marks above |

## Choices that differ from a literal reading

- Edits and transplants change the newest history frame only, because the hand marks cover only that frame and the gate refuses unmarked frames.
- Transplant donors need marks too. They are queued in section 9a and saved apart from the 50 planned marks.
- Crop intervals are Wilson intervals. A bootstrap interval is one point when every tip is held, so a few marks could pass the 90% rule.
- Donor and control limits, and the no-wire and text thresholds, are starting values and not results.

## Run on Perlmutter

From the repository root, with the `pytorch/2.13.0` module:

```sh
python -m unittest tests.test_review_checks tests.test_structure_explorations \
  tests.test_frame_structures tests.test_realistic_edits tests.test_wire_segmenter -v
```

Expected: every test passes.
Then run the notebook from the top on CPU.
Sections waiting for marks print `blocked`.
Set `WIRE_CHOICE`, `NO_WIRE_BELOW` and `VESSEL_CHOICE` in their cells after reading the tables, then run sections 8 and 9.
Set `RUN_PROBE = True` for section 10 in a GPU session.

Resume marking from `$PSCRATCH/waldo-explorations/tip_marks_split0.csv` (shared with explorations). Do not set `EVALUATE_HOLDOUT = True` until `WIRE_CHOICE` is final on the full tune set.

### Identify tips and compare crop coverage

Open [the tip-marking notebook](../../notebooks/annotate_wire_tips.ipynb) on
Perlmutter. Mark the physical tip first, then click back along the wire on
the newest frame with predictions hidden. Use **No visible wire** when
there is no reliable tip to mark. To resume, set `WALDO_MARKS_CSV` to your
existing CSV in `PSCRATCH` before running Setup. Keep executed notebooks,
images and coordinates on Perlmutter.

Run the coverage command from the repository root with `DATA_DIR` set.
Pass the path to your Phase 2 annotation CSV.

```sh
python -m guidewire.diagnostics.annotation_coverage \
  --marks-csv "${WALDO_MARKS_CSV:-$PSCRATCH/waldo-wire-annotations/tip_marks_split0.csv}"
```

The report reads split-0 training metadata and prints aggregate coverage and
95% Wilson intervals for centered and shifted-in-frame 512 px and 768 px
goal-only crops. It uses a 32 px margin and counts visible tips separately
for RETRACT and ADVANCE. Choose any crop settings on the tuning marks first,
then use `--role holdout` for the corresponding held-out reading. The
shifted crop uses frame bounds only. Logo exclusion and tip-guided placement
are separate crop geometries.

Sabrina's independent review saved 50 entries, including 29 visible tuning
tips and 19 visible holdout tips. The tuning comparison of nine Phase 2
rules selected `strongest, clean stop`. Its median error was 10.8 px on
tuning and 8.0 px on holdout. It landed within 25 px for 18/29 tuning tips
and 11/19 holdout tips. The eight remaining holdout errors were five wrong
ends, two wrong structures and one prediction past or short of the tip.
The shifted 768 px goal-only window kept 23/29 tuning tips and 16/19 holdout
tips at least 32 px from the crop edges. These are localization results
from split-0 training episodes.

The Phase 2 segmenter ran five folds on one A100. Its out-of-fold tips
were within 25 px on 13/29 of the visible tuning cases, with a median
error of 133 px. The 18/29 rule score above comes from the same cases
used to select that rule.

### Manual review of proposed logo-free crops

Sabrina reviewed 20 split-0 training cases with visible hand-marked tips
from the tuning sample, split evenly between ADVANCE and RETRACT. Using
[Tran's crop proposals](https://github.com/tnt07-t/waldo-guidewire-policy/blob/d09502e/notebooks/dino_poster_logo_free_review.ipynb),
18 cases used the detector-guided 768 px crop and two used the wider
bottom-trimmed view. The review compared full-frame and cropped pairs at
the model's 518 × 518 input resolution.

All 20 crops kept the latest-frame tip and the goal marker visible.
Seventeen kept the wire tip visible in both images. The other three
clipped the tip in the goal image. Check both images when reviewing a
crop proposal. The audit measures visibility in these 20 training cases.

## Iterations

| Iteration | Found | Result |
|---|---|---|
| 1 | Operations and notebook missing | Written |
| 2 | Control crops probed at the wrong size, silent occlusion drops, vessel baseline mismatch, worker pool forked after CUDA | Fixed |
| 3 | No new gap in a re-read of the changed cells (9c, 10b, 10c, vessel helpers). Static checks only: cell structure, empty outputs, module names | Waiting on the owner |
| 4 | Owner reported explorations §1a/1b aggregates (all boxes preferred); review §6.1 and this ledger updated locally | Waiting on the owner (phase 2 §1–§2 next) |
| 5 | Owner reported phase 2 §0–§1 complete and §2 dye audit 30/76; review §6.5 + ledger updated locally | Waiting on the owner |
| 6 | Owner reported marks 17/50 and preliminary wire table (clean-stop leads on 11 tune tips); review §6.5 + ledger updated locally | Waiting on the owner (finish marks; then lock wire choice) |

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

"Written" means the code exists and was read against the review. Nothing below has been run yet.

| Review item | Notebook section | State | Waiting for |
|---|---|---|---|
| 7.1 row 1, cleaning | 1b | Written | Run |
| 7.1 row 1, dye audit | 2 | Written | Run, judgements |
| 7.1 row 2, hand marks | 3 | Written | 50 marks |
| 7.1 row 3, wire rules and two-sided rejections | 4, 4a, 4b | Written | Marks, judgements |
| 7.1 row 3, holdout once | 4c | Written | Fixed choice |
| 7.1 row 4, vessels and paired subtraction | 5, 5a | Written | Run, inspection |
| 7.1 row 5, crop coverage | 6 | Written | Marks |
| 7.1 row 6, segmenter | 7 | Written | 20 visible tune tips, GPU |
| 7.1 row 7, frozen probe | 10b | Written | GPU run |
| 7.1 row 8, integrate and rerun phase 1 | 11 (status only) | Not started | Verified choices from rows 1-7 |
| 7.2 shift, padding, cursor, text box, covered share | 1a-1c | Written | Run |
| 7.3 clean-stop rule, both ends, no-wire answer | 4, 4b, 6 | Written | Marks |
| 7.4 crop decision rule | 6 | Written | All planned marks |
| 7.5 gate, feathering, colour test, views, null edit | 8, 8a | Written | Wire choice, marks |
| 7.6 transplant and null transplant | 9a | Written | Donor marks |
| 7.6 vessel move | 9b | Written | Vessel choice |
| 7.6 occlusion parts, grain, controls | 9c | Written | Run |
| 7.6 matched control crops | 9d | Written | Wire and vessel choices |
| 7.7 first input set and top-hat measurement | 10a, 10b | Written | Marks, GPU run |
| 7.7 difference channel | None | Deferred by the review | Motion and brightness handling |
| 8, questions 1-6 | 1a, 6, 10c, 11 | Written | Runs above |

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

## Iterations

| Iteration | Found | Result |
|---|---|---|
| 1 | Operations and notebook missing | Written |
| 2 | Control crops probed at the wrong size, silent occlusion drops, vessel baseline mismatch, worker pool forked after CUDA | Fixed |
| 3 | No new gap in a re-read of the changed cells (9c, 10b, 10c, vessel helpers). Static checks only: cell structure, empty outputs, module names | Waiting on the owner |

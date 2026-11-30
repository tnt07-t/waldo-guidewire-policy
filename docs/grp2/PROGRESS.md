# Group 2 — Transformer models

## ViT experiment status — evidence through November 9, 2026

Five frozen-encoder development runs are complete. Last-block adaptation saved eight epochs before its 20-minute overall deadline; best saved validation balanced accuracy (BA) was **57.03%**, versus **61.13%** for summary-static. Final checkpoint reload and frozen-state verification were not saved. This is a budget-limited result, not a converged sixth run or proof against adaptation. Test data remain reserved.

Read [experiment design and interpretation](GRU_TRIAL.md), [current handoff](GRU_DEBUG_HANDOFF.md), and [poster source and aggregate data](https://github.com/tnt07-t/waldo-guidewire-policy/blob/5e4a97cbd02183524fa031bf4971d54f214c950a/tran/MIDPOINT.md). The milestones below retain real-run evidence, unsuccessful attempts and verification limits; historical proposals are not current instructions to rerun experiments.

The historical experiment revision remains pinned at [`tran/vit-gru-debug` `5e4a97c`](https://github.com/tnt07-t/waldo-guidewire-policy/blob/5e4a97cbd02183524fa031bf4971d54f214c950a). Package-compatible experimental runners and saved-result tools are now prepared locally on main; weak results remain reproducible evidence, not a selected default/final policy.

**Integration state — November 30:** upstream/documentation merge `3bb27f3` and review-tools commit `3bae73f` are committed on main, with no push. Experimental package/encoder, fixture compatibility and current documentation are included in this second scoped integration change. Tran approved the displayed complete second commit message on November 30; finish integration before creating a different-work branch.

## Proposed scope — supplied by project owner

- ViT–GRU: replace CNN with a pretrained vision transformer, retaining GRU and consistent inputs.
- CNN–temporal attention: replace GRU with temporal self-attention, retaining CNN and consistent inputs.

These are team proposals, not confirmed course requirements. Friday task ownership is recorded below; exact architecture ownership remains open. The shared optional JEPA extension remains in the approach notes.

## CNN–attention status — 2026-11-05

The latest+goal MLP can now fit training data after embedding standardization,
but generalization remains weak. No final model is selected; reserved test data
remains untouched. [Experiment results](ATTENTION_EXPERIMENTS.md) hold the evidence;
[setup](CNN_ATTENTION.md) holds architecture and commands.

| Milestone | Finding / decision |
|---|---|
| Nov 3: integration and comparison | Eight-case attention fit passed. Selected validation BA: latest .597, mean .601, attention .500. Mean/attention cost about four times the same-case latency of latest. |
| Nov 4: learning and input diagnostics | Training improves while validation deteriorates. Final attention is more sensitive to the goal than historical imagery; this does not identify marker understanding or prove history is noise. |
| Nov 5: classifier failure isolated | Raw latest+goal ReLU had all 64 hidden units inactive. LeakyReLU restores gradients; training-only feature standardization restores fitting. |
| Nov 5: regularization comparison | Standardized reference: train/validation BA .964/.588 at epoch 8, 1.000/.510 finally. Dropout .3 gives .584 selected validation BA; decay .01 gives .588. Neither clearly improves the primary metric. |

**Next:** retain the standardized LeakyReLU reference (dropout .1, decay .001).
Investigate transferable episode associations and matched input controls before
capacity sweeps. Standardization currently supports latest+goal only; extending
other heads would require implementation. Historical-input benefit and metadata
necessity remain unresolved. Width 32/64/128 and position on/off are available
but untested. No additional experiment is queued.

## Presentation and evidence handoff

Tran’s [three-page presentation section](https://docs.google.com/document/d/1O2SfqUBcanN61GzJZBzdgv33XBrKP_5Z1KFOZf46p2A/edit?tab=t.4uk3lnqxhsj2) explains six successive experiments with five architecture diagrams and a comparison chart.
PDF inspection confirmed three pages for Tran; Sabrina’s text and embedded-image identities were preserved in readback.
Six Sheets detail tabs contain 305 epochs (73/52/72/62/38/8) and 12 accuracy/loss chart objects; values matched the supplied aggregate CSV, but native chart rendering remains unverified.
The [pinned presentation source and exact aggregate data](https://github.com/tnt07-t/waldo-guidewire-policy/blob/5e4a97cbd02183524fa031bf4971d54f214c950a/tran/MIDPOINT.md) retain workbook links, selected/final metrics and figures.
Only approved aggregate measurements are shared; real images, case records, features, weights and full reports remain on Perlmutter.

## Milestone record

### Upstream and experimental-code integration — November 27–30, 2026

**Completed base/change in scope:** upstream/documentation merge `3bb27f3` (parents `ba96a8f`, `311d219`) was committed with the approved complete message; that base was ahead 2/behind 0 and was not pushed. Its custom delta was five documentation files; teammate scope/attention status and upstream package layout were preserved. Existing work was backed up, with presentation assets and unrelated files retained.
Tran clarified that evidence-only integration was too narrow and requested appropriate current updates before different work. The sibling historical feature checkout remains clean at published `5e4a97c`; current preparation is on main, not a new branch.

**Local implementation:** `guidewire/vit_policy` ports late/early-goal GRU, static/grid and last-block models with bounded debug/train runners and tests. Four model files retain their feature-original non-import syntax trees; recipes/caps are unchanged. Shared loader/preprocessing are untouched; the encoder adds only opt-in `encode_latest`/`encode_latest_grid` methods. Package imports, module-based workers and repository-relative provenance hashes are adapted.
Current shared probes remain; the duplicate historical standalone evaluation module was not imported. Saved-result review/plot tools live under `guidewire/evaluation`, with notebook and curated six-step aggregate history including completed grid and budget-limited adaptation. Discovery includes established grid/adaptation roots; unknown verification remains distinct from failure. No presentation assets or restricted files were imported, and no final/default policy is selected.

**Verification and unsuccessful checks:** baseline snapshot `3bb27f3` ran 150 tests with three failures from obsolete synthetic fixtures missing `clean_paths`/`goal_xy`; those fixtures were corrected without changing production schema. Initial port failures from old mock paths, fixture fields and notebook location were also corrected.
The isolated environment uses torch 2.15, Pillow 13, NumPy 2.5.5, scikit-learn 1.9.1 and torchvision 0.29.2. The full integrated suite passes **222 tests in 14.114 s**, including actual subprocess worker-help smoke checks without data/weights, provenance paths and freeze/reload behavior. Synthetic SVG output parses and overwrite rejection passes; whitespace, syntax, stale-import and empty-notebook-output checks pass.
These are synthetic/local checks, not new pretrained, GPU, training or accuracy evidence. No real-data access or SSH occurred.

**Completed review tools/approved integration:** on November 30 Tran approved the displayed first message; `3bae73f` (parent `3bb27f3`) commits exactly seven files: review/plot modules, review notebook, experiment guide/history, review tests and docs index. Exact staged scope and whitespace passed; standalone review checks passed 12 tests. The experimental package, opt-in encoder, model/tests, fixture compatibility and current docs are included in this second scoped integration change; Tran approved its displayed complete commit message on November 30. No push, new branch, SSH or new training occurred; finish agreed integration before different work and push only on explicit request.

### Evidence and runtime audit — November 9

**Question/result:** reviewed why adaptation saved only eight epochs and whether weak results establish inadequate visual information. Read debug code at `5e4a97c` and supplied aggregates; no new run or profiling.
The second attempt hit its 1200-second outer wall deadline, not epoch/update ceilings or patience. The first hit its 120-second training cap after nine updates and zero scored epochs; neither establishes a crash/OOM.
Repeated seven-image decoding for a two-image model, serial microbatch 1, frozen-prefix forward passes and full scoring are code-derived costs; their hardware/runtime shares remain unmeasured.

**Scientific corrections:** linear probes already existed; six frames come from the dataset with variable offsets, not an optimized history-length choice. Static heads retain numerical history, and coarse-grid failure does not reject spatial information.
Local 65.00%/63.75% accuracy rows are individual summary-static/grid results; the external mean-history chart/text discrepancy remains unverified.
Historical inspection of `origin/static-evaluation` `10094aa` found newer MLP/temporal-attention code absent from then-local main. Current upstream includes it under `guidewire/temporal/`.
Sabrina’s mean-history gains concern unordered imagery and do not establish useful temporal ordering. See the [audit reference](GRU_TRIAL.md#evidence-and-runtime-audit--november-9-2026) for architecture/objective differences, workload counts and limits.
**Next decision:** verify saved adaptation provenance and presentation sources, then agree on bounded component profiling before further implementation or compute.

### Last-block adaptation and bounded attempts — November 4–6

**Hypothesis/change:** similar frozen-encoder scores motivated adapting task-specific visual features rather than another temporal width. Tran chose the full final ViT block plus unchanged summary-static head; earlier blocks and separate final norm remain frozen.
Shared goal/latest branches use a fresh classifier, Adam block/head rates `1e-5/1e-3`, zero decay, unweighted CE and effective batch 32 accumulated from physical batch 1. These inherited settings are not proven optimal.
Model implementation followed `69b82db`; trainer/model/tests were published at `5d6407c`, followed by cap/test changes. Exact second-run remote revision and remaining saved recipe fields were not supplied.
[The training/checkpoint contract](GRU_TRIAL.md#last-block-training-and-checkpoint-contract) owns implementation, storage and reconstruction details.

**Verification:** 12 focused synthetic model/trainer tests covered selected-weight updates, frozen invariance, accumulation equivalence, validation isolation, base mismatch, reload parity and limits. Full local suite passed 102 tests in 2.746 s; Tran reported 102 passing on Perlmutter in 5.669 s.
Initial local checks failed because the temporary environment lacked torch and then scikit-learn; repairing that isolated environment resolved both. Synthetic checks use invented backbones/cases, not real pretrained accuracy.
Actual-pretrained readiness subsequently passed (Tran-reported), separate from training success.

**First attempt:** reported `worker_failed`; saved fields establish `training_time_limit`, exit 2, nine updates, zero scored epochs, training 120.276539 s/process 129.040856 s, frozen unchanged true and reload false.
Peak allocated CUDA memory was 231875072 bytes. The parent masked a budget stop; exact interruption location is unknown, with no crash/OOM evidence or selected accuracy result.

**Second attempt:** `lastblock-summary-adam-split0-seed0-02` used 1200-second training/evaluation and overall caps. Eight epochs were saved before `overall_time_limit`, process 1200.3696716909762 s, exit 124.
Best saved epoch 3/27 updates: train loss .6552091837, BA .5331716192; validation loss .6673749685, accuracy .625, BA .5703324808, confusion `[[7,27],[3,43]]`.
Last saved epoch 8/72 updates: train loss .6093232036, BA .5375682232; validation loss .6808560491, accuracy .5875, BA .5223785166, confusion `[[3,31],[2,44]]`.
These are snapshots, not the full history. Checkpoint exists, but final reload/frozen-state fields were not saved; missing checks are unverified, not failures or successes. Equal outer/inner caps leave no guaranteed cleanup reserve.

**Meaning/next decision:** best BA 57.03% trails frozen-static 61.13% by 4.09 points; adapted/static correct counts are 7/43 versus 12/40 for RETRACT/ADVANCE.
Training BA near 53% with ADVANCE preference is not near-perfect memorization. Improving train loss with deteriorating validation supports concern, but this budget-limited attempt does not establish convergence or failure of fine-tuning generally.
Review saved recipe/checkpoint validity and runtime feasibility before choosing further work; allocation termination was reported, but full disappearance from the queue was not supplied.

### Spatial representation and scientific review — November 4

**Hypothesis/change:** preserve rough latest/goal locations with frozen 37×37 tokens pooled to 4×4 and a shared 384→16 projection, retaining movement metadata and static Adam/no-decay settings.
The 39,890-parameter head differs from summary-static’s 50,114, so this is not a capacity-matched spatial ablation. Grid was published at `69b82db`; eight supplied source hashes match that commit despite saved `git_dirty=true`.
Saved recipe confirms split 0, seed 0, batch 32, lr .001, hidden 64, 100-epoch/900-update ceilings and patience 20; unrecorded files and dirty-state cause remain unknown.

**Verification/outcome:** 90 synthetic tests passed locally and on Perlmutter; checks included spatial ordering, prefix exclusion, used-input gradients, freeze/reload and trainer safeguards.
A separate actual-checkpoint readiness attempt produced only cancellation messages: inconclusive, not a model failure. Later real training completed 38 epochs/342 updates, selecting epoch 18.
Selected train/validation BA .5810491207/.5965473146; selected validation accuracy .6375, loss .6584459543, confusion `[[11,23],[6,40]]`.
Final train/validation BA .6966646452/.5748081841; final validation loss .7822965384, confusion `[[11,23],[8,38]]`. Exact remaining aggregates are in the pinned presentation evidence.
Freeze and reload passed; extraction/head/process were 76.82/1.40/88.16 s. Allocation revocation was reported. These times are not per-decision latency.

**Meaning/next decision:** grid is one correct validation case below static, with lower selected training discrimination and later overfitting; neither absent visual signal nor a class-weighting remedy is established.
Read-only scientific review retained competing explanations: score/cutoff effects, representation/fusion, limited independent data and proxy-label ambiguity. Existing linear-probe AUC/error aggregates could discriminate some hypotheses but do not measure grid ranking.
Grid probabilities were not persisted; replay would require separately scoped compute. Stronger regularization, explicit latest–goal interactions and a targeted case/reversal audit remain proposals, not executed tuning or automatic next runs.
Independent experiment-review tooling was published at `cd6b2eb`; 11 synthetic review tests passed, but real private-notebook rendering remained unverified. See [the handoff](GRU_DEBUG_HANDOFF.md) for reusable operation details.

### Frozen comparisons: goal access and static control — November 3–4

**Common protocol:** episode-separated split 0, seed 0, 267 training/80 validation/69 reserved test cases; fresh heads, training-only metadata scaling, frozen DINOv2 and validation-BA checkpoint selection.
Labels proxy operator actions. [The comparison reference](GRU_TRIAL.md#implemented-comparison-protocol) owns dimensions/settings; comparisons vary capacity and reuse a small validation set, preventing strong causal or superiority claims.

**Early goal:** repeat goal features at each GRU step while retaining late fusion and 64 hidden units (`422e61e`); parameters rise 115,650→189,378. Synthetic wiring/reload suite passed 61 tests locally and remotely.
Real run completed 72 epochs/648 updates, selected epoch 52: validation BA .608696, accuracy .625, confusion `[[17,17],[13,33]]`; freeze/reload passed.
Extraction/head/process 117.13/3.04/153.38 s. Curves show continued overfitting; supplied run transcript did not independently verify all saved provenance. Two more correct cases than baseline do not establish route understanding.

**Summary-static control:** remove recurrence and earlier visual frames, retain latest+goal and all movement metadata (`aa1496a`); 50,114 parameters. All 69 synthetic tests passed locally/remotely, including two-image extraction and legacy reload.
Real run completed 62 epochs/558 updates, selected epoch 42: validation BA .6112531969, accuracy .65, loss .8513572812, confusion `[[12,22],[6,40]]`; freeze/reload passed.
Extraction/head/process 77.60/1.79/87.97 s. Saved configuration/source cleanliness were not fully inspected; selected/final exact aggregates are preserved in pinned evidence.
Static’s small BA advantage over early goal (.26 points) does not establish useless visual history; class tradeoffs, capacity, repeated selection and 80 related cases limit interpretation. Per-decision latency remains unmeasured.

### First full GRU and regularization comparison — November 3

**Hypothesis/setup:** after tiny fitting, test generalization with a fresh frozen-ViT/GRU64 head (`69fd063`): Adam .001, batch 32, zero decay, at most 100 epochs/900 updates, patience 20.
The separate trainer adds episode isolation, training-only scaling, bounded reporting and verified reload; 51 synthetic tests passed. Actual run at `c17a16e` completed 73 epochs/657 updates, selecting epoch 53.
Selected train/validation BA .8720/.5921; validation accuracy .575, loss .90499, confusion `[[24,10],[24,22]]`. Final training BA .988 versus validation .522 and rising validation loss support overfitting; the selected peak was isolated among supplied points.
Freeze/reload passed; extraction/head/process 119.80/3.18/139.55 s. These are training/extraction costs, not online latency.

**Controlled follow-up:** change only optimizer/decay to AdamW/.01 (`481e517`), retaining model and protocol; 54 synthetic tests passed. Saved revision/settings match intent, but `git_dirty=true` leaves exact cleanliness unresolved.
Run completed 52 epochs/468 updates, selected epoch 32: train/validation BA .747483/.574808, validation accuracy .6125, loss .800831, confusion `[[11,23],[8,38]]`.
Final train/validation BA .859521/.562020, validation loss .861152: later overfitting persists. Freeze/reload passed; process 126.36 s; an empty queue later confirmed allocation release.
Lower selected BA despite higher accuracy is a class-recall tradeoff, not improvement under the agreed metric. Strong final training RETRACT recall rejects permanent inability to fit that class. This single run does not establish a general decay effect.
**Next question then:** earlier goal conditioning, followed by a matched static control; these completed comparisons are recorded above rather than left as pending proposals.

### Tiny fitting and representation diagnostics — November 2–3

**Question/change:** before full training, verify the 115,650-parameter late-goal head can learn eight balanced training cases with a frozen encoder. Implemented at `b9d1bdf`; 44 local synthetic tests covered wiring, scaling, updates, freeze and limits.
Tran’s Perlmutter run completed 300 updates: loss .775900→.000129, accuracy .5→1; finite gradients, changed head and unchanged encoder reported true. Extraction/head/process 3.06/1.10/17.29 s on A100; allocation cancellation confirmed.
Tiny fitting establishes plumbing/capacity on those cases, not generalization. The private report was dirty; supplied status showed untracked bytecode/viewer output, with no tracked edits reported.

**Diagnostic limit:** one-frame masking from `0c4cbee` changed tip summaries less than background controls; goal-image comparison worked but marker sensitivity was not quantified. This does not prove missing wire information or temporal usefulness.
Tran chose direct temporal testing instead of more masking. [Diagnostic notes](VIT_DIAGNOSTICS.md) preserve measurements; linear probes and whole-image features remained imperfect evidence about task relations.

### Data loading and encoder preparation — October 30–31

**Foundation:** original-resolution reader `922f200` preserves goal plus six ordered histories and metadata; six invented-data checks and one real training-case decode passed (seven RGB 1065×1050 images, 267 cases in the chosen partition).
Preparation `a4d47a9` uses RGB, proportional bicubic fit/mean-color padding to 518×518 and checkpoint normalization without cropping/augmentation; five preparation tests passed locally/remotely.
Inference-only DINOv2 Small/14 encoder `2834bb8` with comment follow-up `2b82710` passed five invented-backbone checks. Actual pretrained CPU extraction returned finite goal `[384]`/history `[6,384]`; two-case grouped/chunked outputs matched separate extraction within tolerance.
Public weights loaded in the existing module environment (torch 2.13.0+cu130, timm 1.0.30). Earlier system-Python/PIL discovery failure was resolved by interpreter selection; terminal success did not verify the notebook kernel.

**Meaning/next step then:** preparation, finite features and inspected bookkeeping worked, not dataset-wide semantic alignment, useful representation or prediction quality. Tran found previews suitable, with unspecified coverage.
Notebook display cells were shared output-free at `5a22202`; real notebook material stayed on Perlmutter. [Dataset notes](../DATASET.md) and [ViT preparation reference](VIT_TRIAL.md) retain reusable geometry/data guidance.
The next hypothesis was bounded temporal-head learning; its tiny-fit and development results are recorded above. Official final split/reporting details, independent-seed replication and end-to-end inference latency remain unresolved.

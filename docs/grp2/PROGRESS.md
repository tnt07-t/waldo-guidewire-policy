# Group 2 — Transformer models

See [benchmark progress](../BENCHMARK_PROGRESS.md) for the latest geometry votes, integrated pipeline results, and controlled comparisons.

## ViT experiment status — evidence through November 9, 2026

Five frozen-encoder development runs are complete. Last-block adaptation saved eight epochs before its 20-minute overall deadline; best saved validation balanced accuracy (BA) was **57.03%**, versus **61.13%** for summary-static. Final checkpoint reload and frozen-state verification were not saved. This is a budget-limited result, not a converged sixth run or proof against adaptation. Test data remain reserved.

See the [experiment journal](EXPERIMENT_HISTORY.json) for individual runs, [aggregate metrics](../../tran/MIDPOINT.md) for model comparisons and [review instructions](EXPERIMENT_REVIEW.md) for saved results.

## Current poster comparison — December 6

The completed poster comparison follows the input proposal in section 5.7 of preprocessing revision `bb54922`. The crop arm uses raw 512-pixel goal-centered crops of the unmarked goal and latest frame, together with metadata. Masks serve only as diagnostics in this comparison.

| Split-0 validation input | Balanced accuracy | Accuracy | RETRACT recall (34 cases) | ADVANCE recall (46 cases) |
| --- | ---: | ---: | ---: | ---: |
| Full frame, marked goal | 61.1% | 65.0% | 35.3% (12/34) | 87.0% (40/46) |
| Raw 512-pixel crop, unmarked goal | 61.1% | 66.3% | 26.5% (9/34) | 95.7% (44/46) |

Both balanced accuracies round to 61.1%. The notebook displayed a crop-minus-full difference of −0.1 percentage points. The crop yielded four more correct ADVANCE predictions and three fewer correct RETRACT predictions. Results come from the supplied terminal output for one seed. Private run artifacts were not independently inspected. To distinguish the effect of cropping from the effect of removing the marker, the complementary conditions would be an unmarked full frame and a marked 512-pixel crop.

For input checks, use the [poster review](../../notebooks/dino_poster_split0_review.ipynb) and [logo-free crop review](../../notebooks/dino_poster_logo_free_review.ipynb). The [benchmark log](../BENCHMARK_PROGRESS.md) separates the screened subset from the full-frame comparison.

# nnU-Net 2D wire-segmentation pilot and next steering experiment

This note records the completed 2D nnU-Net wire-segmentation pilot on branch `suhani/nnunet` (Perlmutter implementation commit `a8c6847`) and specifies the next ADVANCE/RETRACT comparison on Split 0. Only aggregate results and qualitative observations are included, following [DATASET.md](../DATASET.md); images, masks, annotation coordinates, case IDs, and checkpoints remain on Perlmutter.

## 1. Implementation and verification

- `guidewire/nnunet/export.py` exports 2D PNG datasets and writes five episode-grouped folds (`splits_final.json`). Wire targets are rasterized manual traces; the wire export uses `tune` marks by default so the separate annotation holdout stays reserved.
- `guidewire/nnunet/evaluate.py` computes aggregate Dice, IoU, clDice, centerline precision/recall, connected components, and predicted mask area.
- `scripts/nnunet/env.sh` and `scripts/nnunet/run.sh` configure the Perlmutter scratch environment, planning, training, and inference.
- All 7 unit tests in `tests/test_nnunet.py` passed on Perlmutter, including the synthetic episode-grouping check.
- **Dataset 599 (workflow smoke test):** 10-case Frangi vessel pseudo-label export passed integrity checks and preprocessing, verifying the end-to-end pipeline.

## 2. Wire-segmentation pilots

### Dataset 502 (initial pilot)

Exported from a personal annotation CSV: 11 tune cases (fold 0: 8 train, 3 validation). Observed raw pseudo-Dice peaked early at 0.363 and later fell to around 0.20 while training loss improved. A best checkpoint was saved, but no full-image evaluation metrics were recorded for Dataset 502.

### Dataset 503 (shared team annotations)

Exported from the team's shared CSV (50 saved marks total). The tune-only wire export yielded **29 cases**, all of which passed planning and preprocessing. Fold 0 used **23 training** and **6 validation** cases; the separate annotation holdout remained reserved.

**Model and training setup:**
- 2D nnU-Net v2 (`nnUNetResEncUNetMPlans`, `nnUNetTrainer_250epochs`).
- Two input channels: newest grayscale history frame and its black top-hat response.
- Targets: rasterized manual wire traces.
- 512 × 512 patches, batch size 13.
- The Slurm allocation ended after 46:46 with status `COMPLETED (0:0)`. The training log confirms 67 completed epochs (0–66) and ends after epoch 67 starts; the run did not finish its intended 250 epochs, and the reason it ended early was not established.
- Full-image inference ran fold 0's `checkpoint_best.pth` on its six validation cases.

### Dataset 503 fold-0 full-image validation

| Metric | Value |
|---|---:|
| Cases | 6 |
| Dice, mean / median | 0.810 / 0.813 |
| IoU, mean | 0.684 |
| clDice, mean | 0.972 |
| Centerline precision / recall | 0.950 / 0.995 |
| Connected components, mean | 3.0 |
| Predicted mask area, mean | 0.11% |

**Visual review and limits:**
- In the inspected examples, the predicted mask closely followed the visible guidewire, consistent with the centerline metrics on this fold.
- An average of 3.0 connected components per mask warrants checking for breaks or stray fragments.
- Tip localization error was not measured.
- These are fold-0 validation metrics from a checkpoint selected using that same fold; the separate annotation holdout was not evaluated.
- Do **not** claim Dataset 503 improved over Dataset 502 due to annotation count: they used different fold-0 validation cases, and Dataset 502 has no recorded full-image score. A direct comparison would require both checkpoints to predict the same reserved cases.

## 3. Project status and next experiment (no-GRU)

The nnU-Net pilot evaluates a learned wire-mask generator only. The December 12 Split 0 pipeline run measured heuristic steering features: heuristic crop + geometry led that development run at 70.16% mean balanced accuracy, with 82.35% RETRACT recall and 57.97% ADVANCE recall across three seeds. Downstream **ADVANCE/RETRACT** performance with nnU-Net masks is still unmeasured. The project has already chosen a **no-GRU** setup. The completed heuristic run is recorded in [DETECTOR_PIPELINE.md](DETECTOR_PIPELINE.md). The teammate’s 69.0% result stays separate from both the segmentation scores and the 70.16% heuristic reference.

The next steering steps are to repeat the heuristic setup on Split 1, run a matched heuristic-versus-nnU-Net comparison, and benchmark the trained pipeline with the classifier head loaded once and reused. The remaining matched nnU-Net comparison on steering **Split 0** is:

1. **Baseline:** frozen ResNet-18 latest-frame + goal embeddings with the existing logistic probe (`guidewire/evaluation/probes.py`). Keep metadata identical across arms if the baseline includes it.
2. **Baseline + nnU-Net wire features:** start with normalized wire centroid, mask area, and a missing-mask flag. Add wire-to-goal displacement only once coordinate alignment is verified. Tip-based features require a validated endpoint rule first.
3. **Matched controls and leakage prevention:** keep steering cases, encoder, classifier fitting procedure, and evaluation metric fixed across arms. Generate validation features with a segmenter trained only on steering-training episodes. Use out-of-fold mask predictions for any annotated steering-training episodes that the segmenter would otherwise have seen.
4. **Metrics to report:** validation balanced accuracy, both class recalls (`RETRACT` and `ADVANCE`), delta versus baseline, and end-to-end inference latency against the sub-second target. Retain the metadata-only BA of **0.547** ([EVALUATION.md](../EVALUATION.md)) as a documented reference.
5. **Optional heuristic arm:** if time permits, add a matched baseline + heuristic wire-feature arm using the existing strongest-piece preprocessing to test whether nnU-Net adds value beyond the simpler wire detector.

## References

- Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18, 203–211.

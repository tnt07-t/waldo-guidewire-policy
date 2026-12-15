# Frozen feature probes

Follow the [Perlmutter setup](../README.md#reproduce-the-main-runs). Use 32 CPU cores per GPU and keep the Hugging Face cache in scratch to avoid home directory file locking errors. Choose a fresh output directory for each run.

```sh
python -m guidewire.evaluation.probes \
  --split-position 0 \
  --encoders dinov2 resnet18 \
  --device cuda \
  --benchmark \
  --output-dir "$PSCRATCH/waldo-evaluation/dev-static-01"
```

The runner requires data/output beneath personal `$PSCRATCH`, rejects existing output directories, and has no test-evaluation option. It holds train/validation features in memory for reuse across heads; it does not save a persistent feature cache or model checkpoint. Public pretrained weights may download; no image upload is performed.

## Development protocol

- Check row duplicates, cross-partition row/episode overlap, and two-class coverage in training/validation before image extraction. Test membership is inspected for separation only; no test images, features, predictions, or label-based metrics are used.
- Fit `StandardScaler` and classifier on training only. Use balanced class weights and a fixed probability threshold of 0.5. For each feature design, select C from 0.01, 0.1, 1 by validation balanced accuracy; exact ties prefer smaller C (stronger regularization). Convergence failures stop the run.
- Report train/validation accuracy, balanced accuracy, per-class recall, and confusion matrices (rows=true, columns=prediction; order RETRACT=0, ADVANCE=1). Supplement with ROC AUC, advance average precision, log loss and Brier score. Class-weighted probabilities should not be assumed calibrated; no calibration claims follow from these scores.
- Bootstrap whole validation episodes with a fixed seed for 95% balanced-accuracy intervals. Skip resamples lacking either class and report valid counts. These intervals are conditional on the chosen fit, not corrected for regularization/design selection. Overlapping intervals are not a formal paired significance test.

Validation guides model selection. Treat the scores as development estimates and keep the test partition reserved.

Outputs, all kept on Perlmutter:

- `summary.md`: comparison table with train/validation balanced accuracy and recalls, followed by automatic paired input-design score differences and investigation prompts. These prompts describe hypotheses, not established causes or statistical significance.
- `metrics.json`: full metrics, C candidates, episode intervals, feature counts/constant-feature counts, split/fold, software versions, code commit/dirty status, device and preprocessing. Extraction wall time is not online inference latency.
- `validation_predictions.private.json`: labels, case/episode/row references and advance probabilities aligned across experiments. Use these to review disagreements and high-confidence errors locally. Never commit or paste this file externally. Share only permitted aggregate findings after reviewing them.

`--benchmark` adds five warm-ups and 20 synchronized repetitions of one in-memory training case for each encoder. It times two images (goal + latest frame), one image per encoder call; reports median/p95 preparation, encoding, total and CUDA peak allocation. Encoding includes CPU-to-device transfer. It excludes disk loading, classifier, metadata, and history averaging. Both backbones can be resident, so total peak allocation includes both; it is not isolated model memory. This component timing is useful for initial comparison, not the final full-policy batch-one latency benchmark. Repeated same-case timing is a controlled microbenchmark, not workload-wide p95.

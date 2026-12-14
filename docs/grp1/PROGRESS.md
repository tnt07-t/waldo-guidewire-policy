# Group 1 — current training setup

See [benchmark progress](../BENCHMARK_PROGRESS.md) for the latest detector, steering, and latency results across both groups.

The working architecture is frozen ResNet-18, shared LayerNorm and 512-to-64
projection, a one-layer GRU with hidden size 64, and a 128-to-64-to-2 MLP. The
head has 67,586 trainable parameters. Depth/time normalization uses training
statistics. The goal is a separate reference, not a history step.

The classifier returns probabilities in class order `[RETRACT, ADVANCE]`.
Training and evaluation pass `return_logits=True` for class-weighted
cross-entropy. Softmax is not an overfitting remedy.

The shared frozen-feature evaluation (scikit-learn probe on detached ResNet features, CNN kept frozen) is recorded in [EVALUATION.md](../EVALUATION.md); it does not verify this GRU path.

## Regularization comparison and CSV recording

The trainer now provides a true unregularized `baseline` (weight decay, dropout
and feature noise all zero), plus `light`, `medium` and `heavy` weight-decay
presets of 0.01, 0.1 and 1.0. All four use 200 epochs by default, dropout/noise
off, and identical architecture and training controls. These strengths are
candidates, not validated improvements. See [the hypotheses, settings and
run commands](NEXT_EXPERIMENTS.md).

The old baseline remains available as `legacy-baseline` (weight decay 1.0,
dropout 0.3, noise 0, 200 epochs). `moderate`, `strict` and `extra-strict` preserve
their previous 50-epoch, noise-1/2/3 configurations. Historical results from
these settings do not describe the new unregularized control.

Run on Perlmutter inside an allocation with `DATA_DIR` configured:

```sh
python -m guidewire.cnn_gru.train --data-dir "$DATA_DIR" --split-position 0 \
  --sweep --seeds 0 1 2 \
  --output-dir "${PSCRATCH:?PSCRATCH must be set}/waldo-regularization/split0-trial1"
```

The sweep saves per-epoch CSVs for all four presets and all three seeds, plus
`summary.csv` with final-window metrics and paired baseline differences. A single
run can save with `--config light --metrics-csv PATH`. CSVs record training and
validation accuracy/loss, additional classification metrics, and effective run
settings. Completed rows are flushed immediately and existing outputs cannot be
overwritten. Without a CSV option, single runs remain terminal/in-memory only.

Learning rate defaults to 0.001, batch size to 16, and summary window to 20.
Training completes the requested epoch count; there is no best-epoch selection,
early stopping or checkpoint saving. `run(args, features=...)` still returns the
final model and metrics; `echo=False` suppresses terminal output.

Optional controls include `--shuffle-train-labels` for a seeded training-label
null control, `--summary-window N`, and `--feature-cache` for frozen features in
an external Perlmutter directory. The trainer loads only training and validation
partitions. Real data, derived features and experiment outputs stay on Perlmutter.

## Local verification

Use synthetic inputs without accessing the private dataset or downloading weights:

```sh
python -m unittest discover -s tests -p 'test_cnn_gru_train.py' -v
```

All 35 synthetic training tests passed locally. Tests cover effective presets, CSV accuracy and interruption handling, matched
sweeps and baseline differences, preservation of inputs, and existing model and
training behavior. Real-data regularization outcomes remain unmeasured.

## nnU-Net 2D wire-segmentation pilot (`suhani/nnunet`)

A 2D nnU-Net v2 wire-segmentation workflow (`guidewire/nnunet/`, `scripts/nnunet/`, `tests/test_nnunet.py`, Perlmutter commit `a8c6847`) was implemented and verified (7/7 unit tests passing; 10-case Frangi smoke test Dataset 599 passing). On Dataset 503 (29 tune cases from the shared 50-mark CSV; annotation holdout reserved), fold-0 full-image validation (6 cases, `checkpoint_best.pth`, stopped after 67/250 epochs) achieved **0.810 mean Dice**, **0.684 mean IoU**, **0.972 mean clDice**, and **3.0 mean connected components**. Downstream ADVANCE/RETRACT performance with nnU-Net features is not yet measured. See [NNUNET_WIRE_PILOT.md](NNUNET_WIRE_PILOT.md).

## Split 0 heuristic detector pipeline — December 12

The end-to-end pipeline at `88e5775` completed a Split 0 development run with the heuristic detector, `--geometry-transformer`, and seeds 0–2. Split 0 used 267 training cases and 80 validation cases; test cases stayed reserved. Heuristic crop + geometry led the current Split 0 development run at **70.16%** mean balanced accuracy, with **82.35%** RETRACT recall and **57.97%** ADVANCE recall across three seeds. The geometry-transformer arms scored **64.56%** (`geometry`) and **68.61%** (`geometry_metadata_series`). `geometry_metadata_series` is spatial geometry with a depth-and-time series branch; it also uses patch geometry maps and vessel-distance bias. The 5,582.87 ms median and 5,602.98 ms p95 are timings for the in-memory heuristic crop-and-geometry path with a newly constructed head. Trained-model decision latency and geometry-transformer latency remain unmeasured. The teammate’s 69.0% result and the nnU-Net segmentation pilot stay separate. Missing-tip rate, localization error, wrong-end counts, the cause of the frame-shuffle drop, and test-set performance remain open. Next: repeat the heuristic setup on Split 1, run a matched heuristic-versus-nnU-Net steering comparison, and benchmark the trained pipeline with the classifier head loaded once and reused. Details are in [DETECTOR_PIPELINE.md](DETECTOR_PIPELINE.md).

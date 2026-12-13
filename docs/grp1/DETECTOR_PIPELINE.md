# Dual-detector ADVANCE/RETRACT pipeline

This note is the runnable crop + geometry path with `--wire-detector heuristic|nnunet`. It reuses notebook 08 cropping, the frozen ResNet-18 latest+goal head, Dataset 503 channel order, and the geometry-transformer series from `origin/main`. Crop localization uses the main-branch upper-quantile and midpoint shortcuts. Real images, marks, masks, predictions, and checkpoints stay on Perlmutter.

The reported 65.1% to 69.0% balanced-accuracy comparison is **not** in `tran/data-preprocessing` or `suhani/nnunet`. Closest committed settings are the 512 wire-localized crop, `latest_goal_mlp`, and the frozen logistic probes. This pipeline does not claim those unpublished numbers.

## Perlmutter

```sh
source scripts/nnunet/env.sh
export DATA_DIR="${DATA_DIR:-$PSCRATCH/CS5470_FinalProject/shorthorizon2}"
CACHE="$PSCRATCH/waldo-pipeline-cache/split0"
MODEL="$PSCRATCH/waldo-nnunet/results/Dataset503_GuidewireWire/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d"

python -m guidewire.pipeline \
  --data-dir "$DATA_DIR" --split-position 0 \
  --wire-detector heuristic \
  --seeds 0 1 2 --benchmark \
  --cache-dir "$CACHE" \
  --output-dir "$PSCRATCH/waldo-pipeline/heuristic-split0"

python -m guidewire.pipeline \
  --data-dir "$DATA_DIR" --split-position 0 \
  --wire-detector nnunet \
  --nnunet-model "$MODEL" \
  --nnunet-splits "$nnUNet_preprocessed/Dataset503_GuidewireWire/splits_final.json" \
  --seeds 0 1 2 --benchmark \
  --cache-dir "$CACHE" \
  --output-dir "$PSCRATCH/waldo-pipeline/nnunet-split0"

python -m guidewire.pipeline \
  --data-dir "$DATA_DIR" --split-position 0 \
  --compare \
  --nnunet-model "$MODEL" \
  --nnunet-splits "$nnUNet_preprocessed/Dataset503_GuidewireWire/splits_final.json" \
  --marks-csv "$PSCRATCH/waldo-wire-annotations/tip_marks_split0.csv" \
  --seeds 0 1 2 --benchmark \
  --cache-dir "$CACHE" \
  --output-dir "$PSCRATCH/waldo-pipeline/compare-split0"

python -m guidewire.pipeline \
  --data-dir "$DATA_DIR" --split-position 0 \
  --compare --geometry-transformer \
  --nnunet-model "$MODEL" \
  --nnunet-splits "$nnUNet_preprocessed/Dataset503_GuidewireWire/splits_final.json" \
  --seeds 0 1 2 --benchmark \
  --cache-dir "$CACHE" \
  --output-dir "$PSCRATCH/waldo-pipeline/compare-geometry-split0"
```

`--geometry-transformer` trains the existing geometry arm and the depth/time-only summary arm on detector masks. Heuristic masks are the strongest recurring piece on each history frame. nnU-Net masks are predicted for all six history frames with the same out-of-fold rule.

If the marks CSV is elsewhere, pass that Perlmutter path. Validation cases with a segmenter-training episode are dropped. Steering-training masks use the fold that held that episode out. A single fold-0 checkpoint cannot supply out-of-fold training masks.

## Simpler geometry vote

Use the heuristic history masks and the geometry-transformer feature path from this branch. Train the three depth/time-summary models on those features. Each decision uses one geometry extraction and a majority vote from the three fitted classifiers.

```sh
python -m guidewire.pipeline.geometry_vote \
  --data-dir "$DATA_DIR" --split-position 1 --device cuda --wire-input strongest-soft \
  --output-dir "$PSCRATCH/waldo-pipeline/geometry-vote-split1"
```

The command evaluates every validation case and writes aggregate accuracy, balanced accuracy, both recalls, and private checkpoints. It then replays up to 16 evenly spaced validation cases from decoded frames, with a fresh heuristic detection and geometry extraction for each case. The decoded-frame timer includes the vote and starts after loading. The file-to-decision timer also includes reading and decoding the saved images. Both report median and p95 after two warm-up cases. File timings may reflect a warm filesystem cache. The test partition remains reserved.

The strongest-soft mode keeps the selected history masks for recurrence and retains the continuous wire-filter response. On split 1 it reached 71.23% overall and 70.63% balanced accuracy, versus 57.53% and 56.49% for strongest-binary. Use strongest-binary to reproduce the earlier mask-only benchmark. Use original-soft to restore all recurring segments and the continuous response.

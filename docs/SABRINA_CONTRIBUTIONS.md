# Sabrina Zheng’s procedures and contributions

Balanced accuracy (BA) averages RETRACT and ADVANCE recall. The steering scores here come from development validation. The test partition stayed reserved in these runs.

## Frozen models and input controls

I added frozen ResNet-18 and DINOv2 evaluation, latest-frame and mean-history MLP controls, and temporal attention. I recorded per-epoch metrics, saved heads for diagnosis, tested input controls, and compared dropout and AdamW weight decay. Training-only feature standardization and LeakyReLU restored training fit. The follow-up experiments showed that stronger training fit did not reliably improve validation. [Procedures and experiment log](grp2/ATTENTION_EXPERIMENTS.md) · [Three-seed DINOv2 results](https://github.com/tnt07-t/waldo-guidewire-policy/commit/10094aa)

## Tip annotation, crop coverage, and endpoint audit

1. On Perlmutter, open the [blind tip annotation notebook](https://github.com/tnt07-t/waldo-guidewire-policy/blob/6614e65/notebooks/annotate_wire_tips.ipynb). Mark the physical tip before viewing detector overlays. Record invisible tips and keep tuning and annotation-holdout episodes separate. Both annotation groups came from steering-training episodes.
2. Compare native crop windows using the [annotation coverage procedure](https://github.com/tnt07-t/waldo-guidewire-policy/blob/6614e65/docs/grp1/PREPROCESSING_PHASE2_LOOP.md). The shifted 768 px window retained 16/19 visible annotation-holdout tips with a 32 px margin, versus 6/19 for the shifted 512 px window.
3. Inspect the goal and latest image after cropping. In a separate manual audit of 20 logo-free proposals, all 20 kept the latest tip and the goal marker visible, and 17 kept the tip visible in both images. [Manual review](https://github.com/tnt07-t/waldo-guidewire-policy/blob/97d02f3/docs/grp1/PREPROCESSING_PHASE2_LOOP.md)
4. Replay the [endpoint audit](../guidewire/diagnostics/evaluate_wire_endpoints.py) to distinguish missing detections from wrong ends. A wrong-end error means the chosen end was more than 10 px away and the opposite end was within 10 px. The later single-frame replay hit 12/19 within 10 px with three wrong ends and zero missed detections. The temporal baseline hit 1/19 with 16 missed detections. The earlier Phase 2 tuning audit used a separate 25 px criterion.
5. Keep image files, annotation coordinates, per-case predictions, and checkpoints on Perlmutter. Share only aggregate outputs.

```bash
python -m guidewire.diagnostics.evaluate_wire_endpoints --data-dir "$DATA_DIR" --marks-csv "$WALDO_MARKS_CSV"
```

## Preprocessing, geometry, and validation

| Contribution | Procedure and outcome |
|---|---|
| Matched GPU preprocessing | Wrote the [Slurm comparison](../scripts/preprocessing/compare.sbatch) for full frame, wire crop, and wire crop with masked-pixel filling. It holds Split 0, the DINOv2 encoder, the latest+goal MLP, and three seeds fixed. |
| Crop localization | Reduced median localization from 814.8 to 801.0 ms on 16 cases with identical boxes. A separate percentile comparison saved 2.4 ms at the median and preserved all 16 boxes. [Crop latency notes](grp2/GEOMETRY_TRANSFORMER.md#crop-latency-and-next-experiments) |
| Tip-independent geometry | Added wire-to-goal distance, distance change, and missingness flags to the [DINOv2 wire-crop experiment](../guidewire/temporal/wire_geometry_comparison.py). The three-seed mean rose from 65.13% to 69.01% BA on Split 0. Two of three seeds improved. |
| Geometry simplification and recall | Compared the full temporal series with depth and time only. The simpler vote averaged 66.66% BA across earlier splits 1–4 versus 63.62% for the full vote. A separate training-only threshold experiment reduced BA from 56.59% to 54.90%. [Original-wire comparison](BENCHMARK_PROGRESS.md#geometry-comparison-on-the-original-wire-features) |
| Integrated geometry vote and latency | Integrated the simpler vote with the detector pipeline. Holding the strongest-segment rule fixed, restoring graded wire evidence raised Split 1 BA from 56.49% to 70.63%. The graded variant averaged 66.76% on the earlier splits 1–4. I added separate timing for decoded-frame and file-to-decision paths. [Integrated tests](BENCHMARK_PROGRESS.md#integrated-vote-and-accuracy-checks) |
| Split 1 ResNet replication | Repeated Suhani’s heuristic crop + geometry setup. Mean BA fell from 70.16% on Split 0 to 59.59% on Split 1. [Replication results](BENCHMARK_PROGRESS.md#integrated-vote-and-accuracy-checks) |
| Five-fold evaluation | Ran two geometry-only votes on identical episode-grouped folds, using separate inner episodes for checkpoint selection. Original soft scored 57.14% and strongest soft scored 57.03% pooled BA across 347 cases. Strongest soft recalled more RETRACT and fewer ADVANCE cases. [Commands and complete results](grp1/DETECTOR_PIPELINE.md#episode-grouped-cross-validation) |

## Poster interpretation

Suhani’s matched Split 0 steering comparison reported 64.92% BA for crop only, 70.16% for heuristic crop + geometry, and 59.93% for nnU-Net crop + geometry. The nnU-Net comparison changes crop placement and the geometry derived from the detector. The five-fold result covers the separate geometry-only votes. [Matched results](https://github.com/tnt07-t/waldo-guidewire-policy/blob/2befd91/docs/grp1/DETECTOR_PIPELINE.md#split-0-matched-steering-comparison)

Andrew’s 98.30 ms median and 108.04 ms p95 came from an A100 timing run with decoded frames and a freshly initialized head. The trained geometry votes have separate file-to-decision timings. Tran’s newer profiling comparison used synthetic CPU cases. [Andrew’s timing](https://github.com/tnt07-t/waldo-guidewire-policy/blob/fbc5c90/docs/grp1/DETECTOR_PIPELINE.md#fifth-round-the-scan-labelled-side-by-side) · [Tran’s timing](https://github.com/tnt07-t/waldo-guidewire-policy/blob/288ff95/docs/BENCHMARK_PROGRESS.md#local-per-decision-latency-experiment--december-14)

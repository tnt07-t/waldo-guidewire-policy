# Waldo benchmark progress

Updated December 14, 2026. **Balanced accuracy (BA)** averages RETRACT and ADVANCE recall. **Overall accuracy** is the fraction of correct decisions. The supplied always-ADVANCE reference is about 62% overall accuracy and 50% BA. The figures below are development validation unless stated otherwise. The test partitions remain reserved. [Evaluation protocol](EVALUATION.md) · [Model architectures and data flow](MODEL_ARCHITECTURES.md)

## Steering experiments

| Run | Development result | Reason and limitation |
|---|---|---|
| Frozen ResNet-18 and DINOv2 probes | Split 0 BA: metadata 54.7%, DINOv2 goal only 60.9%, DINOv2 latest + goal 57.0%, ResNet latest + goal 54.7% | Cheap input controls. Adding full-image features sometimes increased training fit without improving validation. [Full probe table](EVALUATION.md) |
| CNN history heads | Initial split‑0 BA: latest MLP 59.7%, mean history 60.1%, temporal attention 50.0% | Mean history added little. The attention checkpoint predicted one class throughout validation. [Attention and regularization runs](grp2/ATTENTION_EXPERIMENTS.md) |
| DINOv2 temporal and static heads | Split‑0 BA: GRU Adam 59.2%, GRU AdamW 57.5%, early-goal GRU 60.9%, static 61.1%, grid 59.7%, last-block adaptation 57.0% | Tested goal fusion and spatial detail. The adaptation run timed out before its final checks. [Checkpoint metrics](../tran/selected_metrics.csv) |
| DINOv2 crops and filters | Marked full frame and raw 512 px crop both about 61.1% BA. Screened logo-free crop 60.1% BA, 62.5% overall, 44.1% RETRACT recall, 76.1% ADVANCE recall | Crops preserve local detail but can clip the wire. Raw crops also changed marker visibility. The screened run used 229 of 267 training cases and all 80 validation cases. [Crop runs and preprocessing variants](grp2/PROGRESS.md#current-poster-comparison--december-6) |
| Wire crop + tip-independent features | Split 0 mean BA over three seeds rose from 65.13% to 69.01% (job `63069678`). Seed pairs: 62.34→70.72%, 67.46→66.30%, 65.60→70.01% | Added latest wire-to-goal distance, distance reduction, and two missingness flags on 267 training and 80 validation cases. Improvement varied by seed. |
| Suhani’s heuristic ResNet crop + geometry | Split 0 **70.16% mean BA**, 82.35% RETRACT recall and 57.97% ADVANCE recall over three seeds. Mean overall accuracy was **68.33%**, calculated from the class counts and recalls. | Cropped ResNet goal/latest features plus geometry and depth/time. This is the 70% result. The detector-mask full and simpler transformers in that run scored 64.56% and 68.61% mean BA. [Split‑0 pipeline and seed metrics](grp1/DETECTOR_PIPELINE.md#split-0-heuristic-steering-benchmark--december-12) |
| Four versus six frames, with and without ResNet | Six frames without ResNet led across splits 0 and 1 with **68.71% mean BA** versus 64.88% with ResNet. | Removing ResNet improved ADVANCE recall in both windows on both splits. Four frames without ResNet was fastest. [Matched comparison](MODEL_ARCHITECTURES.md#four-frame-and-encoder-comparison) |

Andrew’s seed‑0 snapshot reported 56.8%, 66.1%, 65.2%, and 59.1% for full view, wire crop, crop + filling, and crop + wire enhancement. The progress log flags the metric headers and exact settings as pending verification. [Preprocessing log](grp2/PROGRESS.md#current-poster-comparison--december-6)

## Geometry comparison on the original wire features

Both arms use spatial wire and vessel maps. The simpler model keeps only depth and time in the series summary. They used identical cases and features within each split, seeds 0–2, up to 100 epochs, and patience 15.

| Split | Validation cases | Full mean BA | Simpler mean BA | Full vote BA | Simpler vote BA |
|---|---:|---:|---:|---:|---:|
| 0 | 80 | 63.60% | 65.84% | — | — |
| 1 | 73 | 64.22% | 61.09% | 65.87% | **69.16%** |
| 2 | 75 | 59.58% | 62.68% | 61.73% | **63.19%** |
| 3 | 72 | 60.45% | 67.56% | 62.59% | **66.43%** |
| 4 | 52 | 65.48% | 66.77% | 64.29% | **67.86%** |

The simpler vote led on splits 1–4, averaging **66.66% vs. 63.62% BA**. Some validation episodes overlap across splits. Its best overall accuracy was 69.86% on split 1. Jobs `63073869`, `63073922`, and `63087824` produced the matched runs. The split‑0 sweep also measured metadata 54.73%, series probe 58.44%, series-only 61.45%, visual 62.25%, and vessel-biased hybrid 63.38% BA (job `63060505`). A training-only threshold experiment reduced BA from 56.59% to 54.90%. [Geometry methods and rerun commands](grp2/GEOMETRY_TRANSFORMER.md)

On split 1, the two votes disagreed on 17 cases. Full geometry uniquely got 5 RETRACT and 2 ADVANCE cases right. The simpler arm uniquely got 2 RETRACT and 8 ADVANCE cases right. Both missed 15. Each uniquely recovered one of the 16 large-route-jump cases, so this audit gives little support for switching models based on those jumps.

## Wire, crop, and latency checks

- **Cleaning and vessel response.** Overlay masking reduced median near-overlay response from 0.355 to 0.037. Background flattening helped one example and changed little in two others. Frangi scaling raised the share of goals within 10 px of a candidate vessel mask from 9% to 47%. [Preprocessing diagnostics](grp2/GEOMETRY_TRANSFORMER.md#what-the-preprocessing-supplies)
- **Crop coverage and tip errors.** The shifted 768 px window retained 16/19 held-out annotated tips with a 32 px margin. The tuned tip rule hit 11/19 within 25 px, with five wrong ends among eight misses. In a separate 20-crop review, all retained the latest tip and target marker and 17 kept the tip in both images. These were samples from steering-training episodes. [Annotation audits](https://github.com/tnt07-t/waldo-guidewire-policy/blob/97d02f3d7b565cc693b49d7be5c9a679ce7a7f34/docs/grp1/PREPROCESSING_PHASE2_LOOP.md)
- **Detector alternatives.** A later 19-tip replay gave 12/19 within 10 px for the single-frame arm (3 wrong ends, 0 missed detections), 1/19 for temporal baseline (16 missed detections), and 0/19 for appearance and combined (9 missed detections each). The route pilot did not establish a better tip detector (jobs `63067939` and `63067125`). Tran’s layered vessel map and fixed-tip comparisons are separate diagnostics. Suhani’s nnU-Net scored Dice 0.810 and clDice 0.972 on six fold‑0 images. A matched steering result using out-of-fold nnU-Net masks remains open. [Vessel work](https://github.com/tnt07-t/waldo-guidewire-policy/tree/3fcf156) · [nnU-Net pilot](grp1/NNUNET_WIRE_PILOT.md)
- **Component timing.** Two-image preparation plus encoding took 46.83 ms for DINOv2 and 33.87 ms for ResNet at the median. Crop localization fell from 814.8 to 801.0 ms with 16/16 exact boxes (job `63060774`). A separate percentile test preserved 16/16 boxes with a 2.4 ms median paired saving (job `63067532`). Cached CPU classifier time was 6.3 ms for one head and 19.0 ms for three. Dropping unused image tensors preserved all 48 tested logits. [Encoder timing](EVALUATION.md) · [Crop timing](grp2/GEOMETRY_TRANSFORMER.md#crop-latency-and-next-experiments)
- **Pipeline timing.** Suhani’s split‑0 crop-and-ResNet benchmark took 5.58 s median / 5.60 s p95 on one repeated case with a newly initialized head. The trained transformer vote below times a different path. [Timing protocol](grp1/DETECTOR_PIPELINE.md)

## Integrated vote and accuracy checks

The split‑1 integrated vote with Suhani’s binary strongest-segment masks scored **57.53% overall, 56.49% BA**, with **14/34 RETRACT** and **28/39 ADVANCE** correct. Job `63090685` finished in 16:32. Its 16-case benchmark took **1.52 s median / 1.88 s p95** from decoded frames through fresh detection, geometry, and voting. The three trained heads took 4.81 ms median. PNG reading and decoding were outside the timer. [Integrated runner](https://github.com/tnt07-t/waldo-guidewire-policy/commit/4ae759e)

The original geometry vote scored **69.16% BA on the same split**. The integrated input narrowed the recurring set to one segment per frame and replaced the continuous wire response with that binary mask. The 12.67-point gap does not isolate either change. Array `63093493` holds the data, training, and vote fixed and tests two controls against the completed binary-mask run:

1. **Strongest + soft, completed:** keeping the strongest segment for recurrence and restoring the continuous response raised split-1 scores to **71.23% overall and 70.63% BA**, with **21/34 RETRACT** and **31/39 ADVANCE** correct. The run recovered 10 decisions and 14.14 BA points over the binary-input run on these 73 cases. The vote timed **1.47 s median / 1.78 s p95** on 16 decoded-frame cases, with 4.66 ms median for the heads. Job 63093493_1 finished in 17:24. This isolates the effect of retaining graded wire evidence in this model and split.
2. **Original soft, completed:** restoring the continuous response and all recurring segments scored **67.12% overall and 66.03% BA**, with **17/34 RETRACT** and **32/39 ADVANCE** correct. The 16-case decoded-frame benchmark took **1.36 s median / 1.64 s p95**, including 4.71 ms median for the heads. Job 63093493_2 finished in 16:06. Its BA was 4.60 points below strongest + soft in the same runner. This version uses the integrated code revision, so the historical 69.16% replay and this rerun remain separate.

The ResNet crop + geometry repeat (job `63093599`, 271 training and 73 validation cases) completed in 41:18. Split‑1 means over three seeds were **59.59% BA, 58.90% overall accuracy, 69.61% RETRACT recall, and 49.57% ADVANCE recall**. The three seed BAs were 60.71%, 60.75%, and 57.32%. The 70.16% split‑0 BA fell by 10.57 points on split 1. The benchmark took 6.38 s median and 6.55 s p95 for five repeats of one decoded case with the newly initialized crop head. The trained geometry vote’s 16-case benchmark uses a different timing protocol. Once accuracy is replicated, benchmark the selected trained pipeline with the same latency boundary and check whether the detector and crop can reuse one preprocessing pass. [Controlled wire-input code](https://github.com/tnt07-t/waldo-guidewire-policy/commit/cc64fae)

## Full graded-wire pipeline on splits 2–4

Perlmutter array `63096007` completed at about 9:35 p.m. ET. Each split trained all three strongest-soft models from the saved frames, using the same settings as split 1. Commit [5eda915](https://github.com/tnt07-t/waldo-guidewire-policy/commit/5eda915) added separate timing for reading and decoding images. The timing change did not alter training or feature extraction. Each latency benchmark used 16 validation cases and excluded two warmups.

| Split | Validation cases | Overall accuracy | BA | RETRACT recall | ADVANCE recall | Decoded frame to decision, median / p95 | File to decision, median / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, prior run | 73 | 71.23% | 70.63% | 61.76% | 79.49% | 1.470 / 1.784 s | — |
| 2 | 75 | 62.67% | 63.19% | 65.52% | 60.87% | 1.456 / 1.670 s | 2.765 / 3.185 s |
| 3 | 72 | 63.89% | 63.87% | 63.64% | 64.10% | 1.541 / 1.812 s | 2.400 / 2.651 s |
| 4 | 52 | 69.23% | 69.35% | 70.83% | 67.86% | 1.543 / 1.731 s | 2.373 / 2.537 s |

The split-1 result above 70% did not repeat. Mean BA across splits 1–4 was **66.76%** for strongest-soft and **66.66%** for the original-feature simpler vote. Strongest-soft tied the original-feature vote on split 2, trailed by 2.56 points on split 3, and led by 1.48 points on split 4. These are descriptive split means and validation episodes can overlap. Median load and decode time was **0.85–1.31 s** on splits 2–4, measured after model fitting and validation extraction, so filesystem caches may have been warm.

## Andrew’s split-0 heuristic crop + geometry rerun

The December 13 Perlmutter rerun reused cached split-0 features from the heuristic crop + ResNet-18 + geometry pipeline. Seeds 0–2 scored **73.08%, 70.91%, and 73.08% BA**, for **72.36% mean BA** and **70.42% mean overall accuracy**. Mean RETRACT and ADVANCE recall were **85.29% and 59.42%**. Mean BA rose 2.20 points over the December 12 run, with gains in seeds 1 and 2 and a decline in seed 0. The cache-backed rerun leaves the effect of the branch’s vessel-enhancement changes unmeasured. [Rerun record at `07928dc`](https://github.com/tnt07-t/waldo-guidewire-policy/blob/07928dc/docs/grp1/DETECTOR_PIPELINE.md#split-0-heuristic-crop--geometry-rerun---december-13)

The benchmark timed the older pipeline at **4.692 s median / 4.737 s p95** over five repeats of one decoded case with a newly initialized head. The single-pass implementation shares filtering and wire detection across stages and skips geometry calculations the crop head does not consume. One synthetic laptop CPU case fell from **6.6 s to 2.1 s**. Perlmutter latency for the single-pass path remains open. [Timing and single-pass implementation](https://github.com/tnt07-t/waldo-guidewire-policy/blob/07928dc/docs/grp1/DETECTOR_PIPELINE.md#decision-latency---december-13)

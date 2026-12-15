# Documentation guide

[Benchmark progress](BENCHMARK_PROGRESS.md) covers completed team runs, current comparisons, and what each timing includes.
[Model architectures and data flow](MODEL_ARCHITECTURES.md) shows what each evaluated model sees, how it processes a case, and the corresponding validation results and timings.
[Model components](MODEL_COMPONENTS.md) explains wire-tip estimates, vessel paths, missing routes and the saved ADVANCE diagnostics.
[Vessel routing plan](VESSEL_ROUTING_PLAN.md) compares vessel visibility, short gap repair and branch or entry evidence in a proposed training-only gallery.
[Benchmark progress](BENCHMARK_PROGRESS.md) covers completed team runs, current comparisons, and what each timing includes. [Sabrina Zheng's procedures and contributions](SABRINA_CONTRIBUTIONS.md) trace the annotation, geometry, and validation work.

## For people

Read only what you need, in this order:

1. [APPROACHES.md](APPROACHES.md) — how the pipeline fits together, what each group's work adds, and the decisions still open.
2. [DATASET.md](DATASET.md) — reference for the supplied data, restrictions, and completed validation. No need to reread every check to use the project.
3. [LOADER.md](LOADER.md) — how to read a case and what comes back; use this when working with the loader.
4. Your group's progress: [Group 1](grp1/PROGRESS.md) or [Group 2](grp2/PROGRESS.md) — assignments, meaningful outcomes, and next steps.
5. [Before-GRU evaluation](EVALUATION.md) — frozen probes, split/metric protocol, Perlmutter commands, and evidence-driven improvement ideas.
6. [CNN attention setup](grp2/CNN_ATTENTION.md) — architecture, current run commands, diagnostics and artifacts.
7. [Attention experiment log](grp2/ATTENTION_EXPERIMENTS.md) — completed comparisons, key discoveries, limitations and next decisions.

8. [Saved-result review](grp2/EXPERIMENT_REVIEW.md) — review permitted aggregates with the output-free notebook; no new training.
9. [Wire-vessel geometry transformer](grp2/GEOMETRY_TRANSFORMER.md) - soft wire and vessel geometry on the DINOv2 patch grid, split-0 and split-1 recall comparisons, crop-latency notes, and the train-only threshold check in `guidewire/geometry/recall_balance.py`.
10. [nnU-Net 2D wire-segmentation pilot](grp1/NNUNET_WIRE_PILOT.md) — completed Dataset 503 fold-0 wire-segmentation pilot. See the [matched steering comparison](https://github.com/tnt07-t/waldo-guidewire-policy/blob/2befd91/docs/grp1/DETECTOR_PIPELINE.md#split-0-matched-steering-comparison) for downstream results.
11. [Dual-detector ADVANCE/RETRACT pipeline](grp1/DETECTOR_PIPELINE.md) — Split 0 heuristic crop + geometry led at 70.16% mean balanced accuracy. The document also covers the geometry-only vote and five-fold evaluation.
12. [Latency pipeline](LATENCY.md) - how to time one decision with `guidewire.pipeline.profile_latency`, and run every model on the test split with `scripts/benchmark_all/run.sh`.

## Working together

- Review constraints and tradeoffs before planning; agree on the plan before implementation. Ask when unsure, and keep proposals distinct from decisions.
- Keep code simple and comment non-obvious logic concisely. Do not change shared inputs or preprocessing without agreement.
- Update notes for meaningful outcomes, not individual commands. Keep the main explanations short and record results once.
- Keep real images, records, and sensitive outputs on Perlmutter, including notebook outputs.
- Fetch and inspect upstream changes, preserve local work, and reconcile before sharing changes. Keep unrelated work in separate commits and describe meaningful changes and verification.

## For AI agents

Read the project README, `APPROACHES.md`, `DATASET.md`, and the relevant group log before substantive work. Use `LOADER.md` for loader tasks. Distinguish confirmed facts from proposals, preserve existing work, and keep sensitive data on Perlmutter. Personal agent preferences are not part of these shared docs.

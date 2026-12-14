# Timing one guidewire decision

Use an existing Perlmutter compute shell with **one visible A100 and 32 logical Slurm CPUs** for the initial comparison. Use the same environment, scratch dataset and Torch cache for both snapshots. See the [compute runbook](EVALUATION.md#compute-allocation-and-cache-troubleshooting). The commands below assume the appropriate source tree is already present. They do not request compute, fit a model or access the test partition.

## Run in order

1. In a separate source snapshot of [Andrew’s fbc5c90](https://github.com/tnt07-t/waldo-guidewire-policy/tree/fbc5c90b1d448a56f2ec19d1c61d83783cc4e235), run the original timing control. Keep its raw output on Perlmutter. Check the host CPU count and `overlap_matches_sequential`.

   ```bash
   python -m guidewire.pipeline.latency --split-position 0 --cases 16 --warmups 2 --repeats 3
   ```

2. In this source tree, run the matched comparison. This uses one seeded fresh head and one resident pretrained ResNet-18 throughout. For a trained comparison, replace `--fresh-head` with `--head "$HEAD_STATE"` pointing to an existing matching classifier state dictionary under `$PSCRATCH`. Match the split, frame count and encoder to that checkpoint. Older paired reports omit the head weights. A refit would change the experiment.

   ```bash
   python -u -m guidewire.pipeline.profile_latency --split-position 0 --fresh-head
   ```

The optional `--history-frames 4` selects f3–f6 throughout. `--crop-encoder none` omits the marked goal and image features. `--crop-history` changes only crop localization. Each comparison holds its chosen inputs fixed. Running the profiler with different choices produces separate model comparisons.

## Read the measurements

- **Decision latency** starts with decoded inputs and ends at the CPU-visible ADVANCE or RETRACT decision. There are two first-case warmups, then three repetitions of each of 16 evenly spaced split-0 validation cases. CUDA is synchronized before and after each decision. The aggregate median, p95 and maximum cover all 48 measurements. The p95 is descriptive. File reads, initialization, fitting the static overlay and loading weights are outside the timer.
- **Reference and full-shape timing** use the same case objects, encoder and head. `reference_decoded` replays the original work without intermediate timing barriers. `full_shape_decoded` uses the optimized path with the original Torch refill batch and window shapes. The separate Andrew control has its own preprocessing and newly constructed head. Only the current-tree reference is the denominator for speedup.
- **Worker tuning** compares 1, 4, 8 and 16 CPU workers with the allocation fixed, using one measured pass over all 16 cases per width. It chooses the lowest median, then p95, then fewer workers, and measures the selected width again. The worker setting controls frame and tile tasks. Coordinator threads and PyTorch intra-op threads are separate. `--workers 4 6 8` can narrow a later comparison.
- **Exact checks** run outside the timer. A disagreement in masks, tip, geometry, crop box, fallback, pixels, feature tensor, logits or action invalidates the candidate. The optional tiled refill changes convolution shapes and can change float rounding on masked pixels. If its screen fails, the sweep restarts with the original convolution shapes. A mismatch in a final replay stops that comparison. Never use a rejected candidate or extrapolate parity to unseen cases.
- **Profile** uses separate replays of the same middle-ranked reference case. `host_start_duration_ms` contains the start offset and elapsed host time of each span. `wait_*` measures exposed waits for CPU tasks. Submission and download spans can include queued device work. `process_cpu_ms` sums CPU time across threads. When CUPTI is available, `activity_ms` reports actual kernel time, memory copies by direction, memory fills and host CUDA synchronization. These can overlap and must not be added to estimate latency. Missing profiler events leave device attribution open.
- **File-to-action** repeats fresh image reads and decoding inside the timer. The filesystem cache may be warm. `--streams` optionally compares serial and two in-flight requests, including pipeline fill and drain. Only CPU input preparation can run ahead of another decision. Report decisions per second and admission-to-action latency separately. The one-request timer determines the worker choice.

## What changed

[Inference](../guidewire/pipeline/inference.py) shares the temporal scan, wire filters, ranked pieces and endpoint distances. It starts the separate manual-overlay SciPy cleanup for f6 while processing the fitted-overlay history. Component analysis and crop preparation overlap vessel filtering. The coarse goal search and strict route can overlap encoding. Constant convolution weights stay on the device. The Frangi scale uses the same two interpolated order statistics from the upper tail. ResNet processes each 518 × 518 crop separately. The classifier uses the same latest, goal, geometry, depth and time order and the same ADVANCE probability cutoff of 0.5.

The [existing selected-head timer](../guidewire/pipeline/latency.py) uses the full-shape path with the already fitted head. It retains two warmups, one decision per selected case and the cached-prediction mismatch count. Its stages are overlapping host spans. Require zero mismatches. The initial GPU worker setting allows one worker per scanned frame, bounded by available CPUs. A measured optimum on Perlmutter remains open.

P1, P2 and P3 stay in the [separate routing review](VESSEL_ROUTING_PLAN.md). The classifier continues to use its original strict route and temporal field. The training loop and feature caches are unchanged. Current [benchmark results and verification limits](BENCHMARK_PROGRESS.md#local-per-decision-latency-experiment--december-14) distinguish synthetic timings from real runs.

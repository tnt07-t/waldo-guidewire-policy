"""Batch-one decision timing from decoded validation frames, with no feature cache reads."""

import os
import time

import numpy as np
import torch

from guidewire.pipeline.inference import Inference, Timeline


def default_workers(device, frames):
    """One CPU leaf sufficed locally. On CUDA start with one per scanned frame."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    available = min(available, int(os.environ.get("SLURM_CPUS_PER_TASK", available)))
    return min(available, frames + 1) if torch.device(device).type == "cuda" else 1


def benchmark_decisions(cases, prepare, encoder, head, expected, device, *, crop_history, workers=None):
    """Replay the validation-selected head with the original convolution shapes."""
    indices = np.linspace(0, len(cases) - 1, min(16, len(cases)), dtype=int)
    head.eval()
    device = torch.device(device)
    if workers is None:
        workers = default_workers(device, len(cases[0]["history"]))

    def stamp():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    samples = []
    mismatches = 0
    with Inference(prepare, encoder, head, device, workers=workers, crop_history=crop_history) as runner:
        for i in range(2):
            runner.decide(cases[indices[i % len(indices)]])
        for i in indices:
            trace = Timeline(True)
            start = stamp()
            result = runner.decide(cases[i], trace)
            elapsed = 1000 * (stamp() - start)
            mismatches += int(result.action != (expected[i] >= 0.5))
            samples.append({"total": elapsed, **{k: duration for k, (_, duration) in trace.spans.items()}})

    def stats(key):
        # An omitted route stage costs zero when detection abstains.
        ms = [row.get(key, 0.) for row in samples]
        return {"milliseconds_median": float(np.median(ms)),
                "milliseconds_p95": float(np.percentile(ms, 95))}

    stages = sorted(set().union(*samples) - {"total"})
    return {
        "scope": "Decoded validation frames to one action, excluding file I/O, model loading and fitting",
        "stage_scope": "Overlapping host spans. CUDA is synchronized at decision boundaries.",
        "cases": len(indices), "warmup_cases": 2, "batch_size": 1, "workers": workers,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "cached_prediction_mismatches": mismatches,
        **stats("total"),
        "stages": {key: stats(key) for key in stages},
    }

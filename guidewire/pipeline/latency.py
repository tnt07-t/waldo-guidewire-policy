"""Batch-one decision timing from decoded validation frames, with no feature cache reads."""

import os
import time

import numpy as np
import torch

from guidewire.pipeline.inference import STAGE_GROUPS, Inference, Timeline


def default_workers(device, frames):
    """One CPU leaf sufficed locally. On CUDA start with one per scanned frame."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    available = min(available, int(os.environ.get("SLURM_CPUS_PER_TASK", available)))
    return min(available, frames + 1) if torch.device(device).type == "cuda" else 1


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    return {"milliseconds_median": float(np.median(values)),
            "milliseconds_p95": float(np.percentile(values, 95))}


def stage_table(samples):
    """Median and p95 per span and per ``STAGE_GROUPS`` step over rows of {span: ms}.

    An omitted stage costs zero, for example the route filter when detection
    abstains. Group sums are meaningful only for synchronized timelines.
    Groups ending in _cpu overlap the others.
    """
    stages = sorted(set().union(*samples) - {"total"})
    table = {key: summarize([row.get(key, 0.) for row in samples]) for key in stages}
    groups = {}
    for group, names in STAGE_GROUPS.items():
        if any(name in stages for name in names):
            groups[group] = summarize([sum(row.get(name, 0.) for name in names) for row in samples])
    return table, groups


def attributed_stages(decide, cases, device, repeats=1):
    """Per-stage device-inclusive times: synchronize around every span. Not a latency."""
    samples = []
    for _ in range(repeats):
        for case in cases:
            trace = Timeline(True, sync=device)
            decide(case, timeline=trace)
            samples.append({key: duration for key, (_, duration) in trace.spans.items()})
    stages, groups = stage_table(samples)
    return {"scope": "CUDA synchronized around each span; overlap removed; compare stages only",
            "stages": stages, "groups": groups}


def benchmark_decisions(cases, prepare, encoder, head, expected, device, *, crop_history, workers=None,
                        attribute=False):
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
        attributed = (attributed_stages(runner.decide, [cases[i] for i in indices], device)
                      if attribute else None)

    stages, _ = stage_table(samples)
    report = {
        "scope": "Decoded validation frames to one action, excluding file I/O, model loading and fitting",
        "stage_scope": "Overlapping host spans. CUDA is synchronized at decision boundaries.",
        "cases": len(indices), "warmup_cases": 2, "batch_size": 1, "workers": workers,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "cached_prediction_mismatches": mismatches,
        **summarize([row["total"] for row in samples]),
        "stages": stages,
    }
    if attributed is not None:
        report["attributed"] = attributed
    return report

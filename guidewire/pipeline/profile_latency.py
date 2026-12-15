"""One-A100 inference benchmark. Never fit, access test cases or write case outputs."""

import argparse
from collections import defaultdict
from functools import partial
import json
import os
import time

import numpy as np
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.pipeline.evaluate import make_head, _require_scratch, _scratch_root
from guidewire.pipeline.features import GEOMETRY_NAMES, build_crop_encoder, build_crop_preprocessor
from guidewire.pipeline.inference import Inference, Timeline, reference
from guidewire.pipeline.latency import attributed_stages, default_workers


def report(name, **values):
    print(json.dumps({"run": name, **values}, allow_nan=False), flush=True)


def differences(expected, actual):
    """Keep all private comparisons in-process. Return only differing field names."""
    checks = {
        "detection_mask": np.array_equal(expected.detection.mask, actual.detection.mask),
        "tip": expected.detection.tip_xy == actual.detection.tip_xy,
        "history_masks": all(np.array_equal(a, b) for a, b in zip(expected.masks, actual.masks, strict=True)),
        "geometry": expected.geometry == actual.geometry,
        "crop": (expected.box, expected.fallback) == (actual.box, actual.fallback),
        "pixels": all(torch.equal(a, b) for a, b in zip(expected.crops or (), actual.crops or (), strict=True)),
        "features": torch.equal(expected.inputs, actual.inputs),
        "logits": torch.equal(expected.logits, actual.logits),
        "action": expected.action == actual.action,
    }
    return [name for name, same in checks.items() if not same]


class Mismatch(Exception):
    pass


def check(expected, actual):
    changed = differences(expected, actual)
    if changed:
        raise Mismatch(", ".join(changed))


def stats(values):
    return dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                max_ms=float(np.max(values)))


def measure(decide, cases, device, repeats, expected=None, read=None):
    """Two first-case warmups. One fully synchronized action at a time."""
    def sync():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    def once(index):
        sync()
        start = time.perf_counter()
        case = cases[index] if read is None else read(index)
        decision = decide(case)
        sync()
        return 1000 * (time.perf_counter() - start), decision

    for _ in range(2):
        once(0)
    rows, originals = [], []
    for i in range(len(cases)):
        samples = []
        for repeat in range(repeats):
            ms, result = once(i)
            samples.append(ms)
            # Comparisons and copying results are always outside the timed interval.
            if expected is None and repeat == 0:
                originals.append(result)
            else:
                check((originals if expected is None else expected)[i], result)
        rows.append(samples)
    middle = int(np.argsort(np.median(rows, axis=1))[len(rows) // 2])
    return stats(rows), originals, middle


def cuda_work(decide, case, device):
    """Sum actual CUDA activities on one separate replay, including implicit transfers."""
    from torch.profiler import ProfilerActivity, profile

    try:
        torch.cuda.synchronize(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            decide(case)
            torch.cuda.synchronize(device)
        totals = defaultdict(float)
        kernels = defaultdict(float)
        for event in prof.events():
            name = event.name.lower()
            ms = event.time_range.elapsed_us() / 1000
            if event.device_type == torch.autograd.DeviceType.CUDA:
                if "memcpy" in name:
                    direction = next((key for key in ("htod", "dtoh", "dtod") if key in name), "other")
                    totals["copy_" + direction] += ms
                elif "memset" in name:
                    totals["memset"] += ms
                else:
                    totals["kernels"] += ms
                    kernels[event.name] += ms
            elif name.startswith(("cuda", "cu")) and "synchronize" in name:
                totals["host_cuda_sync"] += ms
        if not kernels:
            return {"status": "CUDA events unavailable. Check CUPTI access."}
        top = sorted(kernels.items(), key=lambda pair: -pair[1])[:5]
        return {"activity_ms": dict(totals), "top_kernels_ms": [(k[:120], ms) for k, ms in top]}
    except (RuntimeError, AssertionError) as error:
        return {"status": "Profiler unavailable", "error_type": type(error).__name__}


def profile_case(name, decide, case, expected, device, repeats):
    spans = defaultdict(list)
    cpu = []
    cuda = torch.device(device).type == "cuda"
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize(device)
        timeline = Timeline(True)
        start = time.process_time()
        result = decide(case, timeline=timeline)
        if cuda:
            torch.cuda.synchronize(device)
        cpu.append((time.process_time() - start) * 1000)
        check(expected, result)
        for key, span in timeline.spans.items():
            spans[key].append(span)
    report(name, process_cpu_ms=float(np.median(cpu)),
           host_start_duration_ms={k: np.median(v, axis=0).round(3).tolist() for k, v in spans.items()},
           cuda=cuda_work(decide, case, device) if cuda else None)


def throughput(runner, read, expected, name):
    """Time a finite stream including pipeline fill and drain, with ordered parity checks."""
    for overlap in (False, True):
        # Warm up the device and worker functions outside the measurement.
        list(runner.stream(range(min(2, len(expected))), read, overlap=overlap))
        if runner.device.type == "cuda":
            torch.cuda.synchronize(runner.device)
        start = time.perf_counter()
        rows = list(runner.stream(range(len(expected)), read, overlap=overlap))
        if runner.device.type == "cuda":
            torch.cuda.synchronize(runner.device)
        elapsed = time.perf_counter() - start
        for (decision, _), target in zip(rows, expected, strict=True):
            check(target, decision)
        report(name, in_flight=2 if overlap else 1, decisions=len(rows),
               decisions_per_second=len(rows) / elapsed,
               admission_to_action=stats([seconds * 1000 for _, seconds in rows]))


def compare(cases, prepare, encoder, head, device, *, crop_history, workers, repeats=3, read=None, streams=False):
    """Only time and rank candidates that reproduce the original decisions exactly."""
    baseline = partial(reference, prepare=prepare, encoder=encoder, head=head, device=device,
                       crop_history=crop_history)
    original, expected, middle = measure(baseline, cases, device, repeats)
    report("reference_decoded", **original)
    profile_case("reference_profile", baseline, cases[middle], expected[middle], device, 1)
    if torch.device(device).type == "cuda":
        report("reference_attributed", **attributed_stages(baseline, cases, device))

    def engine(count, conservative):
        return Inference(prepare, encoder, head, device, workers=count,
                         crop_history=crop_history, conservative=conservative)

    # Also check the full-shape implementation used by the trained-head timer.
    default = default_workers(device, len(cases[0]["history"]))
    with engine(default, True) as runner:
        timing, _, _ = measure(runner.decide, cases, device, repeats, expected)
        report("full_shape_decoded", workers=default, exact_replays=len(cases) * repeats, **timing)

    for conservative in (False, True):
        trials = []
        try:
            for count in workers:
                with engine(count, conservative) as runner:
                    timing, _, _ = measure(runner.decide, cases, device, 1, expected)
                report("worker_screen", workers=count, conservative=conservative, repeats=1, **timing)
                trials.append((timing["median_ms"], timing["p95_ms"], count))
            break
        except Mismatch as error:
            report("rejected", conservative=conservative, differing_fields=str(error))
            if conservative:
                raise
    count = min(trials)[2]
    with engine(count, conservative) as runner:
        timing, _, _ = measure(runner.decide, cases, device, repeats, expected)
        report("optimized_decoded", workers=count, conservative=conservative,
               exact_replays=len(cases) * repeats, median_speedup=original["median_ms"] / timing["median_ms"],
               **timing)
        profile_case("optimized_profile", runner.decide, cases[middle], expected[middle],
                     device, repeats)
        if runner.device.type == "cuda":
            # One run that splits device time by stage, for comparing stage owners' changes.
            report("optimized_attributed", workers=count, **attributed_stages(runner.decide, cases, device))
        if read is not None:
            files, _, _ = measure(runner.decide, cases, device, repeats, expected, read)
            report("optimized_file_to_action", workers=count, **files)
        if streams:
            throughput(runner, cases.__getitem__, expected, "decoded_stream")
            if read is not None:
                throughput(runner, read, expected, "file_stream")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-position", type=int, default=0)
    parser.add_argument("--history-frames", type=int, choices=(3, 4, 6), default=6)
    parser.add_argument("--crop-history", type=int, choices=(3, 4, 6))
    parser.add_argument("--crop-encoder", choices=("resnet18", "none"), default="resnet18")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--streams", action="store_true", help="Also compare one vs two requests in flight")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--head", help="Existing matching make_head state_dict under PSCRATCH")
    group.add_argument("--fresh-head", action="store_true", help="Seeded timing control only")
    args = parser.parse_args(argv)
    n = args.history_frames
    if args.crop_history and (args.crop_history > n or args.crop_encoder == "none"):
        parser.error("Crop history must be available and requires an encoder")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name():
        parser.error("Expose one A100 for the decision benchmark")
    affinity = len(os.sched_getaffinity(0))
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", affinity))
    if min(args.workers) < 1 or max(args.workers) > min(affinity, cpus):
        parser.error("Worker counts must fit the available CPUs")
    if not os.environ.get("DATA_DIR"):
        parser.error("DATA_DIR is required")
    root = _scratch_root()
    data = _require_scratch(os.environ["DATA_DIR"], root, "DATA_DIR")
    train, val = (GuidewireDataset(data, split_position=args.split_position, partition=name)
                  for name in ("train", "validation"))
    if len(val) < 16:
        parser.error("Expected at least 16 validation cases")
    positions = np.linspace(0, len(val) - 1, 16, dtype=int)
    numeric = args.crop_encoder == "none"

    def read(i):
        return val.read_window(int(positions[i]), n, marked_goal=not numeric)

    torch.manual_seed(0)
    cases = [read(i) for i in range(len(positions))]
    prepare = build_crop_preprocessor(train, device="cuda")
    encoder = None if numeric else build_crop_encoder(args.crop_encoder, "cuda")
    head = make_head(0 if numeric else encoder.feature_dim, len(GEOMETRY_NAMES) + 2 * n)
    if args.head:
        path = _require_scratch(args.head, root, "--head")
        head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    head = head.to("cuda").eval()
    report("protocol", gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
           cpus_per_task=cpus, affinity=affinity, torch_threads=torch.get_num_threads(),
           split=args.split_position, cases=len(cases), warmups=2, repeats=3, batch=1,
           frames=n, encoder=args.crop_encoder, crop_history=None if numeric else args.crop_history or n,
           head="loaded" if args.head else "fresh_seed_0")
    compare(cases, prepare, encoder, head, "cuda", crop_history=args.crop_history or n,
            workers=args.workers, read=read, streams=args.streams)


if __name__ == "__main__":
    main()

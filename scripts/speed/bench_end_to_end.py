"""End-to-end decision benchmark: the serial reference against the overlapped Inference engine.

Dataset-free by default: seeded synthetic native-resolution cases (Andrew's
fbc5c90 generator: an uneven background, a branching dark vessel, a catheter
and an advancing wire, a near-white cursor and the fixed overlay blocks).
``--split-position`` with DATA_DIR times evenly spaced real validation cases
instead and prints only aggregates.

Sections, each one JSON line:
- ``decision``: per-decision latency of both paths with per-span medians and
  the speed-up. CUDA is synchronized only at decision boundaries.
- ``attributed``: per-stage device-inclusive times, synchronizing around every
  span. This is how each stage owner's change shows up in one run.
- ``parity``: every Inference decision against the reference (masks, tip,
  geometry, crop, pixels, features, logits, action).
- ``decode``: serial window decoding against batched, deduplicated, threaded
  decoding of the same PNG files, with a pixel check.
- ``training``: temporal.fit against the sync-free and batched seed trainers.
The last line is a summary.

    python scripts/speed/bench_end_to_end.py
    python scripts/speed/bench_end_to_end.py --cases 8 --repeats 3 --crop-encoder none
    DATA_DIR=$PSCRATCH/CS5470_FinalProject/shorthorizon2 python scripts/speed/bench_end_to_end.py --split-position 0
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guidewire.data.dataset import GuidewireDataset, decode_workers  # noqa: E402
from guidewire.data.preprocessing import DINOv2Preprocessor  # noqa: E402
from guidewire.data.wire_localization import MANUAL_BOXES, NATIVE_SIZE, SHIFT_PAD, box_mask, dilate  # noqa: E402
from guidewire.pipeline import evaluate  # noqa: E402
from guidewire.pipeline.features import GEOMETRY_NAMES, build_crop_encoder, build_crop_preprocessor  # noqa: E402
from guidewire.pipeline.inference import Inference, Timeline, reference  # noqa: E402
from guidewire.pipeline.latency import attributed_stages, default_workers, stage_table, summarize  # noqa: E402
from guidewire.pipeline.profile_latency import differences  # noqa: E402


def emit(name, **values):
    print(json.dumps({"run": name, **values}, allow_nan=False, default=float), flush=True)


def synthetic_static_mask(size=NATIVE_SIZE):
    shape = (size[1], size[0])
    if tuple(size) != NATIVE_SIZE:
        return np.zeros(shape, dtype=bool)
    return dilate(box_mask(shape, MANUAL_BOXES.values()), SHIFT_PAD)


def synthetic_frames(seed, steps, size=NATIVE_SIZE, noise=4.0):
    """Frames of one invented episode, the wire advancing one step per frame."""
    width, height = size
    shift = 0.02 * (seed % 5)

    def at(x, y):
        return (x * width, y * height)

    def drawn(lines):
        layer = Image.new("L", size, 0)
        draw = ImageDraw.Draw(layer)
        for points, level, thickness in lines:
            draw.line(points, fill=level, width=thickness, joint="curve")
        return np.asarray(layer, dtype=np.float32) / 255.0

    rows, cols = np.mgrid[0:height, 0:width]
    base = 150.0 + 35.0 * np.sin(cols / (0.28 * width) + seed) * np.cos(rows / (0.24 * height))
    vessels = drawn([
        ([at(0.11, 0.29 + shift), at(0.38, 0.31 + shift), at(0.53, 0.50), at(0.75, 0.53), at(0.87, 0.72)],
         255, max(3, round(0.013 * width))),
        ([at(0.53, 0.50), at(0.56, 0.76), at(0.47, 0.90)], 255, max(3, round(0.009 * width))),
    ])
    base -= 45.0 * ndimage.gaussian_filter(vessels, 2.0)
    overlays = box_mask((height, width), MANUAL_BOXES.values()) if tuple(size) == NATIVE_SIZE else None

    def frame(step):
        tip = 0.24 + 0.012 * step
        device = drawn([
            ([at(0.0, 0.27 + shift), at(0.11, 0.29 + shift)], 200, max(3, round(0.005 * width))),
            ([at(0.11, 0.29 + shift), at(tip, 0.29 + shift + 0.074 * (tip - 0.11))], 255, 3),
        ])
        grain = np.random.default_rng((seed, step)).normal(0.0, noise, (height, width))
        pixels = base - 70.0 * device + 2.0 * ndimage.gaussian_filter(grain, 0.7)
        if overlays is not None:
            pixels[overlays] = 225.0
        top, left = int(0.62 * height) + 3 * (step % 12), int(0.2 * width)
        pixels[top:top + 14, left:left + 9] = 250.0
        return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGB")

    return [frame(step) for step in steps], at(0.75, 0.53)


def synthetic_case(seed, frames=6, size=NATIVE_SIZE):
    images, goal_xy = synthetic_frames(seed, range(7), size)
    goal_raw = images[6]
    goal = goal_raw.copy()
    x, y = goal_xy
    ImageDraw.Draw(goal).ellipse((x - 6, y - 6, x + 6, y + 6), outline=(255, 0, 0), width=2)
    return {
        "goal": goal, "goal_raw": goal_raw, "goal_xy": [x, y], "history": images[6 - frames:6],
        "depth_relative_mm": [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0][-frames:],
        "history_offsets_s": [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0][-frames:],
        "label": seed % 2, "case_id": f"synthetic-{seed}", "episode": f"synthetic-{seed}", "row_index": seed,
    }


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def timed(decide, cases, device, repeats, warmups=2):
    """Two first-case warmups, then every case ``repeats`` times. Rows hold total and span ms."""
    for _ in range(warmups):
        decide(cases[0])
    rows, results = [], []
    for _ in range(repeats):
        for case in cases:
            trace = Timeline(True)
            sync(device)
            start = time.perf_counter()
            result = decide(case, timeline=trace)
            sync(device)
            total = 1000 * (time.perf_counter() - start)
            rows.append({"total": total, **{k: duration for k, (_, duration) in trace.spans.items()}})
            results.append(result)
    return rows, results


def decision_report(rows):
    stages, _ = stage_table(rows)
    totals = [row["total"] for row in rows]
    return {**summarize(totals), "milliseconds_max": float(np.max(totals)), "decisions": len(rows),
            "stages": stages}


def parity(expected, results):
    """Exact field checks of every replay, plus continuous differences for context."""
    fields, feature_diff, logit_diff = {}, 0.0, 0.0
    for i, result in enumerate(results):
        target = expected[i % len(expected)]
        for name in differences(target, result):
            fields[name] = fields.get(name, 0) + 1
        feature_diff = max(feature_diff, float((target.inputs.double() - result.inputs.double()).abs().max()))
        logit_diff = max(logit_diff, float((target.logits.double() - result.logits.double()).abs().max()))
    return {"decisions": len(results), "exact": not fields, "differing_fields": fields,
            "max_abs_feature_difference": feature_diff, "max_abs_logit_difference": logit_diff}


def decode_bench(count, frames, workers, repeats):
    """Write one overlapping-window synthetic episode as PNG files and decode it both ways."""
    images, goal_xy = synthetic_frames(0, range(count + 6))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for step, image in enumerate(images):
            image.save(root / f"f{step}.png")
        records = []
        for k in range(count):
            history = [f"f{step}.png" for step in range(k, k + 6)]
            goal = f"f{count + 5}.png"
            records.append({"case_id": f"decode-{k}", "episode": "decode", "label": k % 2,
                            "paths": [goal, *history], "clean_paths": [goal, *history],
                            "goal_xy": list(goal_xy), "depth_relative_mm": [0.0] * 6,
                            "history_offsets_s": [0.0] * 6})
        (root / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        (root / "splits.json").write_text(json.dumps([{"fold": 0, "train": list(range(count)),
                                                       "validation": [], "test": []}]))
        dataset = GuidewireDataset(root, split_position=0, partition="train")
        serial, batched, single, pooled = [], [], [], []
        with ThreadPoolExecutor(workers) as pool:
            for _ in range(repeats):
                start = time.perf_counter()
                old = [dataset.read_window(i, frames) for i in range(count)]
                serial.append(time.perf_counter() - start)
                start = time.perf_counter()
                new = dataset.read_windows(range(count), frames, workers=workers)
                batched.append(time.perf_counter() - start)
                for i in range(min(count, 4)):
                    start = time.perf_counter()
                    dataset.read_window(i, frames)
                    single.append(time.perf_counter() - start)
                    start = time.perf_counter()
                    dataset.read_window(i, frames, pool=pool)
                    pooled.append(time.perf_counter() - start)
        same = all(
            all(a.tobytes() == b.tobytes() for a, b in zip([x["goal"], x["goal_raw"], *x["history"]],
                                                         [y["goal"], y["goal_raw"], *y["history"]]))
            for x, y in zip(old, new))
    return {"cases": count, "frames": frames, "workers": workers, "pixels_identical": same,
            "partition_serial_ms": 1000 * float(np.median(serial)),
            "partition_batched_ms": 1000 * float(np.median(batched)),
            "partition_speedup": float(np.median(serial) / np.median(batched)),
            "one_window_serial_ms": 1000 * float(np.median(single)),
            "one_window_pooled_ms": 1000 * float(np.median(pooled))}


def training_bench(device, epochs, train_size, validation_size, dim, feature_dim):
    """temporal.fit vs the sync-free and batched trainers, three seeds, no early stop."""
    def invented(n, seed):
        rng = np.random.default_rng(seed)
        y = np.arange(n) % 2
        x = rng.normal(size=(n, dim)).astype(np.float32)
        x[:, :8] += 0.4 * y[:, None]
        return torch.from_numpy(x).to(device), torch.from_numpy(y).long().to(device)

    train, validation = invented(train_size, 0), invented(validation_size, 1)
    seeds = [0, 1, 2]
    budget = dict(epochs=epochs, patience=epochs)

    def run(impl):
        sync(device)
        start = time.perf_counter()
        if impl == "batched":
            heads = [evaluate._seeded_head(train, feature_dim, seed, device) for seed in seeds]
            results = evaluate._fit_batched(heads, seeds, train, validation, **budget)
            runs = [evaluate._seed_run(h, s, r, train, validation) for h, s, r in zip(heads, seeds, results)]
        else:
            runs = [evaluate.fit_arm(train, validation, feature_dim=feature_dim, seed=seed, device=device,
                                     impl=impl, **budget) for seed in seeds]
        sync(device)
        return time.perf_counter() - start, runs

    run("fast")  # Warm up kernels and the allocator.
    seconds, runs = {}, {}
    for impl in ("reference", "fast", "batched"):
        seconds[impl], runs[impl] = run(impl)
    identical = all(
        a["best_epoch"] == b["best_epoch"] and a["epochs_run"] == b["epochs_run"]
        and np.array_equal(a["validation_probability"], b["validation_probability"])
        and all(torch.equal(x, y) for x, y in zip(a["head"].state_dict().values(), b["head"].state_dict().values()))
        for a, b in zip(runs["reference"], runs["fast"]))
    return {"seeds": len(seeds), "epochs": epochs, "train_cases": train_size, "inputs": dim,
            "reference_s": seconds["reference"], "fast_s": seconds["fast"], "batched_s": seconds["batched"],
            "fast_speedup": seconds["reference"] / seconds["fast"],
            "batched_speedup": seconds["reference"] / seconds["batched"],
            "fast_bitwise_identical": identical,
            "balanced_accuracy": {impl: [r["validation"]["balanced_accuracy"] for r in rows]
                                  for impl, rows in runs.items()}}


def real_cases(args, frames, numeric, device):
    if not os.environ.get("DATA_DIR"):
        raise SystemExit("DATA_DIR is required with --split-position")
    data = Path(os.environ["DATA_DIR"])
    train, val = (GuidewireDataset(data, split_position=args.split_position, partition=name)
                  for name in ("train", "validation"))
    positions = np.linspace(0, len(val) - 1, min(args.cases, len(val)), dtype=int)
    cases = val.read_windows([int(p) for p in positions], frames, marked_goal=not numeric,
                             workers=decode_workers())
    return cases, build_crop_preprocessor(train, device=device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--history-frames", type=int, choices=(3, 4, 6), default=6)
    parser.add_argument("--crop-encoder", choices=("resnet18", "none"), default="resnet18")
    parser.add_argument("--pretrained", action="store_true", help="Load ImageNet weights instead of a seeded encoder")
    parser.add_argument("--workers", type=int, help="Inference CPU workers (default: one per scanned frame)")
    parser.add_argument("--tiled", action="store_true", help="Time the tiled refill instead of the full-shape one")
    parser.add_argument("--split-position", type=int, help="Use real validation cases from DATA_DIR")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-decode", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--train-epochs", type=int, default=20)
    args = parser.parse_args(argv)
    # Strings, as the pipeline entry points receive them.
    device = args.device
    cuda = torch.device(device).type == "cuda"
    n = args.history_frames
    numeric = args.crop_encoder == "none"
    torch.manual_seed(0)
    if args.split_position is None:
        cases = [synthetic_case(seed, n) for seed in range(args.cases)]
        prepare = DINOv2Preprocessor(size=518, wire_localization=True, crop_size=512, filter_device=device,
                                     static_mask=synthetic_static_mask())
        source = "synthetic native resolution, seeds 0-{}".format(args.cases - 1)
    else:
        cases, prepare = real_cases(args, n, numeric, device)
        source = f"split {args.split_position} validation"
    torch.manual_seed(0)
    if numeric:
        encoder = None
    elif args.pretrained:
        encoder = build_crop_encoder(args.crop_encoder, device)
    else:
        from guidewire.encoders.cnn import FrameEncoder
        encoder = FrameEncoder(pretrained=False).to(device).eval()
    feature_dim = 0 if encoder is None else encoder.feature_dim
    torch.manual_seed(0)
    head = evaluate.make_head(feature_dim, len(GEOMETRY_NAMES) + 2 * n).to(device).eval()
    workers = args.workers or default_workers(device, n)
    emit("protocol", source=source, cases=len(cases), repeats=args.repeats, warmups=2, frames=n,
         encoder=args.crop_encoder, pretrained=args.pretrained, workers=workers, tiled=args.tiled,
         device=torch.cuda.get_device_name(device) if cuda else device,
         torch=torch.__version__, torch_threads=torch.get_num_threads())

    def baseline(case, timeline=None):
        return reference(case, prepare, encoder, head, device, n, timeline=timeline)

    reference_rows, expected = timed(baseline, cases, device, args.repeats)
    expected = expected[:len(cases)]
    with Inference(prepare, encoder, head, device, workers=workers, crop_history=n,
                   conservative=not args.tiled) as runner:
        engine_rows, results = timed(runner.decide, cases, device, args.repeats)
        attributed = attributed_stages(runner.decide, cases, device) if cuda else None
    reference_report, engine_report = decision_report(reference_rows), decision_report(engine_rows)
    speedup = {"median": reference_report["milliseconds_median"] / engine_report["milliseconds_median"],
               "p95": reference_report["milliseconds_p95"] / engine_report["milliseconds_p95"]}
    emit("decision", reference=reference_report, inference=engine_report, speedup=speedup)
    if attributed is not None:
        emit("attributed", reference=attributed_stages(baseline, cases, device), inference=attributed)
    checked = parity(expected, results)
    emit("parity", **checked)

    decode = None if args.skip_decode else decode_bench(max(args.cases, 8), n, decode_workers(), 3)
    if decode is not None:
        emit("decode", **decode)
    training = None
    if not args.skip_training:
        training = training_bench(device, args.train_epochs, 3000, 600, 2 * 512 + len(GEOMETRY_NAMES) + 12, 512)
        emit("training", **training)

    print(json.dumps({
        "bench": "end_to_end", "source": source, "decisions": len(results),
        "reference_median_ms": reference_report["milliseconds_median"],
        "reference_p95_ms": reference_report["milliseconds_p95"],
        "inference_median_ms": engine_report["milliseconds_median"],
        "inference_p95_ms": engine_report["milliseconds_p95"],
        "speedup_median": speedup["median"], "speedup_p95": speedup["p95"],
        "parity_exact": checked["exact"], "differing_fields": checked["differing_fields"],
        "stage_groups_ms": None if attributed is None else
        {group: row["milliseconds_median"] for group, row in attributed["groups"].items()},
        "decode_speedup": None if decode is None else decode["partition_speedup"],
        "decode_pixels_identical": None if decode is None else decode["pixels_identical"],
        "training_fast_speedup": None if training is None else training["fast_speedup"],
        "training_batched_speedup": None if training is None else training["batched_speedup"],
        "training_fast_bitwise_identical": None if training is None else training["fast_bitwise_identical"],
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

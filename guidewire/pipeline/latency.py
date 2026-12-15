"""Batch-one decision latency of the heuristic crop + geometry path, with nothing fitted.

Usage, on a Perlmutter GPU node:
    python -m guidewire.pipeline.latency --split-position 0
    python -m guidewire.pipeline.latency --synthetic

The first command times up to ``--cases`` evenly spaced validation cases, the
ones ``python -m guidewire.pipeline --benchmark`` times, with the same
``time_inference`` protocol: decoded frames in memory, warm-up decisions,
CUDA synchronization and a newly constructed head. It reads the training
frames once for the static overlay mask and trains nothing, so it answers in
about a minute. ``--synthetic`` times invented native-size frames instead and
needs no dataset, which makes it runnable anywhere.

Only aggregate timings and counts are printed and nothing is written.
``host`` tells how many CPUs and threads the host stages had, and
``slowest_case_wire_counts`` how many pixels and pieces the wire stages of
the slowest case worked through.
``overlap_matches_sequential`` tells whether every timed case gave the same
features with its host stages overlapped as with them run one after another.
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

from guidewire.data import wire_localization as wire
from guidewire.data.batch_preparation import STAGE_WORKERS, scan, worker_count
from guidewire.data.dataset import GuidewireDataset
from guidewire.data.image_filters.torch_ops import exact_float32, smooth_fill
from guidewire.data.preprocessing import DINOv2Preprocessor
from guidewire.data.wire_localization import MANUAL_BOXES, NATIVE_SIZE, SHIFT_PAD, box_mask, dilate
from guidewire.encoders.cnn import FrameEncoder
from guidewire.pipeline.evaluate import GeometryHead, _require_scratch, _scratch_root, time_inference
from guidewire.pipeline.features import (
    GEOMETRY_NAMES, METADATA_NAMES, StageClock, build_crop_preprocessor, decision_features,
)


def synthetic_static_mask(size=NATIVE_SIZE):
    """The overlay mask of ``synthetic_case`` frames: the hand-marked boxes at the native size, else nothing."""
    shape = (size[1], size[0])
    if tuple(size) != NATIVE_SIZE:
        return np.zeros(shape, dtype=bool)
    return dilate(box_mask(shape, MANUAL_BOXES.values()), SHIFT_PAD)


def synthetic_case(seed=0, size=NATIVE_SIZE, noise=4.0):
    """An invented case: a catheter and a wire advancing along a branching vessel towards the goal.

    Frames are ``size`` (width, height) gray RGB images with an uneven
    background, smooth noise of ``noise`` gray levels, a near-white cursor
    and, at the native size, flat blocks where the fixed overlays sit.
    """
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
        top, left = int(0.62 * height) + 3 * step, int(0.2 * width)
        pixels[top:top + 14, left:left + 9] = 250.0
        return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGB")

    goal = frame(6)
    return {
        "goal": goal, "goal_raw": goal, "goal_xy": list(at(0.75, 0.53)),
        "history": [frame(step) for step in range(6)],
        "depth_relative_mm": [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0],
        "history_offsets_s": [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0],
    }


def overlap_matches_sequential(case, prepare, encoder, device):
    """Whether one case's features are the same with the host stages overlapped as with them in turn."""
    overlapped = decision_features(case, prepare, encoder, device)
    clock = StageClock(device)
    clock.start()
    sequential = decision_features(case, prepare, encoder, device, clock=clock)
    return (all(np.array_equal(overlapped[name], sequential[name]) for name in ("goal", "latest", "vector"))
            and overlapped["geometry"] == sequential["geometry"]
            and np.array_equal(overlapped["detection"].mask, sequential["detection"].mask))


def host_threads():
    """The CPUs this process may use and the threads the host stages get."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count()
    return {"cpus": cpus, "worker_threads": worker_count(), "stage_threads": STAGE_WORKERS,
            "torch_threads": torch.get_num_threads()}


def wire_counts(case, prepare, device):
    """Per history frame, how much the wire pieces of one case are extracted from; counts only.

    ``marked_pixels`` reach the low threshold and ``strong_pixels`` the high
    one, ``marked_pieces`` are their connected pieces, and ``thin_pixels`` and
    ``recurring_pixels`` are what the shape and recurrence filters keep. The
    two shares are the part of the frame inside the bounding box of the
    marked and of the thin pixels.
    """
    frames = [scan(frame, prepare.static_mask) for frame in case["history"]]
    with torch.inference_mode(), exact_float32():
        gray = torch.from_numpy(np.stack([frame.levels for frame in frames]).astype(np.float32) / 255.0)
        ignore = torch.from_numpy(np.stack([frame.ignore for frame in frames]))[:, None].to(device)
        _response, codes = wire.wire_codes(smooth_fill(gray[:, None].to(device), ignore), ignore)
        crests = wire.code_crests(codes).cpu().numpy()
        codes = codes.cpu().numpy()
    stages = wire.coded_stages(codes, crests, faint=False)

    def share(mask):
        box = wire._bounds(mask)
        return 0.0 if box is None else round(
            (box[0].stop - box[0].start) * (box[1].stop - box[1].start) / mask.size, 3)

    marked = codes[:, 0] > 0
    return {
        "marked_pixels": [int(frame.sum()) for frame in marked],
        "strong_pixels": [int((frame >= 2).sum()) for frame in codes[:, 0]],
        "marked_pieces": [int(wire.label_pieces(frame)[1]) for frame in marked],
        "thin_pixels": [int(stage["thin"].sum()) for stage in stages],
        "recurring_pixels": [int(stage["recurring"].sum()) for stage in stages],
        "marked_box_share": [share(frame) for frame in marked],
        "thin_box_share": [share(stage["thin"]) for stage in stages],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--split-position", type=int, default=0)
    parser.add_argument("--synthetic", action="store_true", help="Time invented frames; no dataset is read")
    parser.add_argument("--synthetic-size", nargs=2, type=int, default=NATIVE_SIZE, metavar=("WIDTH", "HEIGHT"),
                        help="Frame size of the invented frames; the timings only mean something at the native size")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cases", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=2)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if min(args.cases, args.repeats) < 1 or args.warmups < 0:
        raise SystemExit("--cases and --repeats must be at least 1 and --warmups at least 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if args.synthetic:
        size = tuple(args.synthetic_size)
        cases = [synthetic_case(seed, size) for seed in range(args.cases)]
        prepare = DINOv2Preprocessor(size=518, wire_localization=True, crop_size=512, filter_device=args.device)
        prepare.static_mask = synthetic_static_mask(size)
        # Timing does not depend on the weights, so none are downloaded.
        encoder = FrameEncoder(pretrained=False)
    else:
        if not args.data_dir:
            raise SystemExit("DATA_DIR or --data-dir is required unless --synthetic")
        data_dir = _require_scratch(args.data_dir, _scratch_root(), "DATA_DIR")
        train, validation = (GuidewireDataset(data_dir, split_position=args.split_position, partition=name)
                             for name in ("train", "validation"))
        if not len(validation):
            raise SystemExit("No validation cases")
        # The positions ``benchmark_cases`` picks; only these cases are decoded.
        positions = np.linspace(0, len(validation) - 1, min(args.cases, len(validation)), dtype=int)
        cases = [validation[int(position)] for position in positions]
        prepare = build_crop_preprocessor(train, device=args.device)
        encoder = FrameEncoder()
    encoder = encoder.to(args.device).eval()
    head = GeometryHead(extra_dim=len(GEOMETRY_NAMES) + len(METADATA_NAMES)).to(args.device).eval()
    timing = time_inference(cases, prepare, encoder, head, args.device,
                            repeats=args.repeats, warmups=args.warmups)
    # The head is untrained, so its per-case actions mean nothing.
    timing.pop("case_actions")
    timing["overlap_matches_sequential"] = all(
        overlap_matches_sequential(case, prepare, encoder, args.device) for case in cases)
    timing["frames"] = "synthetic" if args.synthetic else f"split {args.split_position} validation"
    timing["host"] = host_threads()
    timing["slowest_case_wire_counts"] = wire_counts(cases[timing["slowest_case_position"]], prepare, args.device)
    print(json.dumps({"timing": {"heuristic": timing}}))
    return timing


if __name__ == "__main__":
    main()

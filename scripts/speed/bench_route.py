"""Time the latest-frame strict route (stage 4) against the original full searches.

Run from the repository root:  python scripts/speed/bench_route.py [--cases 8 --repeats 15]
The stage is CPU NumPy/SciPy work; CUDA is only synchronized around timers when present.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from unittest import mock

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guidewire.data import wire_localization as wire  # noqa: E402
from guidewire.diagnostics import single_frame_geometry as geo  # noqa: E402
from guidewire.pipeline.detect import (  # noqa: E402
    Detection, detection_heading, geometry_from_response,
)

try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:  # pragma: no cover
    torch, CUDA = None, False

HEIGHT, WIDTH = 1050, 1065


def sync():
    if CUDA:
        torch.cuda.synchronize()


def curve(rng, samples=2000):
    t = np.linspace(0, 1, samples)
    start = rng.uniform([0.05, 0.1], [0.3, 0.9]) * (WIDTH, HEIGHT)
    stop = rng.uniform([0.6, 0.1], [0.95, 0.9]) * (WIDTH, HEIGHT)
    bend = rng.uniform(40, 160) * np.sin(2 * np.pi * rng.uniform(0.5, 2.5) * t + rng.uniform(6))
    return np.stack([start[0] + (stop[0] - start[0]) * t,
                     start[1] + (stop[1] - start[1]) * t + bend], axis=1)


def synthetic_case(seed):
    """Continuous vessel response with branches, a wire mask, overlay boxes and an edge margin."""
    rng = np.random.default_rng(seed)
    centerline = np.zeros((HEIGHT, WIDTH), bool)
    paths = []
    for _ in range(6):
        path = curve(rng)
        paths.append(path)
        x, y = np.clip(np.rint(path).astype(int), 0, (WIDTH - 1, HEIGHT - 1)).T
        centerline[y, x] = True
    distance = ndimage.distance_transform_edt(~centerline)
    amplitude = ndimage.gaussian_filter(rng.uniform(size=(HEIGHT, WIDTH)), 25)
    amplitude = 0.3 + 0.65 * (amplitude - amplitude.min()) / np.ptp(amplitude)
    response = amplitude * np.exp(-distance ** 2 / 18) + rng.uniform(0, 0.08, (HEIGHT, WIDTH))
    ignore = np.zeros((HEIGHT, WIDTH), bool)
    margin = wire.EDGE_MARGIN
    ignore[:margin], ignore[-margin:], ignore[:, :margin], ignore[:, -margin:] = (True,) * 4
    for left, top, right, bottom in wire.MANUAL_BOXES.values():
        ignore[top:bottom, left:right] = True
    response[ignore] = 0
    main = paths[0]
    start = int(rng.integers(100, 900))
    wire_path = main[max(0, start - 300):start]
    mask = np.zeros((HEIGHT, WIDTH), bool)
    x, y = np.clip(np.rint(wire_path).astype(int), 0, (WIDTH - 1, HEIGHT - 1)).T
    mask[y, x] = True
    mask = ndimage.binary_dilation(mask)
    tip = (int(x[-1]), int(y[-1]))
    # Most goals lie on the wire's vessel; every fourth one is on another vessel.
    other = paths[1] if seed % 4 == 3 else main
    goal = tuple(map(float, other[int(rng.integers(start + 100, min(start + 900, 1999)))]))
    detection = Detection("heuristic", mask, tip, (float(x.mean()), float(y.mean())),
                          tuple(map(float, tip)), False, "tip", "border", ())
    return response.astype(np.float32), ignore, detection, goal


def run(case):
    response, ignore, detection, goal = case
    heading = detection_heading(detection, ignore.shape)
    return heading, geometry_from_response(goal, detection, ignore, response, heading)


def timed(function, repeats, warmups):
    for _ in range(warmups):
        function()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        function()
        sync()
        times.append(1e3 * (time.perf_counter() - start))
    return times


def stats(times):
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=3)
    args = parser.parse_args()
    cases = [synthetic_case(seed) for seed in range(args.cases)]

    mismatches, found, certified = 0, 0, 0
    max_angle_diff = 0.0
    for case in cases:
        heading, fast = run(case)
        with mock.patch.object(geo, "FAST_ROUTE", False):
            reference_heading, reference = run(case)
        same_heading = (heading is None and reference_heading is None) or (
            heading is not None and reference_heading is not None
            and np.array_equal(heading, reference_heading))
        if fast != reference or not same_heading:
            mismatches += 1
        if fast["angle_degrees"] is not None and reference["angle_degrees"] is not None:
            max_angle_diff = max(max_angle_diff,
                                 abs(fast["angle_degrees"] - reference["angle_degrees"]))
        found += fast["route_found"]
        # Count support routes certified without the full fallback search.
        strength, blocked, centers = geo._route_grid(case[0], case[1])
        nodes = ~blocked & (strength >= geo.VESSEL_MIN)
        source = geo._snap(case[2].tip_xy, nodes, centers)
        target = geo._snap(case[3], nodes, centers)
        if source is not None and target is not None:
            certified += geo._RouteWeights(strength, blocked, centers).search(
                nodes, source, target)[1]

    results = {}
    for name, enabled in (("new", True), ("old", False)):
        with mock.patch.object(geo, "FAST_ROUTE", enabled):
            per_case = [timed(lambda c=case: run(c), args.repeats, args.warmups) for case in cases]
        results[name] = stats(np.concatenate(per_case))
        print(f"{name}: " + ", ".join(f"case {i} {np.median(t):.2f} ms"
                                      for i, t in enumerate(per_case)), file=sys.stderr)
    speedup = results["old"]["median_ms"] / results["new"]["median_ms"]
    print(json.dumps({
        "stage": "route", "frame": [WIDTH, HEIGHT], "cases": args.cases, "cuda": CUDA,
        "old": results["old"], "new": results["new"], "speedup_median": speedup,
        "parity_mismatches": mismatches, "routes_found": int(found),
        "support_routes_certified": int(certified), "max_abs_angle_diff": max_angle_diff,
    }))


if __name__ == "__main__":
    main()

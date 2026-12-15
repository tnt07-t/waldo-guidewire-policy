"""Micro-benchmark of the history geometry stage: goal field, wire maps and the frame series.

Run from the repository root on a CUDA node:
    python scripts/speed/bench_history.py [--repeats 30] [--warmups 3]

OLD is the code before this change (upper-triangle graph built per call,
full undirected Dijkstra, dense mask upload, per-frame loop). NEW is the
cached symmetric graph, the bounded goal search, sparse mask scatter and the
vectorized series. Inputs are seeded synthetic native-resolution frames.
The last line printed is one JSON object.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guidewire.geometry import fields  # noqa: E402
from guidewire.geometry.descriptors import GOAL_FACTOR, fill_missing, frame_series, wire_maps  # noqa: E402
from guidewire.geometry.model import route_features  # noqa: E402
from guidewire.pipeline.inference import _goal_field  # noqa: E402

HEIGHT, WIDTH = 1050, 1065
EDGE = 12


def old_goal_field(cost, goal):
    nodes = fields.coarse_node([goal], GOAL_FACTOR, cost.shape)
    return fields.dijkstra(fields.grid_graph(cost, GOAL_FACTOR), directed=False,
                           indices=nodes).reshape(cost.shape)


def old_frame_series(wire, roadmap, recurring, goal_field, goal_xy, depth, time_s, *, pixels=None):
    """frame_series as it was before this change."""
    route, distance, found = [], [], []
    if pixels is None:
        pixels = map(np.nonzero, recurring[1:])
    for ys, xs in pixels:
        found.append(len(ys) > 0)
        if len(ys):
            points = np.stack((xs, ys), 1)
            route.append(fields.sample_coarse(goal_field, points, GOAL_FACTOR).min())
            distance.append(np.hypot(xs - goal_xy[0], ys - goal_xy[1]).min())
        else:
            route.append(np.nan)
            distance.append(np.nan)
    found = np.asarray(found)
    far = float(np.quantile(goal_field[np.isfinite(goal_field)], 0.95))
    diagonal = float(np.hypot(*recurring.shape[1:]))
    history = wire[1:]
    on_vessel = ((history * roadmap).sum((1, 2)) / history.sum((1, 2)).clamp_min(1e-6)).cpu().numpy()
    return np.stack((
        np.asarray(depth, dtype=np.float64), np.asarray(time_s, dtype=np.float64),
        fill_missing(route, found, far), fill_missing(distance, found, diagonal),
        on_vessel, found.astype(np.float64),
    ), 1).astype(np.float32)


def centerline(t, phase):
    """Native (x, y) on a curvy vessel for t in [0, 1]."""
    x = 60 + t * (WIDTH - 120)
    y = HEIGHT / 2 + 260 * math.sin(2.6 * math.pi * t + phase) + 60 * math.sin(9 * t)
    return x, y


def synthetic_case(scenario, device, seed=0):
    """Quantized roadmap like inference, six wire masks and the goal for one scenario."""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    roadmap = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for phase, radius in ((0.0, 9.0), (1.7, 6.0), (3.1, 4.0)):
        for t in np.linspace(0, 1, 400):
            x, y = centerline(t, phase)
            x0, x1 = int(max(x - 3 * radius, 0)), int(min(x + 3 * radius + 1, WIDTH))
            y0, y1 = int(max(y - 3 * radius, 0)), int(min(y + 3 * radius + 1, HEIGHT))
            if x0 < x1 and y0 < y1:
                squared = (xs[y0:y1, x0:x1] - x) ** 2 + (ys[y0:y1, x0:x1] - y) ** 2
                patch = np.exp(-squared / (2 * radius ** 2))
                np.maximum(roadmap[y0:y1, x0:x1], patch, out=roadmap[y0:y1, x0:x1])
    roadmap = np.clip(roadmap + rng.uniform(0, 0.06, roadmap.shape).astype(np.float32), 0, 1)
    # Overlay boxes and the edge margin carry no response.
    for x0, y0, w, h in ((30, 40, 220, 60), (WIDTH - 260, 30, 230, 50), (40, HEIGHT - 90, 180, 60)):
        roadmap[y0:y0 + h, x0:x0 + w] = 0
    roadmap[:EDGE], roadmap[-EDGE:], roadmap[:, :EDGE], roadmap[:, -EDGE:] = 0, 0, 0, 0
    roadmap = torch.from_numpy(np.round(roadmap * 255) / 255).to(device)

    goal_t = {"near": 0.62, "far": 0.95, "empty": 0.8}[scenario]
    tips = {"near": np.linspace(0.40, 0.58, 6), "far": np.linspace(0.05, 0.20, 6),
            "empty": np.linspace(0.3, 0.5, 6)}[scenario]
    goal = np.asarray(centerline(goal_t, 0.0), dtype=np.float64)
    masks = np.zeros((7, HEIGHT, WIDTH), dtype=bool)
    if scenario != "empty":
        for frame, tip in enumerate(tips, start=1):
            if frame == 3:
                continue  # one frame without a recurring wire
            for t in np.linspace(max(tip - 0.12, 0), tip, 900):
                x, y = centerline(t, 0.0)
                cx, cy = int(round(x + rng.normal(0, 0.4))), int(round(y + rng.normal(0, 0.4)))
                masks[frame, cy - 1:cy + 1, cx - 1:cx + 1] = True
    pixels = [np.divmod(np.flatnonzero(mask), WIDTH) for mask in masks[1:]]
    depth = list(np.linspace(-6.0, 0.0, 6))
    times = list(np.linspace(-2.5, 0.0, 6))
    return roadmap, masks, pixels, goal, depth, times


def run_old(roadmap, masks, pixels, goal, depth, times, device):
    cost = fields.coarse_cost(roadmap, GOAL_FACTOR)
    field = old_goal_field(cost, goal)
    maps = torch.from_numpy(masks).to(device).float()
    series = old_frame_series(maps, roadmap, masks, field, goal, depth, times, pixels=pixels)
    return series, route_features(torch.from_numpy(series)[None])[0].numpy()


def run_new(roadmap, masks, pixels, goal, depth, times, device):
    cost = fields.coarse_cost(roadmap, GOAL_FACTOR)
    field = _goal_field(cost, goal, pixels)
    maps = wire_maps(pixels, masks.shape[1:], device)
    series = frame_series(maps, roadmap, None, field, goal, depth, times, pixels=pixels)
    return series, route_features(torch.from_numpy(series)[None])[0].numpy()


def timed(function, warmups, repeats):
    for _ in range(warmups):
        function()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start))
    return {"median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda")
    report = {"stage": "history", "repeats": args.repeats, "warmups": args.warmups, "scenarios": {}}
    for scenario in ("near", "far", "empty"):
        case = synthetic_case(scenario, device)
        roadmap, masks, pixels, goal, depth, times = case
        old = timed(lambda: run_old(*case, device), args.warmups, args.repeats)
        new = timed(lambda: run_new(*case, device), args.warmups, args.repeats)
        old_series, old_derived = run_old(*case, device)
        new_series, new_derived = run_new(*case, device)

        cost = fields.coarse_cost(roadmap, GOAL_FACTOR)
        node = fields.coarse_node([goal], GOAL_FACTOR, cost.shape)
        exact_field = fields.search_field(cost, node, GOAL_FACTOR, exact=True)
        fast_field = fields.search_field(cost, node, GOAL_FACTOR)
        parts = {
            "graph_old": timed(lambda: fields.grid_graph(cost, GOAL_FACTOR), 1, args.repeats),
            "graph_new": timed(lambda: fields.symmetric_grid_graph(cost, GOAL_FACTOR), 1, args.repeats),
            "full_search_old": timed(lambda: old_goal_field(cost, goal), 1, args.repeats),
            "full_search_new": timed(lambda: fields.search_field(cost, node, GOAL_FACTOR), 1, args.repeats),
            "goal_search_new": timed(lambda: _goal_field(cost, goal, pixels), 1, args.repeats),
            "mask_upload_old": timed(lambda: torch.from_numpy(masks).to(device).float(), 1, args.repeats),
            "mask_upload_new": timed(lambda: wire_maps(pixels, masks.shape[1:], device), 1, args.repeats),
        }
        dense = torch.from_numpy(masks).to(device).float()
        report["scenarios"][scenario] = {
            "old": old, "new": new, "speedup": old["median_ms"] / new["median_ms"],
            "parts": parts,
            "parity": {
                "series_equal": bool(np.array_equal(old_series, new_series)),
                "series_max_abs": float(np.nanmax(np.abs(old_series - new_series))),
                "features_equal": bool(np.array_equal(old_derived, new_derived)),
                "full_field_equal": bool(np.array_equal(exact_field, fast_field)),
                "wire_maps_equal": bool(torch.equal(dense, wire_maps(pixels, masks.shape[1:], device))),
                "wire_found": int(sum(len(ys) > 0 for ys, _ in pixels)),
            },
        }
        print(scenario, json.dumps(report["scenarios"][scenario]), flush=True)
    report["parity_ok"] = all(all(v for k, v in s["parity"].items() if k.endswith("_equal"))
                              for s in report["scenarios"].values())
    report["median_speedup"] = float(np.median([s["speedup"] for s in report["scenarios"].values()]))
    print(json.dumps(report))


if __name__ == "__main__":
    main()

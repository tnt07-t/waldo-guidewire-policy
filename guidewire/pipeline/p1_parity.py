"""Check device P1 rows against the CPU gallery path before fitting.

Reports, per recipe, how far the device rows move from the original CPU
extraction and whether single-recipe decisions reproduce the fitting rows
exactly. Uses evenly spaced training cases only.
"""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from guidewire.data.dataset import GuidewireDataset
from guidewire.data.wire_localization import fit_static_mask
from guidewire.diagnostics import single_frame_geometry as geo, vessel_maps, vessel_routes
from guidewire.pipeline.detect import detection_heading, heuristic_detection, heuristic_history_masks
from guidewire.pipeline.features import case_geometry_features, metadata_vector
from guidewire.pipeline.p1 import SCHEMAS, model_input, model_inputs, paired_rows


def reference_inputs(case, static_mask, device="cpu"):
    """The original extraction: SciPy cleaning and CPU layered maps, as in the gallery."""
    frames, goal = case["history"], np.asarray(case["goal_xy"])
    detection = heuristic_detection(frames, case["depth_relative_mm"], static_mask=static_mask,
                                    device=device)
    masks = heuristic_history_masks(frames, static_mask=static_mask, device=device)
    _, geometry = case_geometry_features(case, detection, history_masks=masks,
                                         static_mask=static_mask, device=device)
    base = np.concatenate((geometry, metadata_vector(case))).astype(np.float32)
    size = frames[-1].size
    prepared = [geo._prepare_frame(frame) for frame in frames]
    response, keep_response, _ = vessel_maps.layered_maps(prepared)
    ignore = prepared[-1][1]
    grid = vessel_routes.RouteGrid(response, ignore)
    heading = detection_heading(detection, ignore.shape)
    tip = None if detection.missing_tip else detection.tip_xy
    strict, search = vessel_routes.strict(grid, ignore, tip, goal, heading)
    closest = vessel_routes.closest_reachable(grid, strict, search, goal, heading)
    keep_grid = vessel_routes.RouteGrid(keep_response, ignore)
    keep, _ = vessel_routes.strict(keep_grid, ignore, tip, goal, heading)
    return paired_rows(base, {"keep": (keep, keep_grid), "strict": (strict, grid),
                              "closest": (closest, grid)}, goal, size, tip)


def _timed(function, device, *args):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = function(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, 1000 * (time.perf_counter() - start)


def compare(cases, mask, device, recipes):
    route = SCHEMAS["baseline"].index("route_found")
    drift = {name: {"rows_changed": 0, "route_found_flips": 0, "max_abs_difference": 0.}
             for name in recipes}
    replay = {name: 0 for name in recipes}
    times = {"reference_ms": [], "device_ms": []}
    for case in cases:
        expected, reference_ms = _timed(reference_inputs, device, case, mask, device)
        rows, device_ms = _timed(model_inputs, device, case, mask, device, recipes)
        times["reference_ms"].append(reference_ms)
        times["device_ms"].append(device_ms)
        for name in recipes:
            difference = np.abs(rows[name].astype(np.float64) - expected[name])
            entry = drift[name]
            entry["rows_changed"] += int(not np.allclose(rows[name], expected[name],
                                                         rtol=1e-5, atol=1e-6))
            entry["route_found_flips"] += int(rows[name][route] != expected[name][route])
            entry["max_abs_difference"] = max(entry["max_abs_difference"], float(difference.max()))
            replay[name] += int(not np.array_equal(model_input(case, mask, name, device), rows[name]))
    return drift, replay, {name: {"median": float(np.median(values)),
                                  "p95": float(np.percentile(values, 95))}
                           for name, values in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-position", type=int, choices=(0, 1), default=0)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--recipes", nargs="+", choices=tuple(SCHEMAS), default=tuple(SCHEMAS),
                        help="Recipes to check; the C refit (baseline) is always included")
    args = parser.parse_args()
    if args.cases < 2:
        parser.error("--cases must be at least 2")
    if not (args.data_dir or os.environ.get("PSCRATCH")):
        parser.error("Set DATA_DIR or PSCRATCH")
    root = args.data_dir or Path(os.environ["PSCRATCH"]) / "CS5470_FinalProject/shorthorizon2"
    dataset = GuidewireDataset(root, split_position=args.split_position, partition="train")
    device = torch.device(args.device)
    mask = fit_static_mask(dataset)
    indices = np.linspace(0, len(dataset) - 1, min(args.cases, len(dataset)), dtype=int)
    cases = [dataset.read_window(i, 6, marked_goal=False) for i in indices]
    # Warm kernels and caches outside the comparison.
    reference_inputs(cases[0], mask, device)
    model_inputs(cases[0], mask, device)
    recipes = ("baseline", *dict.fromkeys(name for name in args.recipes if name != "baseline"))
    drift, replay, times = compare(cases, mask, device, recipes)
    print(json.dumps({
        "split_position": args.split_position, "partition": "train", "cases": len(cases),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "per_case_all_recipes_ms": times,
        "drift_from_cpu_reference": drift,
        "single_recipe_replay_mismatches": replay,
    }, indent=2, allow_nan=False))
    if any(replay.values()):
        raise SystemExit("Single-recipe rows differ from the fitting rows")


if __name__ == "__main__":
    main()

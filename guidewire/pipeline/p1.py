"""Build model C inputs from strict and closest-reachable layered vessel traces.

Vessel maps run on ``device`` through ``p1_maps``. Fitting and single-recipe
decisions share every map function, so replayed rows match the saved ones on
the device that extracted them. The CPU gallery in ``diagnostics`` remains the
visual reference.
"""

import numpy as np
import torch

from guidewire.data.image_filters import torch_ops
from guidewire.diagnostics import single_frame_geometry as geo, vessel_routes
from guidewire.pipeline import p1_maps
from guidewire.pipeline.detect import (
    detection_from_stages, detection_heading, geometry_from_response, heuristic_stages,
    history_masks_from_stages,
)
from guidewire.pipeline.features import (
    GEOMETRY_NAMES, METADATA_NAMES, geometry_vector, metadata_vector, route_feature_values,
    window_series,
)
from guidewire.pipeline.inference import Timeline

BASE = GEOMETRY_NAMES + METADATA_NAMES
BASIC = BASE + ("partial_route", "endpoint_goal_distance")
RICH = BASIC + ("initial_goal_gain", "upcoming_bend", "initial_gain_valid", "bend_valid")
MAP_FEATURES = RICH + ("tip_vessel_response", "tip_response_valid", "goal_vessel_response",
                       "goal_response_valid", "path_response_p10", "path_response_valid")
SCHEMAS = {
    "baseline": BASE, "keep38": BASE, "strict38": BASE, "strict40": BASIC, "strict44": RICH,
    "closest40": BASIC, "closest44": RICH, "keep44": RICH,
    "keep50": MAP_FEATURES, "closest50": MAP_FEATURES,
    # keep40 adds the strict endpoint residual to Keep; closest38 adds only the partial route.
    "keep40": BASIC, "closest38": BASE,
}


def extraction_settings(device):
    device = torch.device(device)
    return {"maps": "p1_maps", "device": device.type,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__}


def route_details(route, goal, size):
    """Six extra inputs. Distances use native image diagonal, angles use 180 degrees."""
    partial = float(route.status == "partial")
    values = np.zeros(6)
    if not len(route.path):
        return values
    diagonal = np.hypot(*size)
    path = route.path
    values[:2] = partial, np.linalg.norm(path[-1] - goal) / diagonal
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if arc[-1] >= 24:
        middle = np.array([np.interp(24, arc, axis) for axis in path.T])
        values[2] = (np.linalg.norm(path[0] - goal) - np.linalg.norm(middle - goal)) / diagonal
        values[4] = 1
        if arc[-1] >= 48:
            end = np.array([np.interp(48, arc, axis) for axis in path.T])
            first, second = geo._unit(middle - path[0]), geo._unit(end - middle)
            if first is not None and second is not None:
                values[3] = geo._angle(first, second) / 180
                values[5] = 1
    return values


def map_evidence(grid, tip, goal, route):
    """Read vessel-filter strengths on the same grid used to trace the path."""
    values = np.zeros(6)
    for offset, point in ((0, tip), (2, goal)):
        if point is None:
            continue
        col, row = np.floor_divide(point, geo.GRID_STEP).astype(int)
        height, width = grid.blocked.shape
        if 0 <= row < height and 0 <= col < width and not grid.blocked[row, col]:
            values[offset:offset+2] = grid.strength[row, col], 1
    if len(route.path) >= 2:
        cols, rows = (route.path.astype(int) // geo.GRID_STEP).T
        values[4:] = np.percentile(grid.strength[rows, cols], 10), 1
    return values


def _route_row(base, route, goal, size, names, grid, tip):
    row = base.copy()
    start = BASE.index("route_found")
    row[start:start+4] = route_feature_values(route.status == "success", route.length,
                                             route.angle, size)
    if names == BASE:
        return row
    details = route_details(route, goal, size)
    if names == BASIC:
        details = details[:len(BASIC) - len(BASE)]
    if names == MAP_FEATURES:
        details = np.r_[details, map_evidence(grid, tip, goal, route)]
    return np.concatenate((row, details)).astype(np.float32)


def _layered_route(response, ignore, detection, goal, closest):
    grid = vessel_routes.RouteGrid(response, ignore)
    heading = detection_heading(detection, ignore.shape)
    tip = None if detection.missing_tip else detection.tip_xy
    route, search = vessel_routes.strict(grid, ignore, tip, goal, heading)
    if closest:
        route = vessel_routes.closest_reachable(grid, route, search, goal, heading)
    return route, grid, tip


def _wire_inputs(case, static_mask, device):
    """Detect the tip and build the history series from one shared wire pass."""
    if len(case["history"]) != 6:
        raise ValueError("The P1 experiment requires six history frames")
    stages = heuristic_stages(case["history"], static_mask=static_mask, device=device)
    detection = detection_from_stages(stages, case["depth_relative_mm"])
    masks = history_masks_from_stages(stages)
    return detection, window_series(case, masks, static_mask=static_mask, device=device)


def _latest_map(frames, detection):
    """Model C: f6 response and heading, skipped without a tip."""
    if detection.missing_tip or detection.tip_xy is None:
        return None, None
    response = p1_maps.latest_response(frames).cpu().numpy()
    return response, detection_heading(detection, response.shape)


def _base(case, detection, series, frames, response=None, heading=None):
    geometry = geometry_from_response(case["goal_xy"], detection, frames.ignore_np[-1],
                                      response, heading)
    return np.concatenate((geometry_vector(geometry), series,
                           metadata_vector(case))).astype(np.float32)


@torch.inference_mode()
def model_input(case, static_mask, recipe, device="cpu", timeline=None):
    """Extract one recipe without computing any other variant's map or route."""
    names = SCHEMAS[recipe]
    goal = np.asarray(case["goal_xy"])
    trace = timeline or Timeline(False)
    with torch_ops.exact_float32():
        detection, series = _wire_inputs(case, static_mask, device)
        frames = trace.run("route_frames", p1_maps.RouteFrames, case["history"], device)
        if recipe == "baseline":
            response, heading = trace.run("latest_map", _latest_map, frames, detection)
            return trace.run("latest_route", _base, case, detection, series, frames,
                             response, heading)
        kind = "keep" if recipe.startswith("keep") else "fade"
        maps, _ = trace.run("latest_map", p1_maps.layered_maps, frames, (kind,))
        route, grid, tip = trace.run("latest_route", _layered_route, maps[kind],
                                     frames.ignore_np[-1], detection, goal,
                                     recipe.startswith("closest"))
    base = _base(case, detection, series, frames)
    return _route_row(base, route, goal, case["history"][-1].size, names, grid, tip)


@torch.inference_mode()
def model_inputs(case, static_mask, device="cpu", recipes=tuple(SCHEMAS)):
    """Extract the requested paired rows from one six-frame case, building only the maps they use."""
    recipes = tuple(recipes)
    goal = np.asarray(case["goal_xy"])
    fade = any(name.startswith(("strict", "closest")) for name in recipes)
    keep = any(name.startswith("keep") for name in recipes)
    kinds = ("fade",) * fade + ("keep",) * keep
    with torch_ops.exact_float32():
        detection, series = _wire_inputs(case, static_mask, device)
        frames = p1_maps.RouteFrames(case["history"], device)
        latest = _latest_map(frames, detection) if "baseline" in recipes else (None, None)
        base = _base(case, detection, series, frames, *latest)
        maps = p1_maps.layered_maps(frames, kinds)[0] if kinds else {}
    ignore = frames.ignore_np[-1]
    heading = detection_heading(detection, ignore.shape)
    tip = None if detection.missing_tip else detection.tip_xy
    routes = {}
    if fade:
        grid = vessel_routes.RouteGrid(maps["fade"], ignore)
        strict, search = vessel_routes.strict(grid, ignore, tip, goal, heading)
        routes["strict"] = strict, grid
        routes["closest"] = vessel_routes.closest_reachable(grid, strict, search, goal, heading), grid
    if keep:
        keep_grid = vessel_routes.RouteGrid(maps["keep"], ignore)
        routes["keep"] = vessel_routes.strict(keep_grid, ignore, tip, goal, heading)[0], keep_grid
    rows = paired_rows(base, routes, goal, case["history"][-1].size, tip)
    return {name: rows[name] for name in recipes}


def paired_rows(base, routes, goal, size, tip):
    """Every scheduled recipe from the C row and the Keep, strict and closest routes."""
    rows = {"baseline": base}
    for name, (route, route_grid) in routes.items():
        rich = _route_row(base, route, goal, size, RICH, route_grid, tip)
        widths = {38: rich[:len(BASE)].copy(), 40: rich[:len(BASIC)].copy(), 44: rich}
        if f"{name}50" in SCHEMAS:
            evidence = map_evidence(route_grid, tip, goal, route)
            widths[50] = np.concatenate((rich, evidence)).astype(np.float32)
        rows.update({f"{name}{width}": row for width, row in widths.items()
                     if f"{name}{width}" in SCHEMAS})
    return rows

"""Build model C inputs from strict and closest-reachable layered vessel traces."""

import numpy as np

from guidewire.diagnostics import single_frame_geometry as geo, vessel_maps, vessel_routes
from guidewire.pipeline.detect import detection_heading, heuristic_detection, heuristic_history_masks
from guidewire.pipeline.features import (
    GEOMETRY_NAMES, METADATA_NAMES, case_geometry_features, metadata_vector, route_feature_values,
)

BASE = GEOMETRY_NAMES + METADATA_NAMES
BASIC = BASE + ("partial_route", "endpoint_goal_distance")
RICH = BASIC + ("initial_goal_gain", "upcoming_bend", "initial_gain_valid", "bend_valid")
MAP_FEATURES = RICH + ("tip_vessel_response", "tip_response_valid", "goal_vessel_response",
                       "goal_response_valid", "path_response_p10", "path_response_valid")
SCHEMAS = {
    "baseline": BASE, "keep38": BASE, "strict38": BASE, "strict40": BASIC, "strict44": RICH,
    "closest40": BASIC, "closest44": RICH, "keep44": RICH,
    "keep50": MAP_FEATURES, "closest50": MAP_FEATURES,
}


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


def model_inputs(case, static_mask, device="cpu"):
    """Extract all paired rows from one six-frame case, for fitting or fresh inference."""
    frames, goal = case["history"], np.asarray(case["goal_xy"])
    if len(frames) != 6:
        raise ValueError("The P1 experiment requires six history frames")
    detection = heuristic_detection(frames, case["depth_relative_mm"], static_mask=static_mask,
                                   device=device)
    masks = heuristic_history_masks(frames, static_mask=static_mask, device=device)
    _, geometry = case_geometry_features(case, detection, history_masks=masks,
                                         static_mask=static_mask, device=device)
    base = np.concatenate((geometry, metadata_vector(case))).astype(np.float32)
    size = frames[-1].size
    prepared = [geo._prepare_frame(frame) for frame in frames]
    response, keep_response, _ = vessel_maps.layered_maps(prepared)
    grid = vessel_routes.RouteGrid(response, prepared[-1][1])
    heading = detection_heading(detection, prepared[-1][1].shape)
    tip = None if detection.missing_tip else detection.tip_xy
    strict, search = vessel_routes.strict(grid, prepared[-1][1], tip, goal, heading)
    closest = vessel_routes.closest_reachable(grid, strict, search, goal, heading)
    keep_grid = vessel_routes.RouteGrid(keep_response, prepared[-1][1])
    keep, _ = vessel_routes.strict(keep_grid, prepared[-1][1], tip, goal, heading)
    start = BASE.index("route_found")
    rows = {"baseline": base}
    for name, route, route_grid in (("keep", keep, keep_grid), ("strict", strict, grid),
                                    ("closest", closest, grid)):
        row = base.copy()
        row[start:start+4] = route_feature_values(route.status == "success", route.length,
                                                 route.angle, size)
        if name in ("keep", "strict"):
            rows[name+"38"] = row
        rich = np.concatenate((row, route_details(route, goal, size))).astype(np.float32)
        rows[name+"44"] = rich
        if name in ("strict", "closest"):
            rows[name+"40"] = rich[:len(BASIC)]
        if name in ("keep", "closest"):
            evidence = map_evidence(route_grid, tip, goal, route)
            rows[name+"50"] = np.concatenate((rich, evidence)).astype(np.float32)
    return rows

"""Strict routes, a one-gap fallback, and branch diagnostics for the gallery."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra

from guidewire.diagnostics import single_frame_geometry as geo


DIRECTIONS = tuple((dy, dx) for dy, dx in product((-1, 0, 1), repeat=2) if dy or dx)


SETTINGS = {
    "grid_step_px": geo.GRID_STEP, "support": geo.VESSEL_MIN, "strong_support": geo.VESSEL_STRONG,
    "snap_px": geo.SNAP_LIMIT, "heading_window_px": geo.DIRECTION_WINDOW, "turn_cost": 0,
    "bridge_max_px": 12, "bridge_max_weak_cells": 3, "bridge_min_weak_response": .08,
    "bridge_max_turn_degrees": 45, "bridge_min_supported_px": 6,
    "bridge_cost_multiplier": 2, "bridge_response_floor": .05,
    "reverse_degrees": 135, "entry_max_px": 24, "entry_max_degrees": 45,
}


@dataclass
class Route:
    status: str
    snap_tip: np.ndarray | None
    snap_goal: np.ndarray | None
    path: np.ndarray
    warnings: list
    cost: float | None = None
    direction: np.ndarray | None = None
    angle: float | None = None
    length: float = 0
    repair: dict | None = None

    def with_path(self, path, heading, cost):
        direction = geo._route_direction(path)
        angle = geo._angle(heading, direction) if heading is not None and direction is not None else None
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        return replace(self, status="success", path=path, cost=float(cost), direction=direction,
                       angle=angle, length=length)


class RouteGrid:
    def __init__(self, response, ignore):
        self.strength, self.blocked, self.centers = geo._route_grid(response, ignore)
        self.points = self.centers.reshape(-1, 2)
        self.nodes = ~self.blocked & (self.strength >= geo.VESSEL_MIN)
        self.graph = geo._route_graph(self.nodes.size, *geo._route_edges(
            self.strength, self.nodes, self.blocked, self.centers))

    def search(self, start):
        return dijkstra(self.graph, directed=False, indices=start, return_predecessors=True)

    def snap(self, point):
        return None if point is None else geo._snap(point, self.nodes, self.centers)


def masked(point, ignore):
    return point is not None and bool(ignore[round(point[1]), round(point[0])])


def strict(grid, ignore, tip, goal, heading):
    source, target = grid.snap(tip), grid.snap(goal)
    warnings = [f"{name} lies in a masked region"
                for name, point in (("Tip", tip), ("Goal", goal)) if masked(point, ignore)]
    if heading is None:
        warnings.append("Wire heading unavailable")
    if tip is None:
        status = "missing tip"
    elif source is None:
        status = "both unmatched" if target is None else "tip unmatched"
    elif target is None:
        status = "goal unmatched"
    elif source == target:
        status = "same snapped cell"
    else:
        status = "disconnected graph"
    result = Route(status, None if source is None else grid.points[source],
                   None if target is None else grid.points[target], np.empty((0, 2)), warnings)
    if status != "disconnected graph":
        return result, None
    search = grid.search(source)
    distances, previous = search
    if not np.isfinite(distances[target]):
        return result, (source, target, search)
    path = grid.points[geo._path_ids(previous, source, target)]
    result = result.with_path(path, heading, distances[target])
    if result.direction is None:
        warnings.append("Route entrance direction unavailable")
    else:
        geo._threshold_warnings(grid.strength, grid.blocked, grid.centers, tip, goal,
                                path, result.direction, warnings)
    return result, None


def closest_reachable(grid, strict_route, disconnected, goal, heading):
    """Follow supported cells to the closest reachable point for a failed goal."""
    if strict_route.status not in ("goal unmatched", "disconnected graph"):
        return strict_route
    if disconnected is None:
        source = grid.snap(strict_route.snap_tip)
        costs, previous = grid.search(source)
    else:
        source, _, (costs, previous) = disconnected
    reachable = np.flatnonzero(np.isfinite(costs))
    offsets = grid.points[reachable] - goal
    squared = np.einsum("ij,ij->i", offsets, offsets)
    nearest = reachable[squared == squared.min()]
    end = nearest[np.argmin(costs[nearest])]
    path = grid.points[geo._path_ids(previous, source, end)]
    result = strict_route.with_path(path, heading, costs[end])
    return replace(result, status="partial")


def clear_segment(ignore, start, stop):
    # Subpixel sampling covers the rasterized line, including short snap-scale rays.
    steps = int(np.ceil(2 * np.linalg.norm(np.subtract(stop, start)))) + 1
    x, y = np.rint(np.linspace(start, stop, steps)).astype(int).T
    return not ignore[y, x].any()


def supported_direction(points, previous, end, root):
    """Direction looking away from the endpoint along its strict predecessor chain."""
    current, distance = end, 0.
    while current != root and distance < 6:
        before = int(previous[current])
        distance += np.linalg.norm(points[current] - points[before])
        current = before
    return geo._unit(points[current] - points[end]) if distance >= 6 else None


def _gap_candidates(grid, source_dist, goal_dist, rejected):
    height, width = grid.nodes.shape
    strength = grid.strength.ravel()
    for start in np.flatnonzero(np.isfinite(source_dist)):
        y, x = divmod(int(start), width)
        for dy, dx in DIRECTIONS:
            cells = [int(start)]
            for k in range(1, 5):
                row, col = y + k * dy, x + k * dx
                if not (0 <= row < height and 0 <= col < width):
                    break
                if grid.blocked[row, col] or (dy and dx and (grid.blocked[row-dy, col]
                                                or grid.blocked[row, col-dx])):
                    rejected["mask or blocked corner"] += 1
                    break
                stop = row * width + col
                cells.append(stop)
                if np.linalg.norm(grid.points[stop] - grid.points[start]) > 12:
                    rejected["length limit"] += 1
                    break
                if grid.nodes[row, col]:
                    if k > 1 and np.isfinite(goal_dist[stop]):
                        if strength[cells[1:-1]].max() >= .08:
                            yield cells
                        else:
                            rejected["weak evidence below 0.08"] += 1
                    break


def repair_gap(grid, ignore, strict_route, disconnected, heading):
    if disconnected is None:
        return strict_route
    source, target, (source_dist, source_previous) = disconnected
    goal_dist, goal_previous = grid.search(target)
    rejected = Counter()
    candidates = 0
    best = None
    strength = grid.strength.ravel()
    for cells in _gap_candidates(grid, source_dist, goal_dist, rejected):
        start, stop = cells[0], cells[-1]
        points = grid.points[cells]
        if not clear_segment(ignore, points[0], points[-1]):
            rejected["masked segment"] += 1
            continue
        incoming = supported_direction(grid.points, source_previous, start, source)
        outgoing = supported_direction(grid.points, goal_previous, stop, target)
        if incoming is None or outgoing is None:
            rejected["insufficient supported path"] += 1
            continue
        direction = geo._unit(points[-1] - points[0])
        turns = [geo._angle(-incoming, direction), geo._angle(direction, outgoing)]
        if max(turns) > 45 + 1e-9:
            rejected["turn over 45 degrees"] += 1
            continue
        support = strength[cells]
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cost = 2 * np.sum(lengths / np.maximum((support[1:] + support[:-1]) / 2, .05))
        rank = (source_dist[start] + cost + goal_dist[stop], float(lengths.sum()), start, stop)
        candidates += 1
        if best is None or rank < best[0]:
            best = rank, cells, turns
    repair = dict(attempted=True, accepted=best is not None, candidate_count=candidates,
                  rejection_counts=dict(rejected))
    if best is None:
        return replace(strict_route, repair=repair)
    (cost, gap_length, start, stop), cells, turns = best
    first = geo._path_ids(source_previous, source, start)
    last = geo._path_ids(goal_previous, target, stop)[::-1]
    path = grid.points[first + cells[1:-1] + last]
    result = strict_route.with_path(path, heading, cost)
    warnings = [*result.warnings, "Inferred bridge; strict strong-threshold route unconfirmed"]
    if result.direction is None:
        warnings.append("Route entrance direction unavailable")
    repair.update(path_slice=[len(first)-1, len(first)+len(cells)-1], length=gap_length,
                  fraction=gap_length / result.length, support=strength[cells].tolist(), turns=turns)
    return replace(result, warnings=warnings, repair=repair)


def _axis(points):
    if len(points) < 3:
        return None
    _, scales, vectors = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    return vectors[0] if scales[0] > 1.8 * scales[1] else None


def _nearby(grid, point, radius):
    # Limit local work to a small window in native coordinates.
    x, y = np.asarray(point, dtype=int) // geo.GRID_STEP
    reach = int(np.ceil(radius / geo.GRID_STEP)) + 1
    rows = slice(max(y-reach, 0), y+reach+1)
    cols = slice(max(x-reach, 0), x+reach+1)
    yy, xx = np.nonzero(grid.nodes[rows, cols])
    ids = (yy + rows.start) * grid.nodes.shape[1] + xx + cols.start
    return ids[np.linalg.norm(grid.points[ids] - point, axis=1) <= radius]


def branch_check(grid, ignore, tip, heading, goal, p2, c, keep):
    info = dict(status="direction unavailable", uncertain=[], entries=[])
    if tip is None:
        return info
    tip_cell = tuple(int(v) // geo.GRID_STEP for v in tip[::-1])
    local = bool(grid.nodes[tip_cell])
    info.update(tip_cell_xy=grid.centers[tip_cell], local_support=local,
                tip_cell_strength=float(grid.strength[tip_cell]), nearest_supported_xy=p2.snap_tip)
    if masked(tip, ignore) or grid.blocked[tip_cell]:
        info["uncertain"].append("masked tip or tip cell")
    if p2.snap_tip is None and (c.snap_tip is not None or keep.snap_tip is not None):
        info["uncertain"].append("map disagreement")
    neighbors = grid.points[_nearby(grid, tip, 12)]
    if len(neighbors) >= 5 and _axis(neighbors) is None:
        info["uncertain"].append("ambiguous local vessel directions")
    if not local and p2.snap_tip is not None:
        info["uncertain"].append("support only within snap radius")
    if heading is None:
        return info
    if info["uncertain"]:
        info["status"] = "uncertain placement"
    if local:
        if p2.angle is None:
            info["status"] = "branch unresolved"
        elif p2.angle >= 135:
            delta = np.diff(p2.path, axis=0) @ heading
            exits = np.flatnonzero(delta >= 0)
            end = max(2, int(exits[0])+1) if len(exits) else len(p2.path)
            info.update(status="possible wrong branch", reverse_path=p2.path[:end],
                        fork="uncertain; inspect the first visible fork against the shaft")
        else:
            info["status"] = "route direction measured"
    if local or info["uncertain"]:
        return info

    ids = _nearby(grid, tip, 24)
    graph = grid.graph[ids][:, ids]
    _, groups = connected_components(graph, directed=False)
    target = grid.snap(goal)
    connected = None if target is None else np.isfinite(grid.search(target)[0])
    entries = []
    for label in np.unique(groups):
        group = ids[groups == label]
        points = grid.points[group]
        delta = points - tip
        distance = np.linalg.norm(delta, axis=1)
        cosine = (delta @ heading) / distance
        for i in np.argsort(distance, kind="stable"):
            if cosine[i] < np.sqrt(.5) or not clear_segment(ignore, tip, points[i]):
                continue
            axis = _axis(points)
            lateral_offset = distance[i] * np.sqrt(max(0., 1 - cosine[i] ** 2))
            entries.append(dict(xy=points[i], distance=float(distance[i]),
                                angle=float(np.degrees(np.arccos(np.clip(cosine[i], -1, 1)))),
                                projection_hit=bool(lateral_offset <= geo.GRID_STEP / 2),
                                axis_angle=None if axis is None else min(
                                    geo._angle(axis, heading), geo._angle(-axis, heading)),
                                strength=float(grid.strength.ravel()[group[i]]),
                                goal_connected=None if connected is None else bool(connected[group[i]])))
            break
    info["entries"] = sorted(entries, key=lambda item: item["distance"])[:3]
    if len(entries) > 1:
        info["uncertain"].append("competing entry groups")
        info["status"] = "competing entry evidence"
    elif entries:
        info["status"] = "possible entry"
    else:
        info["status"] = "no entry evidence"
    return info

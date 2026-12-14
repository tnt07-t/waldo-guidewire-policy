"""Inspect wire and vessel geometry using only f6 and its native target coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import torch

from guidewire.data import wire_localization as wire
from guidewire.data.image_filters import torch_ops
from guidewire.data.image_filters.vessel_enhancement import cleaned_vesselness, contrast_vesselness
from guidewire.diagnostics.device_trace import follow_device


GRID_STEP = 3
VESSEL_MIN = 0.20
VESSEL_STRONG = 0.35
SNAP_LIMIT = 12
DIRECTION_WINDOW = 24


@dataclass
class Geometry:
    cleaned: np.ndarray
    ignored: np.ndarray
    wire_mask: np.ndarray
    vessel_response: np.ndarray
    goal_xy: tuple[float, float]
    tip_xy: tuple[int, int] | None
    wire_direction: np.ndarray | None
    route_xy: np.ndarray
    route_direction: np.ndarray | None
    angle_degrees: float | None
    flags: tuple[str, ...]


def _border_inset(point, shape):
    x, y = point
    height, width = shape
    return min(x, y, width - 1 - x, height - 1 - y)


def _unit(vector):
    length = np.linalg.norm(vector)
    return vector / length if length > 0 else None


def _angle(first, second):
    return float(np.degrees(np.arccos(np.clip(first @ second, -1.0, 1.0))))


def _wire_geometry(clean, ignore, margin, flags, *, trace=False):
    # The existing thin-piece stage uses one frame here. Its recurrence output is unused.
    # ``trace`` follows the device curve past the chosen piece to its distal end (device_trace).
    stage, = wire.relative_stages([clean], [ignore])
    labels, ranking = wire.rank_pieces(stage["thin"], stage["response"])
    if not ranking:
        flags.append("No thin wire candidate")
        return stage["thin"], None, None
    if len(ranking) > 1 and ranking[1]["score"] >= 0.75 * ranking[0]["score"]:
        flags.append("Competing thin wire candidates")

    selected = labels == ranking[0]["label"]
    ends, *distances = wire.end_distances(selected)
    insets = [_border_inset(point, selected.shape) for point in ends]
    distal = int(np.argmax(insets))
    tip = ends[distal]
    if min(insets) > margin + 12 or abs(insets[0] - insets[1]) < 12:
        flags.append("Wire endpoint order is uncertain")
    x, y = tip
    height, width = ignore.shape
    if ignore[max(0, y - 5):min(height, y + 6), max(0, x - 5):min(width, x + 6)].any():
        flags.append("Tip lies close to a masked region")
    if trace:
        followed = follow_device(clean, ignore, margin, selected, tip)
        if followed.moved:
            flags.append(followed.status)
            if followed.tangent is None:
                flags.append("Wire too short for a tip direction")
            return followed.wire_mask, followed.tip_xy, followed.tangent

    distance = distances[distal]
    near_tip = selected & (distance > 0) & (distance <= DIRECTION_WINDOW)
    if (distance[near_tip] >= 8).any():
        rows, cols = np.nonzero(near_tip)
        direction = _unit(np.asarray(tip) - np.array([cols.mean(), rows.mean()]))
        if direction is not None:
            return selected, tip, direction
    flags.append("Wire too short for a tip direction")
    return selected, tip, None


def _cells(array, combine):
    """``combine`` (a binary ufunc) over the GRID_STEP squares of [H, W] ``array``, short edge squares included."""
    rows = array[::GRID_STEP].copy()
    for offset in range(1, GRID_STEP):
        part = array[offset::GRID_STEP]
        combine(rows[:len(part)], part, out=rows[:len(part)])
    cells = rows[:, ::GRID_STEP].copy()
    for offset in range(1, GRID_STEP):
        part = rows[:, offset::GRID_STEP]
        combine(cells[:, :part.shape[1]], part, out=cells[:, :part.shape[1]])
    return cells


def _route_grid(response, ignore):
    rows = np.arange(0, response.shape[0], GRID_STEP)
    cols = np.arange(0, response.shape[1], GRID_STEP)
    strength = _cells(response, np.maximum)
    blocked = _cells(ignore, np.logical_or)
    center_y = (rows + np.minimum(rows + GRID_STEP - 1, response.shape[0] - 1)) / 2
    center_x = (cols + np.minimum(cols + GRID_STEP - 1, response.shape[1] - 1)) / 2
    xx, yy = np.meshgrid(center_x, center_y)
    return strength, blocked, np.stack((xx, yy), axis=-1)


def _snap(point, nodes, centers):
    eligible = np.flatnonzero(nodes)
    if not len(eligible):
        return None
    distance = np.linalg.norm(centers.reshape(-1, 2)[eligible] - point, axis=1)
    nearest = int(np.argmin(distance))
    return int(eligible[nearest]) if distance[nearest] <= SNAP_LIMIT else None


def _trace(strength, nodes, blocked, centers, source, target, *, bend=0):
    """Shortest supported route, with inverse Frangi response as cost per pixel."""
    height, width = nodes.shape
    ids = np.arange(nodes.size).reshape(nodes.shape)
    starts, stops, costs = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        left, right = max(0, -dx), width - max(0, dx)
        first = np.s_[:height - dy, left:right]
        second = np.s_[dy:, left + dx:right + dx]
        usable = nodes[first] & nodes[second]
        if dy and dx:
            across = np.s_[:height - dy, left + dx:right + dx]
            down = np.s_[dy:, left:right]
            usable &= ~(blocked[across] & blocked[down])
        starts.append(ids[first][usable])
        stops.append(ids[second][usable])
        step = np.linalg.norm(centers[first][usable] - centers[second][usable], axis=1)
        mean_strength = (strength[first][usable] + strength[second][usable]) / 2
        costs.append(step / mean_strength)
    if bend and source != target:
        return _turn_path(centers.reshape(-1, 2), source, target, bend,
                          np.concatenate(starts), np.concatenate(stops), np.concatenate(costs))
    graph = csr_matrix(
        (np.concatenate(costs), (np.concatenate(starts), np.concatenate(stops))),
        shape=(nodes.size, nodes.size),
    )
    distances, previous = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
    if not np.isfinite(distances[target]):
        return None
    path = [target]
    while path[-1] != source:
        path.append(int(previous[path[-1]]))
    return centers.reshape(-1, 2)[path[::-1]]


def _turn_path(points, source, target, bend, starts, stops, costs):
    """A directed edge is a state. Charge bend * (1 - cos(turn)) per transition."""
    tail = np.r_[starts, stops]
    head = np.r_[stops, starts]
    cost = np.tile(costs, 2)
    first = np.flatnonzero(tail == source)
    last = np.flatnonzero(head == target)
    if not len(first) or not len(last):
        return None
    direction = points[head] - points[tail]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    root = len(head)
    # Group outgoing edge IDs by grid cell, then pair with each incoming edge.
    outgoing = csr_matrix((np.arange(root), (tail, head)), shape=(len(points), len(points)))
    next_edges = outgoing[head]
    before = np.repeat(np.arange(root), np.diff(next_edges.indptr))
    after = next_edges.data
    forward = head[after] != tail[before]
    before, after = before[forward], after[forward]
    cosine = np.einsum("ij,ij->i", direction[before], direction[after])
    weights = cost[after] + bend * (1 - cosine)
    graph = csr_matrix((np.r_[weights, cost[first]],
                        (np.r_[before, np.full(len(first), root)], np.r_[after, first])),
                       shape=(root + 1, root + 1))
    distances, previous = dijkstra(graph, indices=root, return_predecessors=True)
    edge = last[np.argmin(distances[last])]
    if not np.isfinite(distances[edge]):
        return None
    path = []
    while edge != root:
        path.append(head[edge])
        edge = previous[edge]
    return points[[source, *path[::-1]]]


def _route_direction(route):
    length = np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))
    if not len(length) or length[-1] < 8:
        return None
    stop = min(int(np.searchsorted(length, DIRECTION_WINDOW)), len(length) - 1) + 1
    return _unit(route[stop] - route[0])


def _find_route(response, ignore, tip, goal, flags, *, bend=0, pool=None):
    """(route, entrance direction) from ``tip`` to ``goal`` along the vessel response; notes go to ``flags``.

    With an executor ``pool`` the route at the stronger threshold, which only
    checks the first one, is traced beside it on a pool thread.
    """
    strength, blocked, centers = _route_grid(response, ignore)
    nodes = ~blocked & (strength >= VESSEL_MIN)
    source = _snap(tip, nodes, centers)
    target = _snap(goal, nodes, centers)
    if source is None:
        flags.append("No vessel response close to the tip")
    if target is None:
        flags.append("No vessel response close to the goal")
    if source is None or target is None:
        return np.empty((0, 2)), None
    strong = ~blocked & (strength >= VESSEL_STRONG)
    strong_source = _snap(tip, strong, centers)
    strong_target = _snap(goal, strong, centers)
    alternative = None
    if strong_source is not None and strong_target is not None:
        def trace_strong():
            return _trace(strength, strong, blocked, centers, strong_source, strong_target, bend=bend)
        alternative = trace_strong if pool is None else pool.submit(trace_strong).result
    route = _trace(strength, nodes, blocked, centers, source, target, bend=bend)
    if route is None:
        flags.append("No connected vessel response between tip and goal")
        return np.empty((0, 2)), None

    direction = _route_direction(route)
    if direction is None:
        flags.append("Route too short for an entrance direction")
        return route, None

    if alternative is not None:
        alternative = alternative()
    if alternative is None:
        flags.append("Route depends on weaker vessel response")
    else:
        alternative_direction = _route_direction(alternative)
        if alternative_direction is None or _angle(direction, alternative_direction) > 35:
            flags.append("Route entrance changes at a stronger vessel threshold")
        else:
            # A changed branch farther from the entrance also deserves review.
            separation, _ = cKDTree(alternative).query(route)
            if (separation > SNAP_LIMIT).mean() > 0.20:
                flags.append("Route changes at a stronger vessel threshold")
    return route, direction


@lru_cache(maxsize=8)
def _fixed_overlays(size_wh):
    """The hand-marked overlay boxes of a native-size frame, grown by the shift pad; empty otherwise."""
    boxes = wire.MANUAL_BOXES.values() if size_wh == wire.NATIVE_SIZE else ()
    fixed = wire.dilate(wire.box_mask((size_wh[1], size_wh[0]), boxes), wire.SHIFT_PAD)
    fixed.setflags(write=False)
    return fixed


def frame_ignore(gray):
    """(ignore, margin) of one gray frame: its edge, the hand-marked overlay boxes and the cursor."""
    margin = min(wire.EDGE_MARGIN, (min(gray.shape) - 1) // 2)
    fixed = _fixed_overlays((gray.shape[1], gray.shape[0]))
    return wire.ignore_mask(gray, static=fixed, margin=margin), margin


def _prepare_frame(frame):
    gray = wire.gray_array(frame)
    ignore, margin = frame_ignore(gray)
    return wire.clean_frame(gray, ignore), ignore, margin


def wire_stage(frame):
    """Return thin heuristic pieces and their contrast scores without computing vessels."""
    clean, ignore, _ = _prepare_frame(frame)
    stage, = wire.relative_stages([clean], [ignore])
    stage["clean"] = clean
    return stage


def wire_candidates(frame):
    stage = wire_stage(frame)
    return stage["thin"], stage["response"]


VESSEL_FILTERS = {"frangi": cleaned_vesselness, "contrast": contrast_vesselness}


def analyze_frame(f6, goal_xy, *, device="cpu", vessels="frangi", trace=False):
    """Return a reviewable geometry estimate with all points in native (x, y) pixels.

    ``vessels`` picks the global-``c`` Frangi port or the local-contrast variant.
    ``trace`` follows the device curve to its distal end before choosing the tip.
    """
    clean, ignore, margin = _prepare_frame(f6)
    height, width = clean.shape
    x, y = map(float, goal_xy)
    if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
        raise ValueError("goal_xy must be inside f6")
    goal = x, y
    with torch.inference_mode(), torch_ops.exact_float32():
        clean_tensor = torch.as_tensor(clean, device=device)[None, None]
        ignore_tensor = torch.as_tensor(ignore, device=device)[None, None]
        response = VESSEL_FILTERS[vessels](clean_tensor, ignore_tensor)[0, 0].cpu().numpy()

    flags = []
    if ignore[round(y), round(x)]:
        flags.append("Goal lies in a masked region")
    mask, tip, wire_direction = _wire_geometry(clean, ignore, margin, flags, trace=trace)
    route, route_direction = np.empty((0, 2)), None
    if tip is not None:
        route, route_direction = _find_route(response, ignore, tip, goal, flags)
        if route_direction is not None:
            distance = np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))
            entrance = np.rint(route[1:][(distance >= 5) & (distance <= DIRECTION_WINDOW)]).astype(int)
            if len(entrance):
                nearby_wire = wire.dilate(mask, GRID_STEP)[entrance[:, 1], entrance[:, 0]]
                if nearby_wire.mean() >= 0.50:
                    flags.append("Route entrance overlaps the wire candidate")
    angle = None
    if wire_direction is not None and route_direction is not None:
        angle = _angle(wire_direction, route_direction)
    return Geometry(clean, ignore, mask, response, goal, tip, wire_direction, route,
                    route_direction, angle, tuple(flags))

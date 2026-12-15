"""Inspect wire and vessel geometry using only f6 and its native target coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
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
# Bounded searches with a uniqueness certificate. False restores the original full searches.
FAST_ROUTE = True
# First Dijkstra limit in straight tip-to-goal costs. A heuristic only; results never depend on it.
FIRST_LIMIT = 3.0
LIMITED_TRIES = 3
# Forward neighbours in ascending flat-id order.
_SLOTS = ((0, 1), (1, -1), (1, 0), (1, 1))
_STEPS = {}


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


def _route_grid(response, ignore):
    if not FAST_ROUTE:
        return _route_grid_reference(response, ignore)
    strength = _block_reduce(np.asarray(response), np.maximum)
    blocked = _block_reduce(np.asarray(ignore, dtype=bool), np.logical_or)
    return strength, blocked, _grid_centers(tuple(np.shape(response)))


def _route_grid_reference(response, ignore):
    rows = np.arange(0, response.shape[0], GRID_STEP)
    cols = np.arange(0, response.shape[1], GRID_STEP)
    strength = np.maximum.reduceat(np.maximum.reduceat(response, rows, axis=0), cols, axis=1)
    blocked = np.logical_or.reduceat(np.logical_or.reduceat(ignore, rows, axis=0), cols, axis=1)
    center_y = (rows + np.minimum(rows + GRID_STEP - 1, response.shape[0] - 1)) / 2
    center_x = (cols + np.minimum(cols + GRID_STEP - 1, response.shape[1] - 1)) / 2
    xx, yy = np.meshgrid(center_x, center_y)
    return strength, blocked, np.stack((xx, yy), axis=-1)


def _block_reduce(values, ufunc):
    """``ufunc.reduceat`` over GRID_STEP rows, then columns, with the same pairing order."""
    for axis in (0, 1):
        view = np.moveaxis(values, axis, 0)
        out = view[::GRID_STEP].copy()
        for offset in range(1, GRID_STEP):
            part = view[offset::GRID_STEP]
            ufunc(out[:len(part)], part, out=out[:len(part)])
        values = np.moveaxis(out, 0, axis)
    return np.ascontiguousarray(values)


@lru_cache(maxsize=8)
def _grid_centers(shape):
    rows = np.arange(0, shape[0], GRID_STEP)
    cols = np.arange(0, shape[1], GRID_STEP)
    center_y = (rows + np.minimum(rows + GRID_STEP - 1, shape[0] - 1)) / 2
    center_x = (cols + np.minimum(cols + GRID_STEP - 1, shape[1] - 1)) / 2
    xx, yy = np.meshgrid(center_x, center_y)
    centers = np.stack((xx, yy), axis=-1)
    centers.flags.writeable = False
    return centers


def _snap(point, nodes, centers):
    if not FAST_ROUTE:
        return _snap_reference(point, nodes, centers)
    # Every cell within SNAP_LIMIT lies in this window, kept in flat-id order, so argmin
    # sees the same nearest cells in the same order as the full search.
    reach = SNAP_LIMIT + GRID_STEP
    x, y = point
    ys, xs = centers[:, 0, 1], centers[0, :, 0]
    top, bottom = np.searchsorted(ys, y - reach), np.searchsorted(ys, y + reach, side="right")
    left, right = np.searchsorted(xs, x - reach), np.searchsorted(xs, x + reach, side="right")
    window = np.flatnonzero(nodes[top:bottom, left:right])
    if not len(window):
        return None
    span = right - left
    eligible = (top + window // span) * nodes.shape[1] + left + window % span
    distance = np.linalg.norm(centers.reshape(-1, 2)[eligible] - point, axis=1)
    nearest = int(np.argmin(distance))
    return int(eligible[nearest]) if distance[nearest] <= SNAP_LIMIT else None


def _snap_reference(point, nodes, centers):
    eligible = np.flatnonzero(nodes)
    if not len(eligible):
        return None
    distance = np.linalg.norm(centers.reshape(-1, 2)[eligible] - point, axis=1)
    nearest = int(np.argmin(distance))
    return int(eligible[nearest]) if distance[nearest] <= SNAP_LIMIT else None


def _route_edges(strength, nodes, blocked, centers):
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
    return np.concatenate(starts), np.concatenate(stops), np.concatenate(costs)


def _route_graph(size, starts, stops, costs):
    return csr_matrix((costs, (starts, stops)), shape=(size, size))


def _path_ids(previous, source, target):
    path = [target]
    while path[-1] != source:
        path.append(int(previous[path[-1]]))
    return path[::-1]


@lru_cache(maxsize=8)
def _topology(shape):
    """Neighbour slices, flat offsets and neighbour ids for the forward slots of one grid."""
    height, width = shape
    pairs = []
    for dy, dx in _SLOTS:
        left, right = max(0, -dx), width - max(0, dx)
        pairs.append((np.s_[:height - dy, left:right], np.s_[dy:, left + dx:right + dx],
                      np.s_[:height - dy, left + dx:right + dx], np.s_[dy:, left:right]))
    offsets = np.array([dy * width + dx for dy, dx in _SLOTS], dtype=np.int32)
    ids = np.arange(height * width, dtype=np.int32)[:, None] + offsets
    ids.flags.writeable = False
    return pairs, offsets, ids


def _grid_steps(centers):
    """Forward step lengths as ``_route_edges`` computes them, reused while ``centers`` repeat."""
    cached = _STEPS.get(centers.shape)
    if cached is not None and (cached[0] is centers or np.array_equal(cached[0], centers)):
        return cached[1]
    pairs = _topology(centers.shape[:2])[0]
    steps = [np.linalg.norm(centers[first] - centers[second], axis=-1)
             for first, second, _, _ in pairs]
    _STEPS[centers.shape] = (centers.copy() if centers.flags.writeable else centers, steps)
    return steps


class _RouteWeights:
    """Edge costs of one strength grid, shared by the support and strong-support graphs.

    Each cost uses the same elementwise expression and dtypes as ``_route_edges``, evaluated
    on whole slices instead of gathered edges, so every edge weight is bitwise identical.
    """

    def __init__(self, strength, blocked, centers):
        self.strength = strength
        self.points = centers.reshape(-1, 2)
        self.pairs, self.offsets, self.ids = _topology(blocked.shape)
        height, width = blocked.shape
        self.costs = np.full((height, width, len(_SLOTS)), np.inf)
        self.open = np.zeros((height, width, len(_SLOTS)), dtype=bool)
        steps = _grid_steps(centers)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for slot, ((dy, dx), (first, second, across, down)) in enumerate(zip(_SLOTS, self.pairs)):
                mean_strength = (strength[first] + strength[second]) / 2
                self.costs[first + (slot,)] = steps[slot] / mean_strength
                self.open[first + (slot,)] = ~(blocked[across] & blocked[down]) if dy and dx else True

    def graph(self, nodes):
        """The ``_route_graph`` CSR for ``nodes``, assembled directly in sorted row order."""
        usable = self.open.copy()
        for slot, (first, second, _, _) in enumerate(self.pairs):
            usable[first + (slot,)] &= nodes[first] & nodes[second]
        usable = usable.reshape(-1, len(_SLOTS))
        size = len(usable)
        indptr = np.zeros(size + 1, dtype=np.int32)
        indptr[1:] = np.cumsum(usable.sum(axis=1))
        costs = self.costs.reshape(-1, len(_SLOTS))
        graph = csr_matrix((costs[usable], self.ids[usable], indptr), shape=(size, size))
        return graph, usable

    def search(self, nodes, source, target):
        """``(ids, True)``, ``(None, True)`` when unreachable, or ``(None, False)`` on a tie.

        Float Dijkstra distances are order independent: d(v) is the minimum over all paths
        of the left-to-right float sum, because ``fl(a + w)`` is monotone in ``a``. A search
        bounded by ``limit`` reports exactly these values for every node it reaches. Any
        Dijkstra run, including SciPy's full search, can only set predecessor u for v when
        ``fl(d(u) + w(u, v)) == d(v)``. When each path cell has exactly one such neighbour,
        every run must return this path, whatever its heap order or tie-breaking.
        """
        graph, usable = self.graph(nodes)
        gap = float(np.linalg.norm(self.points[target] - self.points[source]))
        ends = max(float(self.strength.flat[source]), float(self.strength.flat[target]))
        limit = FIRST_LIMIT * (gap + GRID_STEP) / ends
        for attempt in range(LIMITED_TRIES + 1):
            bounded = attempt < LIMITED_TRIES and np.isfinite(limit)
            distances, previous = dijkstra(graph, directed=False, indices=source,
                                           return_predecessors=True,
                                           limit=limit if bounded else np.inf)
            if np.isfinite(distances[target]):
                ids = _path_ids(previous, source, target)
                return (ids, True) if self._unique(usable, distances, ids) else (None, False)
            if not bounded:
                return None, True
            if attempt == 0:
                _, labels = connected_components(graph, directed=False)
                if labels[source] != labels[target]:
                    return None, True
            limit *= 2
        return None, True

    def _unique(self, usable, distances, ids):
        cells = np.asarray(ids[1:], dtype=np.int64)
        if not len(cells):
            return True
        costs = self.costs.reshape(-1, len(_SLOTS))
        reached = distances[cells]
        parents = np.zeros(len(cells), dtype=np.int64)
        with np.errstate(invalid="ignore", over="ignore"):
            for slot, offset in enumerate(self.offsets):
                # Edge stored on this cell's row, towards cell + offset.
                ok = usable[cells, slot]
                other = np.where(ok, cells + offset, cells)
                parents += ok & (distances[other] + costs[cells, slot] == reached)
                # Edge stored on the row of cell - offset.
                other = cells - offset
                inside = other >= 0
                other = np.where(inside, other, 0)
                ok = inside & usable[other, slot]
                parents += ok & (distances[other] + costs[other, slot] == reached)
        return bool((parents == 1).all())


def _trace(strength, nodes, blocked, centers, source, target, *, bend=0, weights=None):
    """Shortest supported route, with inverse Frangi response as cost per pixel."""
    return _traced(strength, nodes, blocked, centers, source, target, bend=bend,
                   weights=weights)[0]


def _traced(strength, nodes, blocked, centers, source, target, *, bend=0, weights=None):
    """``(route, ids)`` where ``ids`` is set only when the path is certified unique."""
    if bend and source != target:
        edges = _route_edges(strength, nodes, blocked, centers)
        return _turn_path(centers.reshape(-1, 2), source, target, bend, *edges), None
    if FAST_ROUTE:
        if weights is None:
            weights = _RouteWeights(strength, blocked, centers)
        ids, certain = weights.search(nodes, source, target)
        if certain:
            return (None, None) if ids is None else (centers.reshape(-1, 2)[ids], ids)
    return _trace_reference(strength, nodes, blocked, centers, source, target), None


def _trace_reference(strength, nodes, blocked, centers, source, target):
    edges = _route_edges(strength, nodes, blocked, centers)
    points = centers.reshape(-1, 2)
    graph = _route_graph(nodes.size, *edges)
    distances, previous = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
    if not np.isfinite(distances[target]):
        return None
    return points[_path_ids(previous, source, target)]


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


def _find_route(response, ignore, tip, goal, flags, *, bend=0):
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
    weights = _RouteWeights(strength, blocked, centers) if FAST_ROUTE and not bend else None
    route, known = _traced(strength, nodes, blocked, centers, source, target, bend=bend,
                           weights=weights)
    if route is None:
        flags.append("No connected vessel response between tip and goal")
        return np.empty((0, 2)), None

    direction = _route_direction(route)
    if direction is None:
        flags.append("Route too short for an entrance direction")
        return route, None

    _threshold_warnings(strength, blocked, centers, tip, goal, route, direction, flags,
                        bend=bend, weights=weights, known=known)
    return route, direction


def _threshold_warnings(strength, blocked, centers, tip, goal, route, direction, flags,
                        *, bend=0, weights=None, known=None):
    """``known`` holds certified support-graph route ids; see ``_RouteWeights.search``."""
    strong = ~blocked & (strength >= VESSEL_STRONG)
    strong_source = _snap(tip, strong, centers)
    strong_target = _snap(goal, strong, centers)
    alternative = None
    if strong_source is not None and strong_target is not None:
        # The strong graph keeps a subset of cells with the same edge costs, so its float
        # distances are never smaller. If the certified route uses only strong cells and the
        # same ends, its distances are unchanged, and each strong-graph predecessor candidate
        # is also a support-graph candidate. The unique candidates force the same path.
        if (not bend and known is not None and known[0] == strong_source
                and known[-1] == strong_target and strong.ravel()[known].all()):
            alternative = route
        else:
            alternative = _trace(strength, strong, blocked, centers, strong_source, strong_target,
                                 bend=bend, weights=weights)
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


def _prepare_frame(frame):
    gray = wire.gray_array(frame)
    margin = min(wire.EDGE_MARGIN, (min(gray.shape) - 1) // 2)
    boxes = wire.MANUAL_BOXES.values() if frame.size == wire.NATIVE_SIZE else ()
    fixed = wire.dilate(wire.box_mask(gray.shape, boxes), wire.SHIFT_PAD)
    ignore = wire.ignore_mask(gray, static=fixed, margin=margin)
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

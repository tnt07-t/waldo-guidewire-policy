"""Shortest paths on 8-connected grids, computed on the device of the edge costs.

This replaces scipy's Dijkstra for the geometry features (the along-vessel
fields of ``guidewire.geometry.fields``) and the single-frame vessel route
(``guidewire.diagnostics.single_frame_geometry``), so those searches run on
the GPU beside the filters that feed them, for many sources at once.

An edge joins a cell to its neighbour one ``STEPS`` step away; ``weights[k]``
holds, at each cell, the cost of the edge that leaves it along ``STEPS[k]``,
or inf where there is no such edge. Edges are undirected. A search runs in
rounds; every round scans each line of the grid (rows, columns and both
diagonals) in both senses, and a scan carries a distance along the whole line
at once: along a run of edges, ``d[j] = min over i <= j of d[i] + (P[j] - P[i])``
with ``P`` the running sum of the edge costs, which is one cumulative minimum.
Missing edges split a line into runs. Rounds repeat until none shortens a
distance, so the count of rounds follows how often a shortest path turns,
not its length in cells.

The distances are those of Dijkstra up to float rounding: a scan adds the
edge costs of a path in another order. A distance only counts as shorter
when it improves by more than ``TOLERANCE``, which keeps rounding from
looping; tests/test_grid_paths.py compares the results with scipy.
"""

from functools import lru_cache

import numpy as np
import torch


# Edge directions (dy, dx): right, down, down-right, down-left.
STEPS = ((0, 1), (1, 0), (1, 1), (1, -1))
# A new distance must undercut the old one by this much (absolute, relative) to replace it.
TOLERANCE = (1e-7, 1e-9)


@lru_cache(maxsize=32)
def _lines(height, width, step, device):
    """(cells [L, M], valid [L, M]) of the grid lines along ``step``, in step order.

    ``cells`` holds flat cell ids, line by line; lines shorter than ``M`` are
    padded at their end with invalid entries (cell 0).
    """
    dy, dx = step
    if step == (0, 1):
        rows, cols = np.mgrid[0:height, 0:width]
    elif step == (1, 0):
        cols, rows = np.mgrid[0:width, 0:height]
    else:
        length = min(height, width)
        offsets = np.arange(height + width - 1)[:, None]
        t = np.arange(length)[None]
        if step == (1, 1):
            # Line k holds the cells with row - col == k - (width - 1).
            rows = np.maximum(offsets - (width - 1), 0) + t
            cols = np.maximum((width - 1) - offsets, 0) + t
        else:
            # Line k holds the cells with row + col == k.
            rows = np.maximum(offsets - (width - 1), 0) + t
            cols = np.minimum(offsets, width - 1) - t
    valid = (rows < height) & (cols >= 0) & (cols < width)
    cells = np.where(valid, rows * width + cols, 0)
    return (torch.from_numpy(cells).to(device), torch.from_numpy(valid).to(device))


def _families(height, width, device):
    return [_lines(height, width, step, str(device)) for step in STEPS]


def _scan(values, weights):
    """Forward min-plus scan of lines ``values`` [S, L, M] over edge costs ``weights`` [L, M - 1]."""
    lines, length = weights.shape[0], weights.shape[1] + 1
    blocked = torch.isinf(weights)
    steps = torch.where(blocked, torch.zeros_like(weights), weights)
    prefix = torch.cat((weights.new_zeros(lines, 1), steps.cumsum(-1)), -1)
    begins = torch.cat((torch.ones(lines, 1, dtype=torch.bool, device=weights.device), blocked), -1)
    position = torch.arange(length, device=weights.device).expand(lines, length)
    start = torch.where(begins, position, torch.zeros_like(position)).cummax(-1).values
    # Cost from the start of each cell's run, so the numbers stay small.
    local = prefix - prefix.gather(-1, start)
    run = begins.cumsum(-1)
    # An earlier run is lifted at least ``span`` above a later one, so within a run its own cells
    # win. A run whose cells are all still unreached takes the minimum of an earlier run, which
    # then sits more than half a ``span`` above it and is dropped.
    finite = torch.isfinite(values)
    span = 4.0 * (torch.where(finite, values, torch.zeros_like(values)).abs().amax() + local.amax()) + 1.0
    lift = (run.amax() - run).to(values.dtype) * span
    best = (values - local + lift).cummin(-1).values - lift
    return torch.where(best < span / 2, best + local, torch.full_like(best, float("inf")))


def _relax(distance, family, weight):
    """Scans of ``distance`` [S, N] along one family's lines in both senses; whether a distance shrank.

    ``weight`` [H, W] holds the cost of the edge leaving each cell along the family's step.
    """
    cells, valid = family
    inf = torch.tensor(float("inf"), dtype=distance.dtype, device=distance.device)
    values = torch.where(valid, distance[:, cells], inf)
    edges = torch.where(valid[:, :-1] & valid[:, 1:], weight.reshape(-1)[cells[:, :-1]], inf)
    changed = torch.zeros((), dtype=torch.bool, device=distance.device)
    for backward in (False, True):
        if backward:
            values, edges = values.flip(-1), edges.flip(-1)
        candidate = _scan(values, edges)
        finite = torch.isfinite(values)
        bar = torch.where(finite, values - (TOLERANCE[0] + TOLERANCE[1] * values.where(finite, inf.new_zeros(()))),
                          inf)
        shorter = candidate < bar
        values = torch.where(shorter, candidate, values)
        changed = changed | shorter.any()
        if backward:
            values, edges = values.flip(-1), edges.flip(-1)
    distance[:, cells[valid]] = values[:, valid]
    return changed


def _float64(tensor):
    """``tensor`` as float64 on its device; MPS has no float64, so its searches run on the CPU."""
    tensor = torch.as_tensor(tensor)
    if tensor.device.type == "mps":
        tensor = tensor.cpu()
    return tensor.to(torch.float64)


def shortest_distances(weights, sources, *, max_rounds=None):
    """[S, H, W] float64 shortest distances from each flat source cell; inf where unreachable.

    ``weights`` are the four [H, W] edge-cost maps of ``STEPS`` (float64, inf
    for no edge). ``sources`` holds one flat cell id per search.
    """
    weights = [_float64(weight) for weight in weights]
    if len(weights) != len(STEPS) or any(weight.shape != weights[0].shape for weight in weights):
        raise ValueError("Expected one [H, W] edge-cost map per STEPS entry")
    height, width = weights[0].shape
    device = weights[0].device
    sources = torch.as_tensor(np.asarray(sources, dtype=np.int64).reshape(-1), device=device)
    distance = torch.full((len(sources), height * width), float("inf"), dtype=torch.float64, device=device)
    distance[torch.arange(len(sources), device=device), sources] = 0.0
    families = _families(height, width, device)
    limit = max_rounds or height * width
    for _ in range(limit):
        changed = torch.zeros((), dtype=torch.bool, device=device)
        for family, weight in zip(families, weights):
            changed = changed | _relax(distance, family, weight)
        if not bool(changed):
            break
    else:
        raise RuntimeError("Shortest paths did not settle")
    return distance.view(len(sources), height, width)


def _shift(x, dy, dx, fill):
    """``y[r, c] = x[r - dy, c - dx]``, ``fill`` where that is outside the grid."""
    height, width = x.shape
    out = torch.full_like(x, fill)
    out[max(dy, 0):height + min(dy, 0), max(dx, 0):width + min(dx, 0)] = \
        x[max(-dy, 0):height + min(-dy, 0), max(-dx, 0):width + min(-dx, 0)]
    return out


# Per neighbour of a cell: the offset to it and the STEPS entry of the edge between them.
NEIGHBOURS = tuple((sign * dy, sign * dx, k) for k, (dy, dx) in enumerate(STEPS) for sign in (-1, 1))


def predecessors(distance, weights):
    """int8 [H, W] index into ``NEIGHBOURS`` of each cell's predecessor on a shortest path.

    ``distance`` is one source's [H, W] field. The neighbour chosen is the
    one whose distance plus the edge cost is least; -1 at the source and at
    unreachable cells.
    """
    weights = [_float64(weight).to(distance.device) for weight in weights]
    inf = float("inf")
    candidates = []
    for oy, ox, k in NEIGHBOURS:
        if (oy, ox) == STEPS[k]:
            # The neighbour lies one step ahead: the edge leaves this cell.
            candidates.append(_shift(distance, -oy, -ox, inf) + weights[k])
        else:
            # The neighbour lies one step behind: the edge leaves the neighbour.
            candidates.append(_shift(distance + weights[k], -oy, -ox, inf))
    best, index = torch.stack(candidates).min(0)
    none = (distance == 0) | ~torch.isfinite(distance) | ~torch.isfinite(best)
    return torch.where(none, torch.full_like(index, -1), index).to(torch.int8)


def trace_path(previous, source, target):
    """Flat cell ids from ``source`` to ``target`` along ``predecessors`` (numpy int8 [H, W]); None if cut off."""
    height, width = previous.shape
    row, col = divmod(int(target), width)
    path = [int(target)]
    for _ in range(height * width):
        if path[-1] == int(source):
            return path[::-1]
        step = int(previous[row, col])
        if step < 0:
            return None
        oy, ox, _ = NEIGHBOURS[step]
        row, col = row + oy, col + ox
        path.append(row * width + col)
    raise RuntimeError("Predecessors form a loop")

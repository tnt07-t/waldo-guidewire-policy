"""Dense wire and vessel geometry on the DINOv2 patch grid; no dataset access.

Maps are computed at native resolution and pooled onto the patch grid that
``DINOv2Preprocessor`` produces (proportional fit into a 518 square with
centered padding, 14 px patches), so patch ``p`` here is DINOv2 token ``p``.
Along-vessel distances are shortest paths on a downsampled grid whose step
cost falls where vesselness is high; no binary vessel mask or graph is needed.
A roadmap on a CUDA device is searched there (``guidewire.geometry.grid_paths``,
equal to Dijkstra up to float rounding); otherwise scipy's Dijkstra runs on
the host, bit for bit as ``grid_graph`` defines it.
"""

import functools
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
import torch.nn.functional as F

from guidewire.data.image_filters.torch_ops import correlate, gaussian_kernel
from guidewire.geometry import grid_paths


INPUT_SIZE = 518
PATCH = 14
GRID = INPUT_SIZE // PATCH
# Step cost is (1 + COST_FLOOR) / (vesselness + COST_FLOOR): 1 on a vessel, 21 off it.
COST_FLOOR = 0.05
GRADIENT_SIGMA = 1.0


def fit_geometry(size_wh, input_size=INPUT_SIZE):
    """(scale_x, scale_y, left, top) of ``preprocessing.fit_square`` for a native size."""
    width, height = size_wh
    scale = input_size / max(width, height)
    resized_w, resized_h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (input_size - resized_w) // 2, (input_size - resized_h) // 2
    return resized_w / width, resized_h / height, left, top


def patch_index(size_wh, input_size=INPUT_SIZE, patch=PATCH):
    """Long [H, W]: the row-major patch that each native pixel center falls in."""
    width, height = size_wh
    scale_x, scale_y, left, top = fit_geometry(size_wh, input_size)
    grid = input_size // patch
    cols = ((torch.arange(width, dtype=torch.float64) + 0.5) * scale_x + left) // patch
    rows = ((torch.arange(height, dtype=torch.float64) + 0.5) * scale_y + top) // patch
    cols, rows = cols.long().clamp(0, grid - 1), rows.long().clamp(0, grid - 1)
    return rows[:, None] * grid + cols[None, :]


def patch_centers(size_wh, input_size=INPUT_SIZE, patch=PATCH):
    """Float [grid * grid, 2]: native (x, y) of each patch center, clipped into the frame."""
    width, height = size_wh
    scale_x, scale_y, left, top = fit_geometry(size_wh, input_size)
    grid = input_size // patch
    middle = (torch.arange(grid, dtype=torch.float64) + 0.5) * patch
    xs = ((middle - left) / scale_x).clamp(0, width - 1)
    ys = ((middle - top) / scale_y).clamp(0, height - 1)
    return torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1).reshape(-1, 2).float()


def pool_mean(maps, index, cells):
    """[C, H, W] maps -> [C, cells] means per patch; patches with no pixels get 0."""
    flat, where = maps.reshape(len(maps), -1), index.reshape(-1).to(maps.device)
    sums = torch.zeros(len(maps), cells, dtype=maps.dtype, device=maps.device).index_add_(1, where, flat)
    counts = torch.bincount(where, minlength=cells).to(maps.dtype)
    return sums / counts.clamp_min(1)


def pool_max(maps, index, cells):
    """[C, H, W] non-negative maps -> [C, cells] maxima per patch."""
    flat, where = maps.reshape(len(maps), -1), index.reshape(-1).to(maps.device)
    out = torch.zeros(len(maps), cells, dtype=maps.dtype, device=maps.device)
    return out.scatter_reduce_(1, where.expand(len(maps), -1), flat, "amax", include_self=True)


def structure_tensor(maps, sigma=GRADIENT_SIGMA):
    """[N, H, W] maps -> [3, N, H, W] gradient products (gx², gy², gx·gy), unsmoothed."""
    smooth, first = gaussian_kernel(sigma, 0), gaussian_kernel(sigma, 1)
    # Channel 0 differentiates along rows (y) then smooths columns; channel 1 the reverse.
    rows = correlate(maps[:, None].float(), [first, smooth], 2)
    gy, gx = correlate(rows, [smooth, first], 3).unbind(1)
    return torch.stack((gx * gx, gy * gy, gx * gy))


def line_orientation(tensor_sums, eps=1e-8):
    """[3, ...] summed (Jxx, Jyy, Jxy) -> [2, ...] (cos 2θ, sin 2θ) of the line, times coherence.

    θ is measured from +x toward +y (image rows grow downward). The gradient of
    a line is perpendicular to it, so the gradient double angle is negated.
    A straight line has coherence 1; isotropic texture or no structure has 0.
    """
    jxx, jyy, jxy = tensor_sums
    trace = jxx + jyy
    return torch.stack((-(jxx - jyy), -2 * jxy)) / (trace + eps)


def coarse_cost_tensor(roadmap, factor, floor=COST_FLOOR):
    """Native [H, W] vesselness (0-1) -> float64 cost at 1/``factor`` resolution, on the roadmap's device."""
    pooled = F.avg_pool2d(torch.as_tensor(roadmap, dtype=torch.float32)[None, None],
                          factor, ceil_mode=True)[0, 0]
    cost = (1 + floor) / (pooled.clamp(0, 1) + floor)
    # MPS has no float64; its searches run on the CPU.
    return (cost.cpu() if cost.device.type == "mps" else cost).double()


def coarse_cost(roadmap, factor, floor=COST_FLOOR):
    """Native [H, W] vesselness (0-1) -> numpy cost at 1/``factor`` resolution."""
    return coarse_cost_tensor(roadmap, factor, floor).cpu().numpy()


def step_weights(cost, step):
    """The ``grid_paths`` edge costs of ``grid_graph``: per ``grid_paths.STEPS`` entry, an [h, w] map.

    An edge costs its length times the mean of its end costs, as in
    ``grid_weights``; edges that would leave the grid cost inf.
    """
    height, width = cost.shape
    maps = []
    for dy, dx in grid_paths.STEPS:
        weight = torch.full_like(cost, float("inf"))
        a, b = _grid_ends(height, width, dy, dx)
        weight[a] = math.hypot(dy, dx) * step * (cost[a] + cost[b]) / 2
        maps.append(weight)
    return maps


GRID_STEPS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _grid_ends(height, width, dy, dx):
    """Index pairs (a, b) of the [height, width] cells joined by one ``GRID_STEPS`` step."""
    rows = slice(0, height - dy)
    return (rows, slice(max(0, -dx), width - max(0, dx))), (slice(dy, None), slice(max(0, dx), width + min(0, dx)))


def grid_weights(cost, step):
    """Cost of every grid edge, step by step in ``GRID_STEPS`` order: its length times the mean of its end costs."""
    height, width = cost.shape
    weights = []
    for dy, dx in GRID_STEPS:
        a, b = _grid_ends(height, width, dy, dx)
        weights.append((math.hypot(dy, dx) * step * (cost[a] + cost[b]) / 2).ravel())
    return np.concatenate(weights)


def _grid_pairs(height, width):
    """(sources, targets): the end cells of every grid edge, in ``grid_weights`` order."""
    ids = np.arange(height * width).reshape(height, width)
    ends = [_grid_ends(height, width, dy, dx) for dy, dx in GRID_STEPS]
    return (np.concatenate([ids[a].ravel() for a, _ in ends]),
            np.concatenate([ids[b].ravel() for _, b in ends]))


def grid_graph(cost, step):
    """Undirected 8-connected grid; an edge costs its length times the mean of its end costs."""
    return csr_matrix((grid_weights(cost, step), _grid_pairs(*cost.shape)), shape=(cost.size, cost.size))


@functools.lru_cache(maxsize=16)
def grid_topology(shape):
    """Cached structure of ``grid_graph`` stored in both directions, for one coarse shape.

    Returns CSR ``indptr`` and ``indices`` (int32, sorted within rows), the
    ``grid_graph`` edge behind each stored entry, and the endpoints and
    diagonal flag (0 or 1) of every ``grid_graph`` edge, in its order.
    """
    height, width = shape
    ids = np.arange(height * width).reshape(height, width)
    sources, targets, diagonal = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a_cols = slice(max(0, -dx), width - max(0, dx))
        b_cols = slice(max(0, dx), width + min(0, dx))
        a, b = ids[0:height - dy, a_cols].ravel(), ids[dy:, b_cols].ravel()
        sources.append(a)
        targets.append(b)
        diagonal.append(np.full(len(a), int(dy != 0 and dx != 0), dtype=np.intp))
    sources, targets, diagonal = map(np.concatenate, (sources, targets, diagonal))
    edge = np.arange(len(sources))
    rows, cols = np.concatenate((sources, targets)), np.concatenate((targets, sources))
    order = np.lexsort((cols, rows))
    indptr = np.zeros(height * width + 1, dtype=np.int32)
    np.cumsum(np.bincount(rows, minlength=height * width), out=indptr[1:])
    return (indptr, cols[order].astype(np.int32), np.concatenate((edge, edge))[order],
            sources, targets, diagonal)


def symmetric_grid_graph(cost, step):
    """``grid_graph`` with each edge stored both ways, built on a cached topology.

    Every weight is computed by the same float64 expression as in
    ``grid_graph``, so a directed search of this graph equals an undirected
    search of that one.
    """
    indptr, indices, entry_edge, sources, targets, diagonal = grid_topology(cost.shape)
    flat = np.asarray(cost).reshape(-1)
    length = np.array([math.hypot(0, 1) * step, math.hypot(1, 1) * step])[diagonal]
    weights = length * (flat[sources] + flat[targets]) / 2
    count = flat.size
    return csr_matrix((weights[entry_edge], indices, indptr), shape=(count, count))


def coarse_node(points_xy, factor, shape):
    """Native (x, y) points -> node ids on the 1/``factor`` grid of ``shape``."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    cols = np.clip((points[:, 0] // factor).astype(np.int64), 0, shape[1] - 1)
    rows = np.clip((points[:, 1] // factor).astype(np.int64), 0, shape[0] - 1)
    return rows * shape[1] + cols


def along_vessel(roadmap, sources_xy, factor, *, exact=False):
    """[S, h, w] along-vessel distance, in native pixels, from each source on the 1/``factor`` grid.

    A roadmap on a CUDA device is searched there, all sources together. On
    the host, ``exact`` builds the original upper-triangle graph per call;
    both host graphs give the same distances.
    """
    if torch.is_tensor(roadmap) and roadmap.device.type == "cuda" and not exact:
        return along_vessel_tensor(roadmap, sources_xy, factor).cpu().numpy()
    cost = coarse_cost(roadmap, factor)
    nodes = coarse_node(sources_xy, factor, cost.shape)
    return search_field(cost, nodes, factor, exact=exact).reshape(len(nodes), *cost.shape)


def search_field(cost, nodes, factor, *, limit=np.inf, exact=False):
    """[S, h * w] Dijkstra distances from ``nodes``; nodes farther than ``limit`` are inf.

    All step weights are positive, and rounding ``d + w`` is monotone in ``d``,
    so every exact single-source search returns, for each node, the minimum
    over paths of the path cost summed edge by edge from the source. That
    value does not depend on the visiting order or on how each undirected edge
    is stored, so the cached symmetric graph reproduces ``grid_graph``
    bit for bit. Within ``limit`` the same argument holds, since every prefix
    of a shortest path is no longer than the path. A non-finite cost voids
    that argument, so it takes the original graph.
    """
    nodes = np.asarray(nodes, dtype=np.int64).reshape(-1)
    if exact or not np.isfinite(cost).all():
        return dijkstra(grid_graph(cost, factor), directed=False, indices=nodes, limit=limit)
    return dijkstra(symmetric_grid_graph(cost, factor), directed=True, indices=nodes, limit=limit)


class GoalField:
    """Along-vessel distances from one source, searched only as far as the queries need.

    ``nearest`` gives the distance to the closest node of each set, exactly as
    the minimum over a full field would; ``full`` gives the whole field.
    """

    # The first bounded search reaches SLACK times the farthest straight-line
    # distance plus MARGIN coarse steps; each retry widens it by GROWTH.
    SLACK, MARGIN, GROWTH, ATTEMPTS = 2.0, 16, 4.0, 3

    def __init__(self, cost, source_xy, factor, *, exact=False):
        self.cost, self.factor, self.exact = cost, factor, exact
        self.shape = cost.shape
        self.node = int(coarse_node(source_xy, factor, cost.shape)[0])
        self.field, self.limit = None, -np.inf

    @classmethod
    def from_field(cls, field, factor):
        """Wrap an already computed full [h, w] field."""
        search = cls.__new__(cls)
        search.cost, search.factor, search.exact = None, factor, False
        search.shape, search.node = field.shape, None
        search.field, search.limit = np.asarray(field).reshape(-1), np.inf
        return search

    def _search(self, limit):
        self.field = search_field(self.cost, [self.node], self.factor, limit=limit, exact=self.exact)[0]
        self.limit = limit

    def full(self):
        """[h, w] distances from the source to every node."""
        if self.limit != np.inf:
            self._search(np.inf)
        return self.field.reshape(self.shape)

    def nearest(self, node_sets):
        """float64 [S]: distance to the closest node of each set; nan for an empty set."""
        node_sets = [np.asarray(nodes, dtype=np.int64).reshape(-1) for nodes in node_sets]
        wanted = [nodes for nodes in node_sets if len(nodes)]
        if wanted and not self._reaches(wanted):
            # A bounded search is exact for every node within the limit, and the
            # closest node of a set is within it once any node of the set is.
            limit = self._first_limit(wanted) if np.isfinite(self.cost).all() else np.inf
            for _ in range(self.ATTEMPTS):
                if limit > self.limit:
                    self._search(limit)
                if self._reaches(wanted):
                    break
                limit *= self.GROWTH
            else:
                self._search(np.inf)
        return np.array([self.field[nodes].min() if len(nodes) else np.nan for nodes in node_sets],
                        dtype=np.float64)

    def _reaches(self, node_sets):
        if self.field is None:
            return False
        if self.limit == np.inf:
            return True
        return all(np.isfinite(self.field[nodes]).any() for nodes in node_sets)

    def _first_limit(self, node_sets):
        # Every step costs at least its length, so no set is closer than this.
        width = self.shape[1]
        row, col = divmod(self.node, width)
        farthest = max(float(np.hypot(nodes // width - row, nodes % width - col).min())
                       for nodes in node_sets)
        return (self.SLACK * farthest + self.MARGIN) * self.factor
def along_vessel_tensor(roadmap, sources_xy, factor):
    """[S, h, w] float64 along-vessel distance, in native pixels, on the roadmap's device.

    One search per source on the 1/``factor`` grid, all of them together.
    """
    cost = coarse_cost_tensor(roadmap, factor)
    nodes = coarse_node(sources_xy, factor, tuple(cost.shape))
    return grid_paths.shortest_distances(step_weights(cost, factor), nodes)



def sample_coarse(field, points_xy, factor):
    """Values of a [h, w] coarse field at native (x, y) points."""
    return field.reshape(-1)[coarse_node(points_xy, factor, field.shape)]


def log_distance(pixels):
    """Compress native-pixel distances to a model-friendly scale."""
    return np.log1p(np.asarray(pixels, dtype=np.float64) / 100.0)

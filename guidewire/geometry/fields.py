"""Dense wire and vessel geometry on the DINOv2 patch grid; no dataset access.

Maps are computed at native resolution and pooled onto the patch grid that
``DINOv2Preprocessor`` produces (proportional fit into a 518 square with
centered padding, 14 px patches), so patch ``p`` here is DINOv2 token ``p``.
Along-vessel distances are shortest paths on a downsampled grid whose step
cost falls where vesselness is high; no binary vessel mask or graph is needed.
They run on the roadmap's device (``guidewire.geometry.grid_paths``);
``grid_graph`` keeps the same graph for scipy, as the tests' reference.
"""

import math

import numpy as np
from scipy.sparse import csr_matrix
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


def coarse_node(points_xy, factor, shape):
    """Native (x, y) points -> node ids on the 1/``factor`` grid of ``shape``."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    cols = np.clip((points[:, 0] // factor).astype(np.int64), 0, shape[1] - 1)
    rows = np.clip((points[:, 1] // factor).astype(np.int64), 0, shape[0] - 1)
    return rows * shape[1] + cols


def along_vessel_tensor(roadmap, sources_xy, factor):
    """[S, h, w] float64 along-vessel distance, in native pixels, on the roadmap's device.

    One search per source on the 1/``factor`` grid, all of them together.
    """
    cost = coarse_cost_tensor(roadmap, factor)
    nodes = coarse_node(sources_xy, factor, tuple(cost.shape))
    return grid_paths.shortest_distances(step_weights(cost, factor), nodes)


def along_vessel(roadmap, sources_xy, factor):
    """[S, h, w] along-vessel distance, in native pixels, from each source on the 1/``factor`` grid."""
    return along_vessel_tensor(roadmap, sources_xy, factor).cpu().numpy()


def sample_coarse(field, points_xy, factor):
    """Values of a [h, w] coarse field at native (x, y) points."""
    return field.reshape(-1)[coarse_node(points_xy, factor, field.shape)]


def log_distance(pixels):
    """Compress native-pixel distances to a model-friendly scale."""
    return np.log1p(np.asarray(pixels, dtype=np.float64) / 100.0)

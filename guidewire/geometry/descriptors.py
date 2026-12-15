"""Per-case wire-vessel geometry: patch descriptors, frame series and pairwise distances.

One case is the unmarked goal frame plus the six history frames, all of one
native size, and ``goal_xy`` in the same pixel coordinates. The wire maps
come from notebooks 07 and 08 and the vessel maps from notebook 09, through
the package ports of those techniques; see docs/grp2/GEOMETRY_TRANSFORMER.md.
"""

import numpy as np
import torch

from guidewire.data.image_filters import vessel_enhancement, wire_enhancement
from guidewire.data.image_filters.torch_ops import exact_float32, frame_batches
from guidewire.data.wire_localization import batched_stages
from guidewire.geometry.fields import (
    GRID, GoalField, along_vessel, along_vessel_tensor, coarse_node, line_orientation, log_distance, patch_centers,
    patch_index, pool_max, pool_mean, sample_coarse, structure_tensor,
)


CHANNELS = (
    "wire_mean", "wire_max", "wire_cos2", "wire_sin2", "recurring",
    "vessel_mean", "roadmap_mean", "roadmap_cos2", "roadmap_sin2",
    "wire_on_vessel", "wire_off_vessel", "alignment",
    "goal_geodesic", "goal_euclidean", "wire_change", "ignored",
)
SERIES = ("depth_mm", "time_s", "route_progress_px", "wire_goal_px",
          "on_vessel_fraction", "wire_found")
FRAMES = 7
TOKENS = 128
# Patches within this many grid steps of the goal patch are always kept.
GOAL_RADIUS = 2
GOAL_BONUS = 10.0
# Dijkstra grids: the goal field at 1/4 and the pairwise distances at 1/8 resolution.
GOAL_FACTOR = 4
PAIR_FACTOR = 8


def frame_maps(images, static_mask, device, wire_masks=None, *, preserve_wire_response=False):
    """Wire and vessel responses (0-1), ignore masks and recurring wire pieces for each frame.

    ``images[0]`` is the goal frame and gets no recurring pieces, since
    recurrence is defined across the history frames only. ``wire_masks``
    replaces the heuristic wire response with one binary mask per frame,
    so a learned detector can supply the same geometry inputs. With
    preserve_wire_response, the supplied masks only replace recurring pieces.
    """
    groups = list(frame_batches(images, static_mask, device=device, chunk_size=len(images)))
    if len(groups) != 1:
        raise ValueError("All frames of a case must share one size")
    _, gray, ignore = groups[0]
    replaced = wire_masks is not None and not preserve_wire_response
    with torch.inference_mode(), exact_float32():
        # Supplied masks replace the heuristic response, so it is not computed for them.
        wire = None if replaced else wire_enhancement._respond(gray, ignore).float() / 255
        vessel = vessel_enhancement._respond(gray, ignore).float() / 255
    recurring = np.zeros((gray.shape[0], *gray.shape[2:]), dtype=bool)
    if wire_masks is None:
        grays, ignores = gray[:, 0].cpu().numpy(), ignore[:, 0].cpu().numpy()
        stages = batched_stages(list(grays[1:]), list(ignores[1:]), device=device, faint=False)
        for frame, stage in enumerate(stages, start=1):
            recurring[frame] = stage["recurring"]
    else:
        stacked = np.stack([np.asarray(mask, dtype=bool) for mask in wire_masks])
        if stacked.shape != recurring.shape:
            raise ValueError("wire_masks must match the seven case frames")
        if replaced:
            # Upload one byte per pixel; the 0/1 floats are the same as converting first.
            wire = torch.from_numpy(stacked).to(device=gray.device).float()
        recurring[1:] = stacked[1:]
    return wire, vessel, ignore[:, 0], recurring


def fill_missing(values, found, fallback):
    """Carry the nearest earlier (else later) found value into frames without a wire."""
    values = np.asarray(values, dtype=np.float64).copy()
    if not found.any():
        return np.full_like(values, fallback)
    seen = np.flatnonzero(found)
    for frame in np.flatnonzero(~found):
        earlier = seen[seen < frame]
        values[frame] = values[earlier[-1] if len(earlier) else seen[0]]
    return values


def wire_maps(pixels, shape, device):
    """float32 [1 + F, H, W] 0/1 masks from (ys, xs) wire pixels per history frame; frame 0 is empty.

    Equal to uploading the stacked boolean masks, but only the pixel ids cross to the device.
    """
    maps = torch.zeros((1 + len(pixels), *shape), dtype=torch.float32, device=device)
    ids = [frame * shape[0] * shape[1] + ys * shape[1] + xs
           for frame, (ys, xs) in enumerate(pixels, start=1) if len(ys)]
    if ids:
        index = torch.from_numpy(np.concatenate(ids).astype(np.int64)).to(device)
        maps.view(-1).index_fill_(0, index, 1.0)
    return maps


def frame_minima(values, counts):
    """Minimum of each consecutive run of ``counts`` values; nan for an empty run."""
    counts = np.asarray(counts, dtype=np.int64)
    minima = np.full(len(counts), np.nan)
    found = counts > 0
    if found.any():
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        minima[found] = np.minimum.reduceat(values, starts[found])
    return minima


def wire_route(goal_field, pixels):
    """Along-vessel goal distance at each frame's nearest wire pixel; nan for a frame without one."""
    counts = [len(ys) for ys, _ in pixels]
    if not any(counts):
        return np.full(len(pixels), np.nan)
    points = np.concatenate([np.stack((xs, ys), 1) for ys, xs in pixels])
    nodes = coarse_node(points, GOAL_FACTOR, goal_field.shape)
    return goal_field.nearest(np.split(nodes, np.cumsum(counts)[:-1]))


def frame_series(wire, roadmap, recurring, goal_field, goal_xy, depth, time, *, pixels=None):
    """[F, len(SERIES)] per history frame; missing-wire frames are filled and flagged.

    ``goal_field`` is the full [h, w] goal field or a ``GoalField``, which is
    searched only as far as the wire pixels need. ``pixels`` gives each history
    frame's (ys, xs) wire pixels in place of ``recurring[1:]``, which may then be None.
    """
    if pixels is None:
        pixels = [np.nonzero(mask) for mask in recurring[1:]]
    pixels = list(pixels)
    search = goal_field
    if not isinstance(search, GoalField):
        search = GoalField.from_field(goal_field, GOAL_FACTOR)
    counts = np.array([len(ys) for ys, _ in pixels], dtype=np.int64)
    found = counts > 0
    if found.any():
        route = wire_route(search, pixels)
        ys = np.concatenate([ys for ys, _ in pixels])
        xs = np.concatenate([xs for _, xs in pixels])
        distance = frame_minima(np.hypot(xs - goal_xy[0], ys - goal_xy[1]), counts)
        far = diagonal = np.nan
    else:
        # Fallbacks matter only when no frame has a wire.
        route = distance = np.full(len(pixels), np.nan)
        field = search.full()
        far = float(np.quantile(field[np.isfinite(field)], 0.95))
        diagonal = float(np.hypot(*wire.shape[1:]))
    history = wire[1:]
    on_vessel = ((history * roadmap).sum((1, 2)) / history.sum((1, 2)).clamp_min(1e-6)).cpu().numpy()
    return np.stack((
        np.asarray(depth, dtype=np.float64),
        np.asarray(time, dtype=np.float64),
        fill_missing(route, found, far),
        fill_missing(distance, found, diagonal),
        on_vessel,
        found.astype(np.float64),
    ), 1).astype(np.float32)


def select_tokens(score, goal_patch, count):
    """Sorted ids of the ``count`` highest-scoring patches, with the goal neighbourhood forced in."""
    rows, cols = torch.arange(GRID * GRID) // GRID, torch.arange(GRID * GRID) % GRID
    near = ((rows - goal_patch // GRID).abs() <= GOAL_RADIUS) & ((cols - goal_patch % GRID).abs() <= GOAL_RADIUS)
    score = score.cpu().double() + GOAL_BONUS * near.double()
    return score.topk(count).indices.sort().values


def pairwise(roadmap, points):
    """[K, K, 2] log distances between patch centers: along vessels, then straight.

    On a CUDA roadmap the K searches run there together and only the [K, K] distances come back.
    """
    if torch.is_tensor(roadmap) and roadmap.device.type == "cuda":
        fields = along_vessel_tensor(roadmap, points, PAIR_FACTOR)
        nodes = coarse_node(points, PAIR_FACTOR, tuple(fields.shape[1:]))
        vessel = fields.reshape(len(points), -1)[:, torch.as_tensor(nodes, device=fields.device)].cpu().numpy()
    else:
        fields = along_vessel(roadmap, points, PAIR_FACTOR)
        nodes = coarse_node(points, PAIR_FACTOR, fields.shape[1:])
        vessel = fields.reshape(len(points), -1)[:, nodes]
    vessel = np.minimum(vessel, vessel.T)
    straight = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))
    return np.stack((log_distance(vessel), log_distance(straight)), -1).astype(np.float32)


def case_geometry(images, goal_xy, depth, time, *, static_mask=None, tokens=TOKENS, device="cpu",
                  wire_masks=None, preserve_wire_response=False):
    """Geometry of one case for ``WireVesselTransformer``.

    ``images`` is [goal_raw, f1, ..., f6] as Pillow images. Returns numpy
    ``positions`` [K] (patch ids, ascending), ``patch`` [7, K, 16]
    (``CHANNELS``), ``series`` [6, 6] (``SERIES``) and ``pair`` [K, K, 2].
    """
    if len(images) != FRAMES or len(depth) != 6 or len(time) != 6:
        raise ValueError("Expected the goal frame, six history frames, depths and times")
    if not 0 < tokens <= GRID * GRID:
        raise ValueError("tokens must be between 1 and the patch count")
    size = images[0].size
    goal = np.asarray(goal_xy, dtype=np.float64)
    wire, vessel, ignore, recurring = frame_maps(
        images, static_mask, device, wire_masks=wire_masks, preserve_wire_response=preserve_wire_response,
    )
    roadmap = vessel.amax(0)
    cells = GRID * GRID
    index = patch_index(size).to(wire.device)
    centers = patch_centers(size).numpy().astype(np.float64)

    def mean(maps):
        return pool_mean(maps, index, cells)

    with torch.inference_mode():
        wire_mean, wire_max = mean(wire), pool_max(wire, index, cells)
        wire_tensor = mean(structure_tensor(wire).reshape(-1, *wire.shape[1:])).reshape(3, FRAMES, cells)
        wire_orient = line_orientation(wire_tensor)
        road_tensor = mean(structure_tensor(roadmap[None])[:, 0])
        road_orient = line_orientation(road_tensor)[:, None].expand(2, FRAMES, cells)
        roadmap_mean = mean(roadmap[None]).expand(FRAMES, cells)
        recurring_mean = mean(torch.from_numpy(recurring).to(wire.device).float())
        change = torch.zeros_like(wire_mean)
        change[2:] = wire_mean[2:] - wire_mean[1:-1]
        goal_field = along_vessel(roadmap, goal[None], GOAL_FACTOR)[0]
        goal_geodesic = log_distance(sample_coarse(goal_field, centers, GOAL_FACTOR))
        goal_straight = log_distance(np.hypot(*(centers - goal).T))
        per_case = [torch.as_tensor(values, dtype=torch.float32, device=wire.device).expand(FRAMES, cells)
                    for values in (goal_geodesic, goal_straight)]
        patch = torch.stack((
            wire_mean, wire_max, wire_orient[0], wire_orient[1], recurring_mean,
            mean(vessel), roadmap_mean, road_orient[0], road_orient[1],
            mean(wire * roadmap), mean(wire * (1 - roadmap)), (wire_orient * road_orient).sum(0),
            per_case[0], per_case[1], change, mean(ignore.float()),
        ), -1)
        goal_patch = int(index[int(min(max(goal[1], 0), size[1] - 1)),
                               int(min(max(goal[0], 0), size[0] - 1))])
        positions = select_tokens(wire_max[1:].amax(0) + roadmap_mean[0], goal_patch, tokens)
        series = frame_series(wire, roadmap, recurring, goal_field, goal, depth, time)
        pair = pairwise(roadmap, centers[positions.numpy()])
    return {
        "positions": positions.numpy(),
        "patch": patch[:, positions.to(patch.device)].cpu().numpy().astype(np.float32),
        "series": series,
        "pair": pair,
    }

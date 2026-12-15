"""Per-case wire-vessel geometry: patch descriptors, frame series and pairwise distances.

One case is the unmarked goal frame plus the six history frames, all of one
native size, and ``goal_xy`` in the same pixel coordinates. The wire maps
come from notebooks 07 and 08 and the vessel maps from notebook 09, through
the package ports of those techniques; see docs/grp2/GEOMETRY_TRANSFORMER.md.
"""

import numpy as np
import torch

from guidewire.data.image_filters import vessel_enhancement, wire_enhancement
from guidewire.data.image_filters.torch_ops import exact_float32, frame_batches, smooth_fill
from guidewire.data.wire_localization import clean_stages, mask_pixels
from guidewire.geometry.fields import (
    GRID, along_vessel, along_vessel_tensor, coarse_node, line_orientation, log_distance, patch_centers, patch_index,
    pool_max, pool_mean, sample_coarse, structure_tensor,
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
    binary = wire_masks is not None and not preserve_wire_response
    with torch.inference_mode(), exact_float32():
        clean = smooth_fill(gray, ignore)
        # Binary detector masks replace the wire response, so it is not filtered then.
        wire = None if binary else wire_enhancement.respond(clean, ignore).float() / 255
        vessel = vessel_enhancement.respond(clean, ignore).float() / 255
    if wire_masks is None:
        recurring = np.zeros(tuple(gray[:, 0].shape), dtype=bool)
        # The history frames are refilled already; their pieces are found where they are.
        stages = clean_stages(clean[1:], ignore[1:], faint=False)
        for frame, stage in enumerate(stages, start=1):
            recurring[frame] = stage["recurring"]
    else:
        masks, recurring = mask_maps(wire_masks, tuple(gray[:, 0].shape), vessel.device)
        if binary:
            wire = masks
    return wire, vessel, ignore[:, 0], recurring


def mask_maps(wire_masks, shape, device):
    """(wire, recurring) of one binary detector mask per frame, goal frame first.

    ``wire`` is the float [7, H, W] masks on ``device``, standing in for the
    wire response; ``recurring`` is the bool numpy masks with the goal frame
    cleared, since recurrence is defined across the history frames only.
    """
    stacked = np.stack([np.asarray(mask, dtype=bool) for mask in wire_masks])
    if stacked.shape != tuple(shape):
        raise ValueError("wire_masks must match the seven case frames")
    recurring = np.zeros(stacked.shape, dtype=bool)
    recurring[1:] = stacked[1:]
    return torch.from_numpy(stacked).to(device=device).float(), recurring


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


def wire_series(wire, roadmap, recurring, goal_xy):
    """(points, distance, on_vessel): what ``frame_series`` reads of the wire without the goal field.

    Per history frame: the wire's (x, y) pixels, its straight distance to the
    goal (NaN without a wire) and the share of its response on the roadmap.
    A caller may work these out while the along-vessel search is still running.
    """
    points, distance = [], []
    for mask in recurring[1:]:
        ys, xs = mask_pixels(mask)
        points.append(np.stack((xs, ys), 1))
        distance.append(np.hypot(xs - goal_xy[0], ys - goal_xy[1]).min() if len(ys) else np.nan)
    history = wire[1:]
    on_vessel = ((history * roadmap).sum((1, 2)) / history.sum((1, 2)).clamp_min(1e-6)).cpu().numpy()
    return points, distance, on_vessel


def frame_series(wire, roadmap, recurring, goal_field, goal_xy, depth, time, *, parts=None):
    """[6, len(SERIES)] per history frame; missing-wire frames are filled and flagged.

    ``parts`` is the ``wire_series`` of the same maps when the caller has it.
    """
    points, distance, on_vessel = parts if parts is not None else wire_series(wire, roadmap, recurring, goal_xy)
    found = np.asarray([len(frame) > 0 for frame in points])
    route = [sample_coarse(goal_field, frame, GOAL_FACTOR).min() if len(frame) else np.nan for frame in points]
    far = float(np.quantile(goal_field[np.isfinite(goal_field)], 0.95))
    diagonal = float(np.hypot(*recurring.shape[1:]))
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

    The K searches run together on the roadmap's device; only the [K, K] distances come back.
    """
    fields = along_vessel_tensor(roadmap, points, PAIR_FACTOR)
    nodes = coarse_node(points, PAIR_FACTOR, tuple(fields.shape[1:]))
    vessel = fields.reshape(len(points), -1)[:, torch.as_tensor(nodes, device=fields.device)].cpu().numpy()
    vessel = np.minimum(vessel, vessel.T)
    straight = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))
    return np.stack((log_distance(vessel), log_distance(straight)), -1).astype(np.float32)


def goal_route(vessel, goal_xy):
    """(roadmap, goal_field) of the [7, H, W] vessel maps: what ``route_series`` reads of the vessels alone.

    The along-vessel search from the goal needs no wire, so a caller may run
    it while the wire of the case is still being found.
    """
    roadmap = vessel.amax(0)
    with torch.inference_mode():
        return roadmap, along_vessel(roadmap, np.asarray(goal_xy, dtype=np.float64)[None], GOAL_FACTOR)[0]


def route_series(wire, vessel, recurring, goal_xy, depth, time, *, route=None, parts=None):
    """``case_geometry``'s ``series`` [6, 6] alone, from ``frame_maps`` results.

    It costs one along-vessel search from the goal; the patch descriptors and
    the pairwise patch distances, which the series never reads, are skipped.
    ``route`` is the ``goal_route`` of ``vessel`` and ``goal_xy``, and
    ``parts`` the ``wire_series`` of the maps, when the caller has them.
    """
    goal = np.asarray(goal_xy, dtype=np.float64)
    roadmap, goal_field = route if route is not None else goal_route(vessel, goal_xy)
    with torch.inference_mode():
        return frame_series(wire, roadmap, recurring, goal_field, goal, depth, time, parts=parts)


def case_series(images, goal_xy, depth, time, *, static_mask=None, device="cpu",
                wire_masks=None, preserve_wire_response=False):
    """``case_geometry(...)["series"]`` without the rest of the case geometry."""
    if len(images) != FRAMES or len(depth) != 6 or len(time) != 6:
        raise ValueError("Expected the goal frame, six history frames, depths and times")
    wire, vessel, _ignore, recurring = frame_maps(
        images, static_mask, device, wire_masks=wire_masks, preserve_wire_response=preserve_wire_response,
    )
    return route_series(wire, vessel, recurring, goal_xy, depth, time)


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

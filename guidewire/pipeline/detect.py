"""Wire masks, tips, and the shared missing-tip fallback.

Heuristic detection reuses notebook 08 recurring pieces and ``select_wire``.
nnU-Net supplies a binary mask. Both masks use the same endpoint rule: the
longest-path end farther from the image border. Empty masks are explicit.
Coordinates are native-frame (x, y) pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from guidewire.data import wire_localization as wire
from guidewire.diagnostics import single_frame_geometry as geo


TIP_RULE = (
    "longest-path end farther from the image border; "
    "same rule for the heuristic recurring piece and the nnU-Net mask"
)


@dataclass
class Detection:
    detector: str
    mask: np.ndarray
    tip_xy: tuple[int, int] | None
    centroid_xy: tuple[float, float] | None
    resolved_xy: tuple[float, float]
    missing_tip: bool
    fallback: str
    tip_kind: str
    flags: tuple[str, ...]


def frame_center(shape):
    height, width = shape
    return (width // 2, height // 2)


def mask_centroid(mask):
    """Pixel-mean (x, y) of a binary mask, or None when the mask is empty."""
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


def largest_component(mask):
    """Keep the largest 8-connected component; empty masks stay empty."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def tip_from_mask(mask):
    """Existing border-inset endpoint rule on one mask.

    Returns ``(tip_xy, other_end, tip_kind)``. ``tip_xy`` is None for an empty
    mask. The other end is the opposite longest-path endpoint, used only for
    wrong-end scoring against hand marks.
    """
    selected = largest_component(mask)
    if not selected.any():
        return None, None, "empty mask"
    ends = wire.piece_ends(selected)
    insets = [geo._border_inset(point, selected.shape) for point in ends]
    distal = int(np.argmax(insets))
    other = ends[1 - distal]
    kind = "border"
    if abs(insets[0] - insets[1]) < 12:
        kind = "uncertain border"
    return ends[distal], other, kind


def resolve_missing_tip(tip_xy, centroid_xy, shape):
    """Shared fallback: centroid if present, otherwise the frame center."""
    if tip_xy is not None:
        return (float(tip_xy[0]), float(tip_xy[1])), False, "tip"
    if centroid_xy is not None:
        return (float(centroid_xy[0]), float(centroid_xy[1])), True, "centroid"
    center = frame_center(shape)
    return (float(center[0]), float(center[1])), True, "frame_center"


def _detection(detector, mask, *, flags=()):
    mask = np.asarray(mask, dtype=bool)
    tip, _other, kind = tip_from_mask(mask)
    centroid = mask_centroid(mask)
    resolved, missing, fallback = resolve_missing_tip(tip, centroid, mask.shape)
    notes = list(flags)
    if missing:
        notes.append("missing tip; " + fallback)
    return Detection(
        detector=detector,
        mask=mask,
        tip_xy=tip,
        centroid_xy=centroid,
        resolved_xy=resolved,
        missing_tip=missing,
        fallback=fallback,
        tip_kind=kind,
        flags=tuple(notes),
    )


# (device, static mask copy, gray frames, ``_piece_stages`` result) of the latest history.
_LAST_PIECES = None


def _same_mask(first, second):
    if first is None or second is None:
        return first is None and second is None
    return np.array_equal(first, second)


def _history_pieces(history, static_mask, device):
    """``wire._piece_stages`` of the history's thin pieces, reused for identical inputs.

    Callers ask for the detection and the history masks of one case in
    turn; both come from the same stages. The reuse is keyed on the frame
    contents, so an edited or different frame always recomputes.
    """
    global _LAST_PIECES
    grays = [wire.gray_array(image) for image in history]
    last = _LAST_PIECES
    if (last is not None and last[0] == str(device) and _same_mask(last[1], static_mask)
            and len(last[2]) == len(grays) and all(map(np.array_equal, last[2], grays))):
        return last[3]
    ignores = [wire.ignore_mask(gray, static=static_mask, margin=wire._effective_margin(gray.shape))
               for gray in grays]
    result = wire._piece_stages(grays, ignores, device=device, faint=False)
    copy = None if static_mask is None else np.array(static_mask, copy=True)
    _LAST_PIECES = (str(device), copy, grays, result)
    return result


def heuristic_detection(history, depth_relative_mm, *, static_mask=None, device="cpu", impl="fast"):
    """Strongest recurring thin piece on the newest history frame.

    ``impl="reference"`` runs the original ``select_wire`` path, which picks
    the same piece and tip: ranking by the same raster-order totals and the
    same ``piece_ends``.
    """
    if impl == "reference":
        return _reference_detection(history, depth_relative_mm, static_mask=static_mask, device=device)
    if impl != "fast":
        raise ValueError("impl must be 'fast' or 'reference'")
    stages, pixels, recurs = _history_pieces(history, static_mask, device)
    newest = stages[-1]["response"]
    mask = wire._strongest_piece(newest.shape, pixels[-1], recurs[-1], newest)
    if not mask.any():
        return _detection("heuristic", mask, flags=("No thin wire candidate",))
    height, width = mask.shape
    ends = wire.piece_ends(mask)
    tip = ends[int(np.argmax([min(x, y, width - 1 - x, height - 1 - y) for x, y in ends]))]
    tip = (int(tip[0]), int(tip[1]))
    centroid = mask_centroid(mask)
    resolved, missing, fallback = resolve_missing_tip(tip, centroid, mask.shape)
    return Detection("heuristic", mask, tip, centroid, resolved, missing, fallback, "border", ())


def _reference_detection(history, depth_relative_mm, *, static_mask=None, device="cpu"):
    grays, ignores = [], []
    for image in history:
        gray = wire.gray_array(image)
        margin = wire._effective_margin(gray.shape)
        ignores.append(wire.ignore_mask(gray, static=static_mask, margin=margin))
        grays.append(gray)
    stages = wire.batched_stages(grays, ignores, device=device, faint=False, impl="scipy")
    chosen = wire.select_wire(stages, depth_relative_mm)
    flags = () if chosen["tip"] is not None else ("No thin wire candidate",)
    detection = _detection("heuristic", chosen["wire"], flags=flags)
    # select_wire already applies the same border rule; keep its tip when present.
    if chosen["tip"] is not None:
        tip = (int(chosen["tip"][0]), int(chosen["tip"][1]))
        centroid = detection.centroid_xy
        resolved, missing, fallback = resolve_missing_tip(tip, centroid, detection.mask.shape)
        detection = Detection(
            detector="heuristic",
            mask=detection.mask,
            tip_xy=tip,
            centroid_xy=centroid,
            resolved_xy=resolved,
            missing_tip=missing,
            fallback=fallback,
            tip_kind=chosen["tip_kind"],
            flags=detection.flags,
        )
    return detection


def heuristic_history_masks(history, *, static_mask=None, device="cpu", impl="fast"):
    """One strongest recurring or thin piece per history frame, native resolution.

    ``impl="reference"`` relabels each stage mask and ranks with ``rank_pieces``.
    """
    if impl == "fast":
        stages, pixels, recurs = _history_pieces(history, static_mask, device)
        masks = []
        for stage, found, keep in zip(stages, pixels, recurs):
            if not keep.any():
                keep = np.bincount(found[2]) > 0
            masks.append(wire._strongest_piece(stage["thin"].shape, found, keep, stage["response"]))
        return masks
    if impl != "reference":
        raise ValueError("impl must be 'fast' or 'reference'")
    grays, ignores = [], []
    for image in history:
        gray = wire.gray_array(image)
        margin = wire._effective_margin(gray.shape)
        ignores.append(wire.ignore_mask(gray, static=static_mask, margin=margin))
        grays.append(gray)
    stages = wire.batched_stages(grays, ignores, device=device, faint=False, impl="scipy")
    masks = []
    for stage in stages:
        source = stage["recurring"] if stage["recurring"].any() else stage["thin"]
        labels, ranking = wire.rank_pieces(source, stage["response"])
        if ranking:
            masks.append(labels == ranking[0]["label"])
        else:
            masks.append(np.zeros(source.shape, dtype=bool))
    return masks


def case_wire_masks(history_masks, goal_shape, *, frames=6):
    """Empty goal mask followed by one mask per selected history frame."""
    if len(history_masks) != frames:
        raise ValueError(f"Expected {frames} history wire masks")
    goal = np.zeros(goal_shape, dtype=bool)
    return [goal, *[np.asarray(mask, dtype=bool) for mask in history_masks]]


def nnunet_detection(mask):
    """Mask-to-tip conversion for one Dataset 503 prediction."""
    mask = np.asarray(mask) > 0
    flags = () if mask.any() else ("empty mask",)
    return _detection("nnunet", mask, flags=flags)


def other_end(mask):
    tip, other, _kind = tip_from_mask(mask)
    return tip, other


def localization_against_marks(detection, points):
    """Compare a predicted tip with a hand polyline.

    The last marked point is treated as the hand tip and the first as the
    opposite end. ``wrong_end`` is true when the prediction is closer to the
    opposite end than to the marked tip. Missing tips are not scored as
    localized; they still count in the missing-tip rate.
    """
    if not points:
        return None
    marked_tip = points[-1]
    marked_other = points[0]
    result = {
        "n_marks": 1,
        "missing_tip": detection.missing_tip,
        "localization_error_px": None,
        "wrong_end": None,
    }
    if detection.tip_xy is None:
        return result
    pred = np.asarray(detection.tip_xy, dtype=np.float64)
    tip_err = float(np.hypot(*(pred - np.asarray(marked_tip, dtype=np.float64))))
    other_err = float(np.hypot(*(pred - np.asarray(marked_other, dtype=np.float64))))
    result["localization_error_px"] = tip_err
    result["wrong_end"] = bool(other_err + 1e-6 < tip_err)
    return result


def detection_heading(detection, shape):
    """Estimate the existing 24 px shaft-to-tip direction."""
    tip = detection.tip_xy
    if detection.missing_tip or detection.mask.shape != shape or not detection.mask.any():
        return None
    if geo.FAST_ROUTE:
        return _boxed_heading(detection.mask, tip)
    try:
        ends, first, second = wire.end_distances(largest_component(detection.mask))
    except ValueError:
        return None
    distance = first if ends[0] == tip else second
    return heading_from_distances(detection.mask, distance, tip)


def _boxed_heading(mask, tip):
    """``detection_heading`` inside the mask's bounding box, with three geodesic searches.

    Cropping keeps the raster order of mask pixels, so labels, the first seed pixel and
    argmax ties match. ``geodesic_distance`` already crops to its region internally, so
    the distances are identical. ``end_distances`` repeats the second end search, reused here.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    top, left = int(rows[0]), int(cols[0])
    local = mask[top:int(rows[-1]) + 1, left:int(cols[-1]) + 1]
    piece = largest_component(local)
    ys, xs = np.nonzero(piece)
    seed = np.zeros(piece.shape, dtype=bool)
    seed[ys[0], xs[0]] = True
    ends, distances = [], []
    for _ in range(3):
        distance = wire.geodesic_distance(piece, seed)
        if ends:
            distances.append(distance)
        if len(ends) < 2:
            x, y = wire.farthest_point(distance, piece)
            ends.append((x + left, y + top))
            seed = np.zeros(piece.shape, dtype=bool)
            seed[y, x] = True
    distance = distances[0] if ends[0] == tip else distances[1]
    return heading_from_distances(local, distance, tip, origin=(left, top))


def heading_from_distances(mask, distance, tip, *, origin=(0, 0)):
    """Shaft direction in full-frame or translated component coordinates."""
    near_tip = mask & (distance > 0) & (distance <= geo.DIRECTION_WINDOW)
    if (distance[near_tip] >= 8).any():
        rows, cols = np.nonzero(near_tip)
        return geo._unit(np.asarray(tip) - np.array([(cols + origin[0]).mean(), (rows + origin[1]).mean()]))
    return None


def geometry_from_detection(frame, goal_xy, detection, *, device="cpu"):
    """Single-frame vessel route from the detector tip, native coordinates."""
    ignore, response, heading = detected_vessel_map(frame, detection, device=device)
    return geometry_from_response(goal_xy, detection, ignore, response, heading)


def detected_vessel_map(frame, detection, *, device="cpu"):
    """Prepare the baseline latest-frame response and heading for routing."""
    clean, ignore, _margin = geo._prepare_frame(frame)
    response = None
    if not detection.missing_tip and detection.tip_xy is not None:
        import torch
        from guidewire.data.image_filters import torch_ops
        from guidewire.data.image_filters.vessel_enhancement import cleaned_vesselness

        with torch.inference_mode(), torch_ops.exact_float32():
            clean_tensor = torch.as_tensor(clean, device=device)[None, None]
            ignore_tensor = torch.as_tensor(ignore, device=device)[None, None]
            response = cleaned_vesselness(clean_tensor, ignore_tensor)[0, 0].cpu().numpy()
    heading = detection_heading(detection, clean.shape) if response is not None else None
    return ignore, response, heading


def geometry_from_response(goal_xy, detection, ignore, response, wire_direction):
    """Trace the existing strict route once the independent f6 filter has finished."""
    height, width = ignore.shape
    goal = tuple(map(float, goal_xy))
    flags = list(detection.flags)
    tip = None if detection.missing_tip else detection.tip_xy
    route = np.empty((0, 2))
    route_direction = None
    angle = None
    if tip is not None and response is not None:
        route, route_direction = geo._find_route(response, ignore, tip, goal, flags)
        if wire_direction is not None and route_direction is not None:
            angle = geo._angle(wire_direction, route_direction)
    elif tip is None:
        flags.append("Route skipped because the tip is missing")
    route_length = 0.0
    if len(route) > 1:
        route_length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
    return {
        "goal_xy": goal,
        "tip_xy": detection.tip_xy,
        "resolved_xy": detection.resolved_xy,
        "centroid_xy": detection.centroid_xy,
        "missing_tip": detection.missing_tip,
        "fallback": detection.fallback,
        "mask_area": float(detection.mask.mean()) if detection.mask.size else 0.0,
        "route_found": bool(len(route) > 1),
        "route_length": route_length,
        "angle_degrees": angle,
        "flags": tuple(flags),
        "frame_size": (width, height),
    }

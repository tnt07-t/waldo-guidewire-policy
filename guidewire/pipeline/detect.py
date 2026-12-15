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
import torch

from guidewire.data import wire_localization as wire
from guidewire.data.image_filters import torch_ops
from guidewire.data.image_filters.vessel_enhancement import cleaned_vesselness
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
    ys, xs = wire.mask_pixels(mask)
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


def history_stages(history, *, static_mask=None, device="cpu"):
    """Thin, recurring and response stages of the six history frames, computed once.

    On a GPU the frames are scanned, refilled and their pieces found there.
    """
    if torch.device(device).type != "cpu":
        indices, gray, ignore = next(torch_ops.frame_batches(history, static_mask, device=device,
                                                             chunk_size=len(history)))
        if len(indices) != len(history):
            raise ValueError("The history frames of a case must share one size")
        with torch.inference_mode(), torch_ops.exact_float32():
            return wire.clean_stages(torch_ops.smooth_fill(gray, ignore), ignore, faint=False)
    grays, ignores = [], []
    for image in history:
        gray = wire.gray_array(image)
        margin = wire._effective_margin(gray.shape)
        ignores.append(wire.ignore_mask(gray, static=static_mask, margin=margin))
        grays.append(gray)
    return wire.batched_stages(grays, ignores, device=device, faint=False)


def heuristic_detection(history, depth_relative_mm, *, static_mask=None, device="cpu", stages=None,
                        chosen=None):
    """Strongest recurring thin piece on the newest history frame.

    ``stages`` reuses a ``history_stages`` result for the same frames, and
    ``chosen`` a ``select_wire`` result of those stages.
    """
    if chosen is None:
        if stages is None:
            stages = history_stages(history, static_mask=static_mask, device=device)
        chosen = wire.select_wire(stages, depth_relative_mm)
    if chosen["tip"] is None:
        return _detection("heuristic", chosen["wire"], flags=("No thin wire candidate",))
    # select_wire already applies the same border rule to its one piece, so its tip stands.
    mask = np.asarray(chosen["wire"], dtype=bool)
    tip = (int(chosen["tip"][0]), int(chosen["tip"][1]))
    centroid = mask_centroid(mask)
    resolved, missing, fallback = resolve_missing_tip(tip, centroid, mask.shape)
    return Detection(
        detector="heuristic",
        mask=mask,
        tip_xy=tip,
        centroid_xy=centroid,
        resolved_xy=resolved,
        missing_tip=missing,
        fallback=fallback,
        tip_kind=chosen["tip_kind"],
        flags=(),
    )


def heuristic_history_masks(history, *, static_mask=None, device="cpu", stages=None, pool=None):
    """One strongest recurring or thin piece per history frame, native resolution.

    ``stages`` reuses a ``history_stages`` result for the same frames. The
    frames are searched side by side on the threads of the executor ``pool``.
    """
    if stages is None:
        stages = history_stages(history, static_mask=static_mask, device=device)

    def strongest(stage):
        name = "recurring" if stage["recurring"].any() else "thin"
        source = stage[name]
        piece = wire.strongest_piece(source, stage["response"], stage.get(name + "_pixels"))
        return np.zeros(source.shape, dtype=bool) if piece is None else piece

    return list(map(strongest, stages) if pool is None else pool.map(strongest, stages))


def case_wire_masks(history_masks, goal_shape):
    """Seven geometry-transformer masks: empty goal frame, then the six history masks."""
    if len(history_masks) != 6:
        raise ValueError("Expected six history wire masks")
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


def route_vesselness(frame, *, device="cpu"):
    """(ignore, response) the single-frame route reads, as numpy [H,W].

    ``ignore`` is the frame edge, the hand-marked overlay boxes and the cursor;
    ``response`` is the continuous Frangi response of the frame refilled under
    that mask. The refill and the filter run on ``device``; on a GPU the scan
    does too, and both maps are returned as tensors there, where the route reads them.
    """
    if torch.device(device).type != "cpu":
        _indices, gray, ignore = next(torch_ops.frame_batches([frame], geo._fixed_overlays(frame.size),
                                                              device=device, chunk_size=1))
        with torch.inference_mode(), torch_ops.exact_float32():
            response = cleaned_vesselness(torch_ops.smooth_fill(gray, ignore), ignore)
        return ignore[0, 0], response[0, 0]
    gray = wire.gray_array(frame)
    ignore, _margin = geo.frame_ignore(gray)
    with torch.inference_mode(), torch_ops.exact_float32():
        gray_tensor = torch.from_numpy(gray).to(device)[None, None]
        ignore_tensor = torch.from_numpy(ignore).to(device)[None, None]
        clean = torch_ops.smooth_fill(gray_tensor, ignore_tensor)
        response = cleaned_vesselness(clean, ignore_tensor)[0, 0].cpu().numpy()
    return ignore, response


def geometry_from_detection(frame, goal_xy, detection, *, device="cpu", vessel=None, end_distances=None,
                            pool=None):
    """Single-frame vessel route from the detector tip, native coordinates.

    ``vessel`` is the ``route_vesselness`` of ``frame`` when a caller computed
    it already, for instance in one batch with the other frames of the case;
    its two maps may be tensors on ``device``, where the route is searched.
    ``end_distances`` is ``wire.end_distances`` of the detection's one-piece
    mask when the caller holds it (``select_wire`` returns it). ``pool`` is an
    executor on whose thread the checking route is traced beside the first one.
    """
    width, height = frame.size
    goal = tuple(map(float, goal_xy))
    flags = list(detection.flags)
    tip = None if detection.missing_tip else detection.tip_xy
    route = np.empty((0, 2))
    route_direction = None
    angle = None
    wire_direction = None
    if tip is not None:
        ignore, response = vessel if vessel is not None else route_vesselness(frame, device=device)
        ends, *distances = (None, None, None)
        # Whatever lies near the tip is a mask pixel, so only the mask's bounding box is searched.
        box = wire._bounds(detection.mask) if detection.mask.shape == (height, width) else None
        if box is not None:
            try:
                ends, first, second = (end_distances
                                       or wire.end_distances(largest_component(detection.mask)))
                distal = 0 if ends[0] == tip else 1
                distance = (first, second)[distal][box]
                near_tip = detection.mask[box] & (distance > 0) & (distance <= geo.DIRECTION_WINDOW)
                if (distance[near_tip] >= 8).any():
                    rows, cols = np.nonzero(near_tip)
                    middle = np.array([(cols + box[1].start).mean(), (rows + box[0].start).mean()])
                    wire_direction = geo._unit(np.asarray(tip) - middle)
            except ValueError:
                wire_direction = None
        route, route_direction = geo._find_route(response, ignore, tip, goal, flags, pool=pool, device=device)
        if wire_direction is not None and route_direction is not None:
            angle = geo._angle(wire_direction, route_direction)
    else:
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
        "mask_area": np.count_nonzero(detection.mask) / detection.mask.size if detection.mask.size else 0.0,
        "route_found": bool(len(route) > 1),
        "route_length": route_length,
        "angle_degrees": angle,
        "flags": tuple(flags),
        "frame_size": (width, height),
    }

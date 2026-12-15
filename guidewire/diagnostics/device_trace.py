"""Follow the device from the heuristic's wire piece to its distal end on one cleaned frame.

The single-frame heuristic keeps the strongest thin piece and calls its end
farther from the border the tip. While the guidewire is still inside the
catheter, the strongest piece can be a stretch of the catheter itself, cut out
of a longer curve where it crosses bone or vessels. Its end farther from the
border then points back toward where the catheter enters the frame.

Catheter and wire form one continuous curve that enters across the frame
border. This step follows that curve from both ends of the chosen piece on the
relative top-hat ``1 - I / closing(I)``, which scores a dark line over dye and
over lung alike. Each step takes the strongest ridge in a narrow fan ahead; over
short gaps such as crossings or a marker band the fan reaches further from the
last accepted point, so a curving catheter is found again. A trace stops once
the ridge stays below a share of the piece's own contrast for more
than ``max_gap`` px, so it does not run on into faint vessels. When exactly one
trace runs out at the border, or at a masked region joined to it, the other
trace's end is the distal end and becomes the tip. Otherwise the heuristic's
tip stands.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage

from guidewire.data import wire_localization as wire
from guidewire.diagnostics.anchored_wire import relative_tophat


TRACE = {
    "step": 3.0,
    "cone_degrees": 20.0,
    "cone_samples": 9,
    "momentum": 0.6,
    # Accept a step on ridge at least this share of the piece's median relative top-hat.
    "keep": 0.4,
    "min_level": 0.02,
    "max_gap": 24.0,
    "max_length": 4000.0,
    # Stop after this many consecutive steps back onto the trace's own earlier path.
    "retrace": 3,
    "recent": 15,
    # A trace ending this close to the border (or a masked region joined to it) entered there.
    "border_reach": 20.0,
    "end_window": (8, 24),
    # Moving the tip further out along the same end needs at least this much new trace.
    "min_gain": 30.0,
}


@dataclass
class DeviceTrace:
    response: np.ndarray
    level: float
    paths: tuple[np.ndarray, np.ndarray]
    reached: tuple[bool, bool]
    moved: bool
    wire_mask: np.ndarray
    tip_xy: tuple[int, int]
    tangent: np.ndarray | None
    status: str


def _unit(vector):
    length = float(np.linalg.norm(vector))
    return vector / length if length > 0 else None


def trace_ridge(strength, blocked, start, direction, level, options=None):
    """(N, 2) float (x, y) points following a ridge of ``strength`` from ``start``.

    Each step searches a fan of directions ahead of the last accepted point. Over a
    gap the fan reaches further from that point, so a curving ridge is found again.
    The trace ends at the last accepted point once a gap passes ``max_gap``, or when
    it starts running back along its own path. ``blocked`` pixels are never accepted.
    """
    o = wire.merged_options(TRACE, options)
    height, width = strength.shape
    half = math.radians(o["cone_degrees"])
    position = np.asarray(start, dtype=float)
    heading = _unit(np.asarray(direction, dtype=float))
    points, retrace, reach = [position], 0, o["step"]
    for _ in range(int(o["max_length"] / o["step"])):
        # Odd sample count keeps straight ahead; sorting by |turn| makes ties go straight.
        side = max(o["cone_samples"] // 2, math.ceil(reach * half / 2))
        turns = np.linspace(-half, half, 2 * side + 1)
        turns = turns[np.argsort(np.abs(turns), kind="stable")]
        cos, sin = np.cos(turns), np.sin(turns)
        ahead = np.column_stack((heading[0] * cos - heading[1] * sin, heading[0] * sin + heading[1] * cos))
        candidates = position + reach * ahead
        cols, rows = np.rint(candidates).astype(int).T
        usable = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        usable[usable] = ~blocked[rows[usable], cols[usable]]
        values = np.full(len(turns), -1.0)
        values[usable] = strength[rows[usable], cols[usable]]
        best = int(np.argmax(values))
        if values[best] < level:
            reach += o["step"]
            if reach - o["step"] > o["max_gap"]:
                break
            continue
        new = candidates[best]
        if len(points) > o["recent"]:
            earlier = np.asarray(points[:-o["recent"]])
            # A single crossing of its own loop is allowed; running along it is not.
            retrace = retrace + 1 if np.hypot(*(earlier - new).T).min() < o["step"] / 2 else 0
            if retrace >= o["retrace"]:
                break
        blended = _unit(o["momentum"] * heading + (1 - o["momentum"]) * _unit(new - position))
        heading = heading if blended is None else blended
        position, reach = new, o["step"]
        points.append(position)
    return np.asarray(points)


def border_distance(ignore, margin):
    """Distance to the frame border or to any masked region joined to it."""
    ring = wire.edge_mask(ignore.shape, max(margin, 1))
    labels, _ = wire.label_pieces(ignore | ring)
    joined = np.isin(labels, np.unique(labels[ring]))
    return ndimage.distance_transform_edt(~joined)


def _end_heading(piece, distance, end, window):
    near = piece & (distance >= window[0]) & (distance <= window[1])
    if not near.any():
        near = piece & (distance > 0)
    if not near.any():
        return None
    rows, cols = np.nonzero(near)
    return _unit(np.asarray(end, dtype=float) - [cols.mean(), rows.mean()])


def _path_heading(path, window):
    """Direction at the last point of ``path`` from points ``window`` px of arc behind it."""
    back = np.r_[0, np.cumsum(np.hypot(*np.diff(path[::-1], axis=0).T))]
    near = (back >= window[0]) & (back <= window[1])
    if not near.any():
        return None
    return _unit(path[-1] - path[::-1][near].mean(axis=0))


def _draw(shape, path):
    mask = np.zeros(shape, dtype=bool)
    for first, second in zip(path[:-1], path[1:]):
        count = int(np.ceil(np.hypot(*(second - first)))) + 1
        cols = np.rint(np.linspace(first[0], second[0], count)).astype(int)
        rows = np.rint(np.linspace(first[1], second[1], count)).astype(int)
        mask[rows, cols] = True
    return wire.dilate(mask, 1)


def follow_device(clean, ignore, margin, piece, tip, options=None):
    """Trace the device from both ends of ``piece``; ``tip`` is the heuristic's chosen end."""
    o = wire.merged_options(TRACE, options)
    clean = np.asarray(clean, dtype=np.float32)
    ignore = np.asarray(ignore, dtype=bool)
    piece = np.asarray(piece, dtype=bool)
    response = relative_tophat(clean, ignore)
    # Tolerate a one-pixel offset between the step grid and the ridge centre.
    strength = ndimage.maximum_filter(response, size=3)
    level = max(o["keep"] * float(np.median(response[piece])), o["min_level"])
    ends, *distances = wire.end_distances(piece)
    distal = int(np.argmin([math.hypot(x - tip[0], y - tip[1]) for x, y in ends]))
    near_border = border_distance(ignore, margin)
    paths, reached, headings = [], [], []
    for end, distance in zip(ends, distances):
        heading = _end_heading(piece, distance, end, o["end_window"])
        path = np.asarray([end], dtype=float)
        if heading is not None:
            path = trace_ridge(strength, ignore, end, heading, level, o)
        x, y = np.rint(path[-1]).astype(int)
        paths.append(path)
        reached.append(bool(near_border[y, x] <= o["border_reach"]))
        headings.append(heading)

    proximal = 1 - distal
    side, status = None, "Device trace inconclusive: " + (
        "both ends reach the border" if all(reached) else "neither end reaches the border")
    if reached[distal] and not reached[proximal]:
        side, status = proximal, "Device traced back to the border; tip moved to the other end of the curve"
    elif reached[proximal] and not reached[distal]:
        length = float(np.hypot(*np.diff(paths[distal], axis=0).T).sum())
        if length >= o["min_gain"]:
            side, status = distal, f"Device traced {length:.0f} px past the chosen piece"
        else:
            status = "Device trace confirms the tip"
    if side is None:
        return DeviceTrace(response, level, tuple(paths), tuple(reached), False, piece,
                           tuple(map(int, tip)), None, status)
    path = paths[side]
    tangent = _path_heading(path, o["end_window"])
    if tangent is None:
        tangent = headings[side]
    new_tip = tuple(int(value) for value in np.rint(path[-1]))
    return DeviceTrace(response, level, tuple(paths), tuple(reached), True, piece | _draw(piece.shape, path),
                       new_tip, tangent, status)

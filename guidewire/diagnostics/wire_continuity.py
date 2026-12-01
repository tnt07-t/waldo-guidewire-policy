"""Optional direction check for links between Andrew's wire fragments."""

import math

import numpy as np
from scipy import ndimage


def _end_directions(points):
    """Estimate the two ends and their outward directions in row/column space."""
    if len(points) < 2:
        return ()
    centered = points - points.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    axis = axes[:, -1]
    projection = centered @ axis
    span = float(np.ptp(projection))
    local_span = min(12.0, span / 2)
    cap_span = min(2.0, local_span / 3)

    ends = []
    for sign in (-1, 1):
        toward_end = sign * projection
        depth = toward_end.max() - toward_end
        cap = depth <= cap_span
        shoulder = (depth > cap_span) & (depth <= local_span)
        end = points[cap].mean(axis=0)
        direction = sign * axis
        if shoulder.any():
            local = end - points[shoulder].mean(axis=0)
            length = np.linalg.norm(local)
            if length > 0:
                direction = local / length
        ends.append((end, direction))
    return ends


def _directions_match(first, second, max_gap, min_cosine):
    start, outward = first
    end, reverse = second
    gap = end - start
    if np.max(np.abs(gap)) > max_gap:
        return False
    length = np.linalg.norm(gap)
    if length == 0:
        return False
    across = gap / length
    return outward @ across >= min_cosine and reverse @ -across >= min_cosine


def prune_wire_links(mask, anchor, *, anchor_is_catheter, max_gap, max_angle_deg):
    """Keep fragments reachable through facing ends, starting at the original anchor.

    A catheter can seed multiple nearby pieces. A fallback piece seeds only
    itself. Between fragments, restrict the gap between estimated end centers
    and the angle between that gap and each end's outward direction. Follow
    each joined fragment from its entry end toward its other end. Already
    connected pixels stay together.
    """
    mask = np.asarray(mask, dtype=bool)
    anchor = np.asarray(anchor, dtype=bool)
    if mask.ndim != 2 or mask.shape != anchor.shape:
        raise ValueError("wire and anchor must share a 2-D shape")
    if type(max_gap) is not int or max_gap < 0:
        raise ValueError("max_gap must be a non-negative integer")
    if not 0 < max_angle_deg <= 90:
        raise ValueError("max_angle_deg must be in (0, 90]")

    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    seed_region = anchor
    if anchor_is_catheter:
        seed_region = ndimage.maximum_filter(anchor, size=2 * max_gap + 1)
    seeds = [int(label) for label in np.unique(labels[seed_region]) if label]
    if not seeds:
        return np.zeros_like(mask)

    ends = {}
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        offset = np.array([part.start for part in box])
        points = np.argwhere(labels[box] == label) + offset
        ends[label] = _end_directions(points)

    kept = np.zeros(count + 1, dtype=bool)
    kept[seeds] = True
    current = [(label, end) for label in seeds for end in range(len(ends[label]))]
    visited = set(current)
    min_cosine = math.cos(math.radians(max_angle_deg))
    while current:
        first, exit_end = current.pop()
        for label, segment_ends in ends.items():
            if label == first:
                continue
            for entry_end, candidate in enumerate(segment_ends):
                state = (label, 1 - entry_end)
                if state in visited:
                    continue
                if _directions_match(ends[first][exit_end], candidate, max_gap, min_cosine):
                    kept[label] = True
                    visited.add(state)
                    current.append(state)
    return kept[labels]

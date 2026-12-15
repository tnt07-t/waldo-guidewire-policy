"""Inference-only wire components, adapted from Andrew's fbc5c90.

Keep the reference thresholds, exact ridge medians and raster-order ties.
Only the selected masks need to be materialized after recurrence. The
crest, piece and ranking helpers live in ``wire_localization``, which the
batched training stages share.
"""

import numpy as np

from guidewire.data import wire_localization as wire
from guidewire.data.wire_localization import (  # noqa: F401 - re-exported for inference
    CREST_REACH, CREST_UNKNOWN, RELATIVE_WIRE, _bounds, code_crests,
)
from guidewire.pipeline.detect import Detection, heading_from_distances, resolve_missing_tip


def pieces(code, crest):
    """(flat dilated mask, pixels) of one frame's thin pieces; label once, dilate only near them."""
    options = {key: RELATIVE_WIRE[key] for key in ("width_range", "min_length", "min_elongation")}
    mask, pixels = wire._frame_pieces(code, crest, **options)
    return wire._near(mask, RELATIVE_WIRE["recur_radius"]), pixels


def strongest(index, frames, response, *, thin_fallback):
    """Rank whole components with at least half their pixels near another frame."""
    _, pixels = frames[index]
    sizes, support = wire._support(pixels, [near for near, _ in frames], index, response.shape[1])
    keep = (sizes > 0) & (support >= RELATIVE_WIRE["min_support"])
    if not keep.any():
        if not thin_fallback:
            return np.zeros(response.shape, dtype=bool)
        keep = sizes > 0
    return wire._strongest_piece(response.shape, pixels, keep, response)


def detect(mask, *, impl="graph"):
    """One local distance calculation supplies tip, heading and crop midpoint.

    The three geodesic maps share one pixel graph; ``impl="heap"`` uses the
    original pure-Python search, which gives bitwise identical maps.
    """
    height, width = mask.shape
    box = _bounds(mask)
    if box is None:
        center = (width // 2, height // 2)
        flags = ("No thin wire candidate", "missing tip; frame_center")
        return (Detection("heuristic", mask, None, None, tuple(map(float, center)), True,
                          "frame_center", "empty mask", flags), None, center)

    # Recurrence and ranking selected a single connected component already.
    local = mask[box]
    left, top = box[1].start, box[0].start
    ys, xs = np.nonzero(local)
    centroid = (float((xs + left).mean()), float((ys + top).mean()))
    graph = wire.region_graph(local) if impl == "graph" else None
    seed = np.zeros_like(local)
    seed[ys[0], xs[0]] = True
    ends, distances = [], []
    for _ in range(3):
        distance = wire.geodesic_distance(local, seed, graph=graph, impl=impl)
        if ends:
            distances.append(distance)
        if len(ends) < 2:
            x, y = wire.farthest_point(distance, local)
            ends.append((x + left, y + top))
            seed.fill(False)
            seed[y, x] = True
    distal = int(np.argmax([min(x, y, width-1-x, height-1-y) for x, y in ends]))
    tip = ends[distal]
    heading = heading_from_distances(local, distances[distal], tip, origin=(left, top))
    worst = np.where(local, np.maximum(*distances), np.inf)
    y, x = np.unravel_index(int(np.argmin(worst)), worst.shape)
    resolved, missing, fallback = resolve_missing_tip(tip, centroid, mask.shape)
    detection = Detection("heuristic", mask, tip, centroid, resolved, missing, fallback, "border", ())
    return detection, heading, (int(x) + left, int(y) + top)

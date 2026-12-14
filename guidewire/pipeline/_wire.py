"""Inference-only wire components, adapted from Andrew's fbc5c90.

Keep the reference thresholds, exact ridge medians and raster-order ties.
Only the selected masks need to be materialized after recurrence.
"""

import numpy as np
import torch
import torch.nn.functional as F

from guidewire.data import wire_localization as wire
from guidewire.data.wire_localization import RELATIVE_WIRE, _bounds, label_pieces
from guidewire.pipeline.detect import Detection, heading_from_distances, resolve_missing_tip


CREST_REACH = wire.WIRE_WINDOW // 2 + 1
CREST_UNKNOWN = 255


def code_crests(codes, reach=CREST_REACH):
    """Squared ridge distances of threshold codes [N,K,H,W], as uint8 on their device.

    This is the dense half of ``piece_shapes`` for every piece of ``codes > 0``
    at once. A ridge pixel, one with no 8-neighbour farther from the
    background, holds its squared Euclidean distance to the nearest
    background pixel; every other pixel holds 0. The distance is searched in
    a window of ``reach`` pixels each way, which holds the nearest background
    pixel whenever the found one is nearer than ``reach + 1`` pixels. A piece
    pixel that fails this holds ``CREST_UNKNOWN`` and ``pieces`` then
    measures that frame with scipy's distance transform.
    """
    far = 4 * (reach + 1) ** 2
    piece = codes > 0
    size = 2 * reach + 1
    squares = [(offset - reach) ** 2 for offset in range(size)]
    # Pixels beyond the frame are not background, as in scipy's transform.
    background = F.pad(~piece, (0, 0, reach, reach))
    height, width = piece.shape[-2:]
    column = torch.full(piece.shape, far, dtype=torch.int16, device=codes.device)
    for offset, square in enumerate(squares):
        hit = background[..., offset:offset + height, :]
        column = torch.where(hit, column.clamp_max(square), column)
    column = F.pad(column, (reach, reach, 0, 0), value=far)
    distance = torch.full(piece.shape, far, dtype=torch.int16, device=codes.device)
    for offset, square in enumerate(squares):
        distance = torch.minimum(distance, column[..., offset:offset + width] + square)
    known = distance < (reach + 1) ** 2
    depth = distance.float()
    ridge = piece & (depth >= F.max_pool2d(depth, 3, stride=1, padding=1))
    crest = torch.where(ridge, distance, torch.zeros_like(distance))
    crest = torch.where(piece & ~known, torch.full_like(crest, CREST_UNKNOWN), crest)
    return crest.to(torch.uint8)


def _crest_pieces(code, crest, *, width_range, min_length, min_elongation):
    """(mask, pixels) of ``wire._coded_pieces`` from the ``code_crests`` of ``code``; None if a distance is unknown.

    One labelling serves the hysteresis and the shapes, and the pieces' sizes
    and median ridge distances come from sorting their pixels, with no pass
    over the frame per piece. ``pixels`` is ``(ys, xs, piece)``: the mask's
    pixels in raster order and a number per pixel that tells its piece.
    """
    marked = code > 0
    out = np.zeros(code.shape, dtype=bool)
    # Pieces are numbered in raster order, which their bounding box keeps.
    box = _bounds(marked)
    if box is None:
        return out, (np.zeros(0, dtype=np.intp),) * 2 + (np.zeros(0, dtype=np.int32),)
    if 2 * (box[0].stop - box[0].start) * (box[1].stop - box[1].start) > marked.size:
        labels, count = label_pieces(marked)
    else:
        labels = np.zeros(code.shape, dtype=np.int32)
        labels[box], count = label_pieces(marked[box])
    # Only piece pixels hold a crest, so an unknown one shows in the whole frame.
    if (crest == CREST_UNKNOWN).any():
        return None
    labels_flat = labels.ravel()
    strong = np.zeros(count + 1, dtype=bool)
    strong[labels_flat[np.flatnonzero(code.ravel() >= 2)]] = True
    # Only a piece that reaches the high level can be kept, so only those are measured.
    flat = np.flatnonzero(marked)
    piece = labels_flat[flat]
    reaching = strong[piece]
    flat, piece = flat[reaching], piece[reaching]
    depth = crest.ravel()[flat]
    pixels = np.bincount(piece, minlength=count + 1)
    ridge = depth > 0
    # Squared distances are below 256, so one sorted key orders the ridge pixels by piece, then distance.
    key = np.sort(piece[ridge].astype(np.int64) << 8 | depth[ridge])
    owner, depth = key >> 8, np.sqrt((key & 255).astype(np.float64))
    crests = np.bincount(owner, minlength=count + 1)
    first = np.cumsum(crests) - crests
    found = crests > 0
    # numpy's median: the middle ridge distance, or the mean of the middle two.
    middle = (depth[(first + (crests - 1) // 2)[found]] + depth[(first + crests // 2)[found]]) / 2
    width = np.ones(count + 1)
    width[found] = np.maximum(2.0 * middle - 1.0, 1.0)
    length = pixels / width
    keep = (strong & (width_range[0] <= width) & (width <= width_range[1])
            & (length >= min_length) & (length / width >= min_elongation))
    keep[0] = False
    chosen = keep[piece]
    flat, piece = flat[chosen], piece[chosen]
    out.ravel()[flat] = True
    return out, (*np.divmod(flat, code.shape[1]), piece)


def _dilated(mask, radius):
    """``dilate(mask, radius)`` from a few shifted copies of the mask OR-ed together.

    A shift by 1, 2, 4, ... pixels each way doubles the reach, so a radius of
    8 takes four shifts along each axis. What a shift moves past the frame
    edge is dropped, as the square of the dilation is clipped there.
    """
    out = np.array(mask, dtype=bool)
    for axis in (0, 1):
        left, step = radius, 1
        while left > 0:
            shift = min(step, left)
            ahead = (slice(shift, None),) if axis == 0 else (slice(None), slice(shift, None))
            behind = (slice(None, -shift),) if axis == 0 else (slice(None), slice(None, -shift))
            out[ahead] |= out[behind]
            out[behind] |= out[ahead]
            left, step = left - shift, 2 * step
    return out


def pieces(code, crest):
    """Label once. Wide components outside the crest search use the original EDT."""
    options = {key: RELATIVE_WIRE[key] for key in ("width_range", "min_length", "min_elongation")}
    result = _crest_pieces(code, crest, **options)
    if result is None:
        mask = wire._coded_pieces(code, **options)
        labels, _ = label_pieces(mask)
        y, x = np.nonzero(mask)
        result = mask, (y, x, labels[y, x])
    mask, pixels = result
    return _dilated(mask, RELATIVE_WIRE["recur_radius"]).ravel(), pixels


def strongest(index, frames, response, *, thin_fallback):
    """Rank whole components with at least half their pixels near another frame."""
    _, (ys, xs, labels) = frames[index]
    out = np.zeros(response.shape, dtype=bool)
    if not len(labels):
        return out
    flat = ys * response.shape[1] + xs
    sizes = np.bincount(labels)
    support = np.zeros_like(sizes)
    for other, (near, _) in enumerate(frames):
        if index != other:
            support += 2 * np.bincount(labels[near[flat]], minlength=len(sizes)) >= sizes
    keep = (sizes > 0) & (support >= RELATIVE_WIRE["min_support"])
    if not keep.any():
        if not thin_fallback:
            return out
        keep = sizes > 0
    scores = np.bincount(labels, weights=response[ys, xs].astype(np.float64))
    out.ravel()[flat[labels == np.argmax(np.where(keep, scores, -np.inf))]] = True
    return out


def detect(mask):
    """One local distance calculation supplies tip, heading and crop midpoint."""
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
    seed = np.zeros_like(local)
    seed[ys[0], xs[0]] = True
    ends, distances = [], []
    for _ in range(3):
        distance = wire.geodesic_distance(local, seed)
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

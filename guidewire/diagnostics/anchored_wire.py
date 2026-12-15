"""Catheter-anchored wire detection on one cleaned frame.

The current single-frame heuristic ranks thin dark pieces by their absolute
black top-hat. Two things defeat it in dark, dye-filled regions:

* X-ray attenuation multiplies, so a wire over dye is only a few gray levels
  darker than the dye around it, while the whole-frame 99.9th percentile that
  sets the thresholds comes from the catheter over bright lung.
* A hollow catheter shows as two thin parallel walls, and each wall passes the
  wire width test.

This detector divides the top-hat by the local closing (the fraction of light
the structure removes), finds the catheter by its paired walls, takes the
catheter end nearest the goal as the anchor, and follows the cheapest path from
there toward ``goal_xy``. The wire is the chain of thin pieces that path meets
without a long gap; its tip is the chain end farthest from the catheter.
Without a catheter or a chain it falls back to ranking the non-catheter pieces
by response weighted by catheter proximity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from guidewire.data import wire_localization as wire


ANCHORED = {
    # Thin (wire-scale) relative top-hat and its hysteresis levels.
    "window": wire.WIRE_WINDOW,
    "blur": wire.WIRE_BLUR,
    "high": 0.45,
    "low": 0.20,
    "min_high": 0.04,
    "min_low": 0.02,
    # Wide relative top-hat: lets the path cross dye and a contrast-filled catheter tip.
    "wide_window": 21,
    "wide_blur": 1.5,
    "wide_weight": 0.5,
    # Catheter walls: a thin ridge with a parallel partner across a brighter lumen.
    "normal_sigma": 1.5,
    "wall_gap": (4, 10),
    "wall_parallel": 0.9,
    "lumen_margin": 0.01,
    "wall_share": 0.3,
    "wall_pixels": 40,
    "catheter_close": 6,
    "catheter_grow": 3,
    "catheter_pixels": 300,
    "catheter_overlap": 0.5,
    "end_clearance": 20,
    # Path and chain.
    "path_pad": 120,
    "floor": 0.05,
    "start_free": 20,
    "hit_radius": 2,
    "start_gap": 80,
    "max_gap": 40,
    "min_hits": 12,
    "proximity_scale": 150.0,
    "direction_window": (8, 24),
}


@dataclass
class AnchoredWire:
    response: np.ndarray
    top: float
    catheter: np.ndarray
    catheter_tip: tuple[int, int] | None
    candidates: np.ndarray
    wire_mask: np.ndarray
    tip_xy: tuple[int, int] | None
    tangent: np.ndarray | None
    path_xy: np.ndarray
    status: str


def relative_tophat(clean, ignore=None, *, window=ANCHORED["window"], blur=ANCHORED["blur"]):
    """Fraction of light a dark structure narrower than ``window`` removes: 1 - I / closing(I).

    Unlike the plain top-hat, a wire over dye and the same wire over lung score alike.
    """
    gray = np.asarray(clean, dtype=np.float32)
    if blur > 0:
        gray = wire.gaussian(gray, blur)
    closing = wire.grey_closing(gray, window)
    response = np.maximum(closing - gray, 0.0) / np.maximum(closing, 0.02)
    if ignore is not None:
        response = np.where(ignore, 0.0, response)
    return response.astype(np.float32)


def _top(response, usable):
    values = response[usable]
    return float(np.quantile(values, 0.999)) if values.size else 0.0


def _levels(top, o):
    return max(o["low"] * top, o["min_low"]), max(o["high"] * top, o["min_high"])


def ridge_normals(clean, sigma):
    """Per-pixel angle of the across-ridge direction (largest Hessian eigenvalue), radians."""
    gray = np.asarray(clean, dtype=np.float32)
    hxx = ndimage.gaussian_filter(gray, sigma, order=(0, 2), mode="nearest")
    hyy = ndimage.gaussian_filter(gray, sigma, order=(2, 0), mode="nearest")
    hxy = ndimage.gaussian_filter(gray, sigma, order=(1, 1), mode="nearest")
    return 0.5 * np.arctan2(2 * hxy, hxx - hyy)


def paired_walls(loose, gray, angle, *, wall_gap, wall_parallel, lumen_margin):
    """Pixels of ``loose`` with a parallel ``loose`` partner across a brighter lumen."""
    ys, xs = np.nonzero(loose)
    paired = np.zeros(len(ys), dtype=bool)
    if not len(ys):
        return np.zeros(loose.shape, dtype=bool)
    height, width = loose.shape
    theta = angle[ys, xs]
    nx, ny = np.cos(theta), np.sin(theta)
    own = gray[ys, xs]

    def at(distance, sign):
        px = np.rint(xs + sign * distance * nx).astype(int)
        py = np.rint(ys + sign * distance * ny).astype(int)
        inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        return np.clip(px, 0, width - 1), np.clip(py, 0, height - 1), inside

    for distance in range(wall_gap[0], wall_gap[1] + 1):
        for sign in (1, -1):
            qx, qy, inside = at(distance, sign)
            mx, my, _ = at(distance / 2, sign)
            ok = inside & loose[qy, qx]
            ok &= np.abs(np.cos(theta - angle[qy, qx])) >= wall_parallel
            ok &= gray[my, mx] >= np.maximum(own, gray[qy, qx]) + lumen_margin
            paired |= ok
    out = np.zeros(loose.shape, dtype=bool)
    out[ys[paired], xs[paired]] = True
    return out


def _disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius


def catheter_mask(loose, gray, angle, o):
    """Hollow-catheter body: loose pieces mostly made of paired walls, closed across the lumen."""
    walls = paired_walls(loose, gray, angle, wall_gap=o["wall_gap"],
                         wall_parallel=o["wall_parallel"], lumen_margin=o["lumen_margin"])
    labels, count = wire.label_pieces(loose)
    if count == 0:
        return np.zeros(loose.shape, dtype=bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    hits = np.bincount(labels.ravel(), weights=walls.ravel(), minlength=count + 1)
    keep = (sizes >= o["wall_pixels"]) & (hits >= o["wall_share"] * np.maximum(sizes, 1))
    keep[0] = False
    body = keep[labels]
    if not body.any():
        return body
    body = ndimage.binary_closing(body, structure=_disk(o["catheter_close"]))
    return wire.dilate(body, o["catheter_grow"])


def catheter_end(catheter, goal, margin, o):
    """(x, y) of the catheter end nearest ``goal`` (or farthest from the border), off the border."""
    labels, count = wire.label_pieces(catheter)
    if count == 0:
        return None
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    height, width = catheter.shape
    ends = []
    for label in np.flatnonzero(sizes >= o["catheter_pixels"]):
        if label == 0:
            continue
        box = wire._bounds(labels == label)
        piece = labels[box] == label
        for x, y in wire.piece_ends(piece):
            x, y = x + box[1].start, y + box[0].start
            inset = min(x, y, width - 1 - x, height - 1 - y)
            if inset > margin + o["end_clearance"]:
                ends.append((x, y, inset))
    if not ends:
        return None
    if goal is None:
        x, y, _ = max(ends, key=lambda end: end[2])
    else:
        x, y, _ = min(ends, key=lambda end: math.hypot(end[0] - goal[0], end[1] - goal[1]))
    return int(x), int(y)


def cheapest_path(cost, start, stop, pad):
    """8-connected cheapest pixel path (N, 2) in (x, y) from ``start`` to ``stop``, or None.

    The search stays inside the box around both points grown by ``pad``.
    """
    height, width = cost.shape
    left = max(min(start[0], stop[0]) - pad, 0)
    right = min(max(start[0], stop[0]) + pad + 1, width)
    top = max(min(start[1], stop[1]) - pad, 0)
    bottom = min(max(start[1], stop[1]) + pad + 1, height)
    local = cost[top:bottom, left:right]
    rows, cols = local.shape
    ids = np.arange(local.size).reshape(local.shape)
    finite = np.isfinite(local)
    tails, heads, weights = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        first_col, last_col = max(0, -dx), cols - max(0, dx)
        first = np.s_[:rows - dy, first_col:last_col]
        second = np.s_[dy:, first_col + dx:last_col + dx]
        usable = finite[first] & finite[second]
        tails.append(ids[first][usable])
        heads.append(ids[second][usable])
        weights.append(math.hypot(dy, dx) * (local[first][usable] + local[second][usable]) / 2)
    graph = csr_matrix((np.concatenate(weights), (np.concatenate(tails), np.concatenate(heads))),
                       shape=(local.size, local.size))
    source = int(ids[start[1] - top, start[0] - left])
    target = int(ids[stop[1] - top, stop[0] - left])
    if not (finite.flat[source] and finite.flat[target]):
        return None
    distances, previous = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
    if not np.isfinite(distances[target]):
        return None
    path = [target]
    while path[-1] != source:
        path.append(int(previous[path[-1]]))
    rows_, cols_ = np.unravel_index(np.array(path[::-1]), local.shape)
    return np.column_stack((cols_ + left, rows_ + top))


def _chain(path, labels, o):
    """Candidate labels met along ``path`` from its start without an over-long gap."""
    near = ndimage.grey_dilation(labels, size=2 * o["hit_radius"] + 1)
    met = near[path[:, 1], path[:, 0]]
    counts, chain, last, gap = {}, [], None, 0
    for index, label in enumerate(met):
        if label:
            counts[label] = counts.get(label, 0) + 1
            gap = 0
            last = index
            continue
        gap += 1
        if gap > (o["start_gap"] if last is None else o["max_gap"]):
            break
    chosen = {label for label, count in counts.items() if count >= o["min_hits"]}
    for label in met[:last + 1] if last is not None else ():
        if label in chosen and label not in chain:
            chain.append(int(label))
    return chain


def _far_end(piece, anchor, shape):
    ends = wire.piece_ends(piece)
    if anchor is None:
        height, width = shape
        return max(ends, key=lambda p: min(p[0], p[1], width - 1 - p[0], height - 1 - p[1]))
    return max(ends, key=lambda p: math.hypot(p[0] - anchor[0], p[1] - anchor[1]))


def _tangent(piece, tip, window):
    seed = np.zeros(piece.shape, dtype=bool)
    seed[tip[1], tip[0]] = True
    distance = wire.geodesic_distance(piece, seed)
    rows, cols = np.nonzero(piece & (distance >= window[0]) & (distance <= window[1]))
    if not len(rows):
        return None
    direction = np.asarray(tip, dtype=float) - [cols.mean(), rows.mean()]
    norm = np.linalg.norm(direction)
    return direction / norm if norm else None


def anchored_wire(clean, ignore, goal_xy=None, *, margin=wire.EDGE_MARGIN, options=None):
    """Detect the wire on one cleaned frame, anchored at the catheter end; native (x, y) points."""
    o = wire.merged_options(ANCHORED, options)
    clean = np.asarray(clean, dtype=np.float32)
    ignore = np.asarray(ignore, dtype=bool)
    shape = clean.shape
    goal = None if goal_xy is None else (int(round(goal_xy[0])), int(round(goal_xy[1])))
    response = relative_tophat(clean, ignore, window=o["window"], blur=o["blur"])

    # First pass: everything thin, catheter included, to find the paired walls.
    loose = wire.hysteresis(response, *_levels(_top(response, ~ignore), o))
    gray = wire.gaussian(clean, 1.0)
    catheter = catheter_mask(loose, gray, ridge_normals(clean, o["normal_sigma"]), o)
    catheter &= ~ignore

    # Second pass: thresholds no longer set by the catheter.
    top = _top(response, ~ignore & ~catheter)
    thin = wire.select_pieces(wire.hysteresis(response, *_levels(top, o)),
                              width_range=wire.RELATIVE_WIRE["width_range"],
                              min_length=wire.RELATIVE_WIRE["min_length"],
                              min_elongation=wire.RELATIVE_WIRE["min_elongation"])
    labels, count = wire.label_pieces(thin)
    if count:
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        inside = np.bincount(labels.ravel(), weights=catheter.ravel(), minlength=count + 1)
        keep = inside < o["catheter_overlap"] * np.maximum(sizes, 1)
        keep[0] = False
        thin = keep[labels]
        labels, count = wire.label_pieces(thin)

    anchor = catheter_end(catheter, goal, margin, o)
    empty = np.zeros(shape, dtype=bool)
    path = np.empty((0, 2), dtype=int)
    notes = ["Catheter end found" if anchor is not None else "No catheter end found"]
    chain = []
    if anchor is not None and goal is not None and count:
        thin_strength = np.clip(response / max(top, 1e-6), 0, 1)
        wide = relative_tophat(clean, ignore, window=o["wide_window"], blur=o["wide_blur"])
        wide_strength = np.clip(wide / max(_top(wide, ~ignore & ~catheter), 1e-6), 0, 1)
        strength = np.maximum(thin_strength, o["wide_weight"] * wide_strength)
        # Leave the catheter only through its end; riding its walls is never the wire.
        strength[catheter] = 0
        yy, xx = np.ogrid[:shape[0], :shape[1]]
        near_anchor = (xx - anchor[0]) ** 2 + (yy - anchor[1]) ** 2 <= o["start_free"] ** 2
        strength[near_anchor] = np.maximum(strength[near_anchor], o["wide_weight"])
        cost = 1.0 / (o["floor"] + strength)
        cost[ignore] = np.inf
        found = cheapest_path(cost, anchor, goal, o["path_pad"])
        if found is None:
            notes.append("No path from catheter end to goal")
        else:
            path = found
            chain = _chain(path, labels, o)
            if not chain:
                notes.append("Path meets no wire from the catheter")

    if chain:
        wire_mask = np.isin(labels, chain)
        last = labels == chain[-1]
        notes.append(f"Wire followed from catheter end ({len(chain)} piece{'s' if len(chain) > 1 else ''})")
    elif count:
        _, ranking = wire.rank_pieces(thin, response)
        if anchor is not None:
            for piece in ranking:
                rows, cols = np.nonzero(labels == piece["label"])
                gap = float(np.hypot(cols - anchor[0], rows - anchor[1]).min())
                piece["score"] /= 1 + gap / o["proximity_scale"]
            ranking.sort(key=lambda piece: -piece["score"])
            notes.append("Fallback: strongest piece weighted by catheter proximity")
        else:
            notes.append("Fallback: strongest non-catheter piece")
        wire_mask = last = labels == ranking[0]["label"]
    else:
        notes.append("No thin wire candidate off the catheter")
        return AnchoredWire(response, top, catheter, anchor, thin, empty, None, None, path, " | ".join(notes))

    tip = _far_end(last, anchor, shape)
    tangent = _tangent(last, tip, o["direction_window"])
    return AnchoredWire(response, top, catheter, anchor, thin, wire_mask, (int(tip[0]), int(tip[1])),
                        tangent, path, " | ".join(notes))

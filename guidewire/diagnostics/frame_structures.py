"""Frame cleaning, structure filters, wire masks and phase-1 input channels.

Shown in ``notebooks/preprocessing_phase_1.ipynb``; ``tests/test_frame_structures.py``
checks this module on invented inputs. Real images and masks stay on Perlmutter.

Order of use for every frame:

1. ``ignore_mask``: the frame edge (``EDGE_MARGIN`` px), fixed overlays such as
   icons (``StaticPixels``: pixels that barely change across many episodes)
   and the cursor (``cursor_mask``: small near-white blobs, which move, so
   the static mask cannot catch them).
2. ``clean_frame``: ignored pixels refilled from their surroundings, so no
   later filter, threshold, blur or edit sees overlay or frame edges.
3. Filters on the cleaned frame, zero on ignored pixels: the 7 px wire
   top-hat, the catheter tube filter and the Frangi vessel filter.
4. ``wire_masks``: candidate pieces kept when they are long, thin and about
   3-4 px wide, recur in the other history frames, and chain back to the
   catheter. This replaces the top-1% threshold of ``image_probes.wire_mask``.
5. ``wire_tip``: the wire end farthest along the wire from the catheter.

Every mask here is a heuristic, not ground truth, so the notebook shows each
stage for a visual check.
"""

import heapq
import math

import numpy as np
from scipy import ndimage

from guidewire.diagnostics.image_probes import (
    annotation_mask, black_tophat, dilate, gray_array,
)

EDGE_MARGIN = 15
# Fixed overlays barely change across episodes; anatomy and noise do.
STATIC_MAX_STD = 2.0 / 255.0
# A light cursor: small, compact and near white.
CURSOR = {"level": 0.92, "min_pixels": 15, "max_pixels": 800, "max_extent": 48, "grow": 3}
# window 7 lights the 3-4 px wire but not the 8-9 px line; width is
# 2 x the median medial-axis distance - 1, so a 3-4 px wire measures 3.
WIRE = {"window": 7, "blur": 0.7, "low": 3.0, "high": 6.0, "min_contrast": 0.02,
        "width_range": (2.0, 6.0), "min_length": 20.0, "min_elongation": 4.0,
        "recur_radius": 8, "min_support": 1, "max_gap": 12}
# Tubes wider than the wire (top-hat at outer minus top-hat at inner).
CATHETER = {"inner": 7, "outer": 31, "blur": 1.0, "low": 3.0, "high": 6.0,
            "min_contrast": 0.03, "width_range": (5.0, 30.0), "min_length": 60.0,
            "min_elongation": 3.0, "radius": 4}
# Frangi scales for contrast-filled vessels (bar width is about 3.5 x sigma).
VESSEL_SIGMAS = (3.0, 4.5, 6.0, 8.0)
EIGHT = np.ones((3, 3), dtype=bool)
NEIGHBOURS = tuple((dy, dx, math.hypot(dy, dx))
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)


def gaussian(array, sigma):
    """Gaussian blur with edge replication."""
    return ndimage.gaussian_filter(np.asarray(array, dtype=np.float32), sigma, mode="nearest")


def label_pieces(mask):
    """8-connected pieces: (labels, count)."""
    return ndimage.label(mask, structure=EIGHT)


def merged_options(defaults, options):
    """``defaults`` updated by ``options``; unknown keys are an error, not ignored."""
    options = dict(options or {})
    unknown = sorted(set(options) - set(defaults))
    if unknown:
        raise ValueError("unknown options: {}".format(", ".join(unknown)))
    return {**defaults, **options}


# --- Frame edge, fixed overlays and the cursor --------------------------------

def edge_mask(shape, margin=EDGE_MARGIN):
    """True within ``margin`` px of the image border (the frame edge)."""
    if type(margin) is not int or margin < 0:
        raise ValueError("margin must be a non-negative integer")
    height, width = shape
    if 2 * margin >= min(height, width):
        raise ValueError("margin leaves no image")
    mask = np.zeros((height, width), dtype=bool)
    if margin:
        mask[:margin] = mask[-margin:] = True
        mask[:, :margin] = mask[:, -margin:] = True
    return mask


class StaticPixels:
    """Running per-pixel spread of gray frames, for the fixed-overlay (icon) mask.

    Feed it frames from many episodes: anatomy and noise differ between
    them, burnt-in icons and text do not.
    """

    def __init__(self):
        self.count = 0
        self.total = None
        self.squares = None

    def add(self, gray):
        gray = np.asarray(gray, dtype=np.float64)
        if self.total is None:
            self.total = np.zeros_like(gray)
            self.squares = np.zeros_like(gray)
        elif gray.shape != self.total.shape:
            raise ValueError("every frame must have one size")
        self.total += gray
        self.squares += gray * gray
        self.count += 1

    def std(self):
        """Per-pixel standard deviation over the frames added so far."""
        if self.count < 2:
            raise ValueError("need at least two frames")
        mean = self.total / self.count
        return np.sqrt(np.maximum(self.squares / self.count - mean * mean, 0.0))

    def mask(self, max_std=STATIC_MAX_STD, grow=2):
        """Pixels whose spread is at most ``max_std``, grown by ``grow`` px."""
        return dilate(self.std() <= max_std, grow)


def cursor_mask(gray, *, level, min_pixels, max_pixels, max_extent, grow, exclude=None):
    """Small compact near-white blobs (a light mouse cursor), grown over its outline.

    A blob is ``min_pixels``-``max_pixels`` pixels of gray at or above
    ``level``, no wider or taller than ``max_extent``. ``exclude`` (for
    example the static mask, which may hold white icons) is left out.
    """
    candidates = np.asarray(gray) >= level
    if exclude is not None:
        candidates &= ~exclude
    labels, count = label_pieces(candidates)
    if count == 0:
        return np.zeros(candidates.shape, dtype=bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = np.zeros(count + 1, dtype=bool)
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        extent = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
        keep[index] = min_pixels <= sizes[index] <= max_pixels and extent <= max_extent
    return dilate(keep[labels], grow)


def ignore_mask(gray, *, static=None, margin=EDGE_MARGIN, cursor=CURSOR):
    """Pixels no filter, mask or edit may use: frame edge, fixed overlays, cursor.

    ``static`` is a ``StaticPixels.mask`` or None; ``cursor`` holds
    ``cursor_mask`` options, or None to skip the cursor.
    """
    gray = np.asarray(gray)
    mask = edge_mask(gray.shape, margin)
    if static is not None:
        if static.shape != gray.shape:
            raise ValueError("static mask size must match the frame")
        mask |= static
    if cursor is not None:
        mask |= cursor_mask(gray, exclude=mask, **merged_options(CURSOR, cursor))
    return mask


# --- Refilling pixels ---------------------------------------------------------

def smooth_fill(gray, mask, *, sigma=3.0, min_weight=0.05):
    """``gray`` with masked pixels replaced by a Gaussian-weighted mean of unmasked neighbours.

    Normalized convolution (Knutsson and Westin 1993): blur the unmasked
    values and divide by the blurred unmasked weight. ``sigma`` doubles until
    every masked pixel has at least ``min_weight`` of unmasked neighbours,
    so thin holes fill from close pixels and wide ones (the frame edge) from
    farther ones. No noise is added; see ``realistic_fill``.
    """
    gray = np.asarray(gray, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != gray.shape:
        raise ValueError("mask size must match the image")
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    out = gray.copy()
    if not mask.any():
        return out
    if mask.all():
        raise ValueError("nothing outside the mask to fill from")
    valid = (~mask).astype(np.float32)
    values = gray * valid
    todo = mask.copy()
    limit = float(max(gray.shape))
    sigma = float(sigma)
    while True:
        weight = gaussian(valid, sigma)
        last = sigma >= limit
        ready = todo & (weight > 0 if last else weight >= min_weight)
        out[ready] = gaussian(values, sigma)[ready] / weight[ready]
        todo &= ~ready
        if not todo.any():
            return out
        if last:
            out[todo] = float(gray[~mask].mean())
            return out
        sigma = min(2.0 * sigma, limit)


def clean_frame(gray, ignore, *, sigma=3.0):
    """``gray`` with ignored pixels refilled from their surroundings, for filtering."""
    return smooth_fill(gray, ignore, sigma=sigma)


def grain(gray, sigma=1.0):
    """Fine grain: gray minus its Gaussian blur at ``sigma``."""
    gray = np.asarray(gray, dtype=np.float32)
    return gray - gaussian(gray, sigma)


def matched_noise(gray, mask, rng, *, sigma=1.0, window=8.0, guard=2, ignore=None):
    """Noise for the pixels of ``mask`` that matches the local fine grain around them.

    The local mean square of ``grain`` comes from known pixels within about
    ``window`` px: not in ``mask`` grown by ``guard`` px (so the removed
    structure's own edges do not count) and not in ``ignore``. White noise is
    scaled so that, after the same high-pass, it has that spread. ``rng`` is a
    ``numpy.random.Generator``. Returns float32, zero outside ``mask``.
    """
    gray = np.asarray(gray, dtype=np.float32)
    known = ~dilate(mask, guard)
    if ignore is not None:
        known &= ~ignore
    if not known.any():
        known = ~mask
    if not known.any():
        raise ValueError("nothing outside the mask to measure noise from")
    power = grain(gray, sigma) ** 2
    weight = gaussian(known.astype(np.float32), window)
    local = gaussian(np.where(known, power, 0.0), window)
    fallback = float(np.median(power[known]))
    level = np.where(weight > 1e-3, local / np.maximum(weight, 1e-3), fallback)
    white = rng.standard_normal(gray.shape).astype(np.float32)
    gain = float(np.std(white - gaussian(white, sigma))) or 1.0
    noise = white * np.sqrt(np.maximum(level, 0.0)) / gain
    return np.where(mask, noise, 0.0).astype(np.float32)


def realistic_fill(gray, mask, rng, *, sigma=3.0, noise_sigma=1.0, noise_window=8.0, ignore=None):
    """``gray`` with masked pixels replaced by a blend of their surroundings plus local noise.

    Replaces the flat grey-closing fill: the blend (``smooth_fill``) keeps
    the local brightness, the noise (``matched_noise``) keeps the local
    grain. ``ignore`` pixels are neither used as surroundings nor changed.
    """
    gray = np.asarray(gray, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if ignore is not None:
        mask = mask & ~ignore
        source = mask | ignore
    else:
        source = mask
    smooth = smooth_fill(gray, source, sigma=sigma)
    noise = matched_noise(gray, mask, rng, sigma=noise_sigma, window=noise_window, ignore=ignore)
    return np.clip(np.where(mask, smooth + noise, gray), 0.0, 1.0).astype(np.float32)


# --- Thresholds and pieces ----------------------------------------------------

def noise_thresholds(response, valid, *, low, high, min_contrast):
    """(low, high) thresholds: median plus ``low`` / ``high`` robust spreads.

    The spread is 1.4826 x the median absolute deviation of the ``valid``
    pixels, so it follows each frame's noise instead of keeping a fixed top
    percentage. ``high`` is at least ``min_contrast`` and ``low`` at least half
    of it, so a flat frame gives no candidates.
    """
    if not min_contrast > 0:
        raise ValueError("min_contrast must be positive")
    values = np.asarray(response)[valid]
    if values.size == 0:
        return math.inf, math.inf
    center = float(np.median(values))
    spread = 1.4826 * float(np.median(np.abs(values - center)))
    return (max(center + low * spread, min_contrast / 2),
            max(center + high * spread, min_contrast))


def hysteresis(response, low, high):
    """Pieces of ``response >= low`` that hold at least one pixel ``>= high``."""
    response = np.asarray(response)
    labels, count = label_pieces(response >= low)
    if count == 0:
        return np.zeros(response.shape, dtype=bool)
    keep = np.zeros(count + 1, dtype=bool)
    keep[np.unique(labels[response >= high])] = True
    keep[0] = False
    return keep[labels]


def piece_shapes(mask):
    """8-connected pieces of ``mask`` with pixel count, width, length and elongation.

    Width is 2 x the median distance to the background along the piece's
    medial ridge (local maxima of the distance transform), minus 1: a 3 or
    4 px band measures 3, a 5 px band 5. Length is pixels / width.
    Returns (labels, [{"label", "pixels", "width", "length", "elongation"}]).
    """
    mask = np.asarray(mask, dtype=bool)
    labels, count = label_pieces(mask)
    shapes = []
    if count == 0:
        return labels, shapes
    distance = ndimage.distance_transform_edt(mask)
    ridge = mask & (distance >= ndimage.maximum_filter(distance, size=3))
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        piece = labels[box] == index
        pixels = int(piece.sum())
        crest = distance[box][piece & ridge[box]]
        width = max(2.0 * float(np.median(crest)) - 1.0, 1.0) if crest.size else 1.0
        length = pixels / width
        shapes.append({"label": index, "pixels": pixels, "width": width,
                       "length": length, "elongation": length / width})
    return labels, shapes


def select_pieces(mask, *, width_range, min_length, min_elongation):
    """Pieces of ``mask`` whose width, length and elongation fit."""
    labels, shapes = piece_shapes(mask)
    keep = np.zeros(int(labels.max()) + 1, dtype=bool)
    for shape in shapes:
        keep[shape["label"]] = (width_range[0] <= shape["width"] <= width_range[1]
                                and shape["length"] >= min_length
                                and shape["elongation"] >= min_elongation)
    return keep[labels]


def keep_recurring(masks, *, radius, min_support):
    """For each frame's mask, the pieces that recur in at least ``min_support`` other frames.

    A piece recurs in another frame when at least half its pixels lie within
    ``radius`` px of that frame's mask. The wire is one path that persists
    while it slides along itself and moves a little with breathing and the
    heartbeat; speckle and noise pieces do not come back in the same place.
    """
    near = [dilate(mask, radius) for mask in masks]
    out = []
    for index, mask in enumerate(masks):
        labels, count = label_pieces(mask)
        if count == 0:
            out.append(np.zeros(mask.shape, dtype=bool))
            continue
        flat = labels.ravel()
        sizes = np.bincount(flat, minlength=count + 1).astype(np.float64)
        support = np.zeros(count + 1, dtype=np.int64)
        for other_index, other in enumerate(near):
            if other_index == index:
                continue
            hits = np.bincount(flat, weights=other.ravel().astype(np.float64),
                               minlength=count + 1)
            support += hits >= 0.5 * sizes
        keep = support >= min_support
        keep[0] = False
        out.append(keep[labels])
    return out


def chain_pieces(pieces, anchor, *, max_gap):
    """Pieces reachable from ``anchor`` by steps of at most ``max_gap`` px between pieces."""
    pieces = np.asarray(pieces, dtype=bool)
    labels, count = label_pieces(pieces)
    if count == 0 or not np.asarray(anchor).any():
        return np.zeros(pieces.shape, dtype=bool)
    kept = np.zeros(count + 1, dtype=bool)
    reach = dilate(anchor, max_gap)
    while True:
        touched = np.unique(labels[reach])
        touched = touched[(touched > 0) & ~kept[touched]]
        if touched.size == 0:
            return kept[labels]
        kept[touched] = True
        reach = dilate(anchor | kept[labels], max_gap)


def wire_anchor(pieces, catheter, *, max_gap):
    """What the wire chain starts from: (mask, "catheter" | "largest piece" | "none").

    The catheter when a piece lies within ``max_gap`` px of it; otherwise the
    largest piece, so a frame without a visible catheter still gets a mask.
    """
    if catheter is not None and catheter.any() and (dilate(catheter, max_gap) & pieces).any():
        return catheter, "catheter"
    labels, count = label_pieces(pieces)
    if count == 0:
        return np.zeros(pieces.shape, dtype=bool), "none"
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes)), "largest piece"


# --- Wire and catheter --------------------------------------------------------

def wire_response(clean, ignore=None, *, window=WIRE["window"], blur=WIRE["blur"]):
    """Black top-hat of the lightly blurred cleaned frame; zero on ignored pixels.

    A 7 px window lights the 3-4 px wire but not the 8-9 px line, and the
    light blur suppresses single-pixel noise. This is also the phase-1
    top-hat channel.
    """
    gray = np.asarray(clean, dtype=np.float32)
    if blur > 0:
        gray = gaussian(gray, blur)
    response = black_tophat(gray, window)
    if ignore is not None:
        response = np.where(ignore, 0.0, response)
    return response.astype(np.float32)


def tube_response(clean, ignore=None, *, inner, outer, blur):
    """Dark tubes wider than ``inner`` and narrower than ``outer`` (top-hat difference)."""
    gray = np.asarray(clean, dtype=np.float32)
    if blur > 0:
        gray = gaussian(gray, blur)
    response = np.maximum(black_tophat(gray, outer) - black_tophat(gray, inner), 0.0)
    if ignore is not None:
        response = np.where(ignore, 0.0, response)
    return response.astype(np.float32)


def catheter_mask(cleans, ignores, options=None):
    """Catheter: tubes wider than the wire, long, and present in every given frame.

    Pass the undyed history frames: contrast dye makes vessels look like
    tubes too, and only the catheter stays dark without it. The mask is in
    the last given frame's position; it may be empty.
    """
    o = merged_options(CATHETER, options)
    masks = []
    for clean, ignore in zip(cleans, ignores):
        response = tube_response(clean, ignore, inner=o["inner"], outer=o["outer"], blur=o["blur"])
        low, high = noise_thresholds(response, ~ignore, low=o["low"], high=o["high"],
                                     min_contrast=o["min_contrast"])
        masks.append(select_pieces(hysteresis(response, low, high), width_range=o["width_range"],
                                   min_length=o["min_length"],
                                   min_elongation=o["min_elongation"]))
    if not masks:
        raise ValueError("catheter_mask needs at least one frame")
    return keep_recurring(masks, radius=o["radius"], min_support=len(masks) - 1)[-1]


def wire_masks(cleans, ignores, *, catheter=None, temporal=True, options=None):
    """Cleaned wire masks for frames of one fixed view, with every stage kept for display.

    One dict per frame:

    - ``response``: the 7 px top-hat (``wire_response``);
    - ``candidates``: hysteresis on it, thresholds from the frame's noise;
    - ``thin``: candidate pieces that are long, thin and about wire-wide;
    - ``recurring``: thin pieces seen again in other frames (``keep_recurring``;
      equal to ``thin`` when ``temporal`` is False or there is one frame);
    - ``wire``: recurring pieces chained to the anchor, the final mask;
    - ``anchor``, ``anchor_kind``: the catheter, or the largest piece without one.
    """
    o = merged_options(WIRE, options)
    stages = []
    for clean, ignore in zip(cleans, ignores):
        response = wire_response(clean, ignore, window=o["window"], blur=o["blur"])
        low, high = noise_thresholds(response, ~ignore, low=o["low"], high=o["high"],
                                     min_contrast=o["min_contrast"])
        candidates = hysteresis(response, low, high)
        thin = select_pieces(candidates, width_range=o["width_range"],
                             min_length=o["min_length"], min_elongation=o["min_elongation"])
        stages.append({"response": response, "candidates": candidates, "thin": thin})
    thins = [stage["thin"] for stage in stages]
    if temporal and len(thins) > 1:
        recurring = keep_recurring(thins, radius=o["recur_radius"], min_support=o["min_support"])
    else:
        recurring = thins
    for stage, pieces in zip(stages, recurring):
        anchor, kind = wire_anchor(pieces, catheter, max_gap=o["max_gap"])
        stage.update(recurring=pieces, anchor=anchor, anchor_kind=kind,
                     wire=chain_pieces(pieces, anchor, max_gap=o["max_gap"]))
    return stages


# --- Wire tip -----------------------------------------------------------------

def geodesic_distance(region, sources):
    """Shortest path length inside ``region`` from any ``sources`` pixel; inf if unreachable.

    8-connected, with diagonal steps of sqrt(2) (Dijkstra).
    """
    region = np.asarray(region, dtype=bool)
    sources = np.asarray(sources, dtype=bool)
    if sources.shape != region.shape:
        raise ValueError("sources size must match the region")
    distance = np.full(region.shape, np.inf)
    start = sources & region
    if not start.any():
        return distance
    ys, xs = np.nonzero(region)
    top, left = int(ys.min()), int(xs.min())
    bottom, right = int(ys.max()) + 1, int(xs.max()) + 1
    inside = region[top:bottom, left:right].tolist()
    height, width = bottom - top, right - left
    best = [[math.inf] * width for _ in range(height)]
    heap = []
    for y, x in zip(*np.nonzero(start[top:bottom, left:right])):
        best[int(y)][int(x)] = 0.0
        heap.append((0.0, int(y), int(x)))
    heapq.heapify(heap)
    while heap:
        length, y, x = heapq.heappop(heap)
        if length > best[y][x]:
            continue
        for dy, dx, step in NEIGHBOURS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < height and 0 <= nx < width and inside[ny][nx]:
                candidate = length + step
                if candidate < best[ny][nx]:
                    best[ny][nx] = candidate
                    heapq.heappush(heap, (candidate, ny, nx))
    distance[top:bottom, left:right] = np.array(best)
    return distance


def farthest_point(distance, mask):
    """(x, y) of the ``mask`` pixel with the largest finite ``distance``, or None."""
    values = np.where(mask & np.isfinite(distance), distance, -1.0)
    index = int(np.argmax(values))
    if values.flat[index] < 0:
        return None
    y, x = np.unravel_index(index, values.shape)
    return int(x), int(y)


def wire_tip(wire, *, anchor=None, max_gap=WIRE["max_gap"]):
    """(x, y) of the wire tip and how it was found; (None, "no wire") for an empty mask.

    Gaps up to ``max_gap`` px between pieces are bridged. With an ``anchor``
    (the catheter) near the wire, the tip is the wire pixel farthest along
    the wire from it ("catheter"). Otherwise it is whichever end of the
    wire's longest path lies farther from the image border ("border"),
    since the wire enters the view from outside.
    """
    wire = np.asarray(wire, dtype=bool)
    if not wire.any():
        return None, "no wire"
    region = dilate(wire, max(max_gap // 2, 1))
    if anchor is not None and anchor.any():
        sources = region & dilate(anchor, max_gap)
        if sources.any():
            return farthest_point(geodesic_distance(region, sources), wire), "catheter"
    ys, xs = np.nonzero(wire)
    seed = np.zeros(wire.shape, dtype=bool)
    seed[ys[0], xs[0]] = True
    first = farthest_point(geodesic_distance(region, seed), wire)
    seed = np.zeros(wire.shape, dtype=bool)
    seed[first[1], first[0]] = True
    second = farthest_point(geodesic_distance(region, seed), wire)
    height, width = wire.shape

    def inset(point):
        x, y = point
        return min(x, y, width - 1 - x, height - 1 - y)

    return max((first, second), key=inset), "border"


def tip_distance(tip, goal_xy):
    """(Euclidean, Chebyshev) px from the tip to ``goal_xy``.

    Chebyshev (the larger of |dx| and |dy|) decides whether a square crop
    centred on the goal holds the tip: it does when this is below half the crop.
    """
    dx, dy = tip[0] - goal_xy[0], tip[1] - goal_xy[1]
    return math.hypot(dx, dy), max(abs(dx), abs(dy))


# --- Vessels (Frangi) ---------------------------------------------------------

def hessian_eigenvalues(gray, sigma):
    """Scale-normalized Hessian eigenvalues (l1, l2) with |l1| <= |l2|."""
    gray = np.asarray(gray, dtype=np.float32)
    scale = sigma * sigma
    hyy = ndimage.gaussian_filter(gray, sigma, order=(2, 0), mode="nearest") * scale
    hxx = ndimage.gaussian_filter(gray, sigma, order=(0, 2), mode="nearest") * scale
    hxy = ndimage.gaussian_filter(gray, sigma, order=(1, 1), mode="nearest") * scale
    half_trace = (hxx + hyy) / 2
    root = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    first, second = half_trace + root, half_trace - root
    swap = np.abs(first) < np.abs(second)
    return np.where(swap, first, second), np.where(swap, second, first)


def hessian_scale(eigenvalues, valid=None):
    """Frangi's default ``c``: half the largest Hessian norm over all given scales."""
    largest = 0.0
    for l1, l2 in eigenvalues:
        norm = np.sqrt(l1 * l1 + l2 * l2)
        if valid is not None:
            norm = norm[valid]
        if norm.size:
            largest = max(largest, float(norm.max()))
    return 0.5 * largest


def vesselness(eigenvalues, *, beta=0.5, c, dark=True):
    """Frangi vesselness from per-scale (l1, l2), maximum over scales, 0-1."""
    out = np.zeros(eigenvalues[0][0].shape, dtype=np.float32)
    if not c > 0:
        return out
    for l1, l2 in eigenvalues:
        safe = np.where(l2 == 0, 1e-12, l2)
        blobness = (l1 / safe) ** 2
        strength = l1 * l1 + l2 * l2
        value = np.exp(-blobness / (2 * beta * beta)) * (1 - np.exp(-strength / (2 * c * c)))
        value = np.where(l2 > 0 if dark else l2 < 0, value, 0.0)
        out = np.maximum(out, value.astype(np.float32))
    return out


def frangi(gray, sigmas=VESSEL_SIGMAS, *, beta=0.5, c=None, dark=True, ignore=None):
    """Multi-scale Frangi vesselness (Frangi et al. 1998) built from scipy filters.

    Lights tubes about 3.5 x sigma wide; ``dark`` for dark tubes on a bright
    background. ``c`` defaults to half the largest Hessian norm outside
    ``ignore``. Pass a cleaned frame; the response is zero on ``ignore``.
    """
    eigenvalues = [hessian_eigenvalues(gray, sigma) for sigma in sigmas]
    valid = None if ignore is None else ~ignore
    if c is None:
        c = hessian_scale(eigenvalues, valid)
    out = vesselness(eigenvalues, beta=beta, c=c, dark=dark)
    return out if ignore is None else np.where(ignore, 0.0, out).astype(np.float32)


def vessel_mask(response, *, threshold=0.15, min_pixels=300, exclude=None):
    """Vessel pixels: Frangi response at or above ``threshold``, minus specks and ``exclude``."""
    mask = np.asarray(response) >= threshold
    if exclude is not None:
        mask &= ~exclude
    labels, count = label_pieces(mask)
    if count == 0:
        return mask
    keep = np.bincount(labels.ravel()) >= min_pixels
    keep[0] = False
    return keep[labels]


# --- Phase-1 channels ---------------------------------------------------------

def block_reduce(array, factor, reduce):
    """``array`` reduced over ``factor`` x ``factor`` blocks (the ragged edge is dropped)."""
    if factor == 1:
        return np.asarray(array)
    height, width = (dimension // factor * factor for dimension in np.shape(array))
    blocks = np.asarray(array)[:height, :width].reshape(height // factor, factor,
                                                        width // factor, factor)
    return reduce(blocks, axis=(1, 3))


def dye_scores(cleans, ignores, *, sigmas=VESSEL_SIGMAS, downsample=2, beta=0.5):
    """Mean Frangi vesselness of each frame, with one ``c`` shared by all frames.

    Frames whose vessels hold contrast dye score high. Sharing ``c`` keeps
    frames comparable; ``downsample`` makes it cheap (vessels are wide).
    """
    smalls = [block_reduce(np.asarray(clean, dtype=np.float32), downsample, np.mean)
              for clean in cleans]
    valids = [~block_reduce(ignore, downsample, np.any) for ignore in ignores]
    eigenvalues = [[hessian_eigenvalues(small, sigma / downsample) for sigma in sigmas]
                   for small in smalls]
    c = max(hessian_scale(frame, valid) for frame, valid in zip(eigenvalues, valids))
    scores = []
    for frame, valid in zip(eigenvalues, valids):
        response = vesselness(frame, beta=beta, c=c)[valid]
        scores.append(float(response.mean()) if response.size else 0.0)
    return scores


def undyed_frames(scores, *, tolerance=0.5, floor=0.01):
    """Indices of frames scoring at most (1 + ``tolerance``) x the lowest score + ``floor``."""
    if not scores:
        raise ValueError("undyed_frames needs at least one score")
    limit = min(scores) * (1 + tolerance) + floor
    return [index for index, score in enumerate(scores) if score <= limit]


def difference_channel(cleans, ignores, frames=None):
    """Each cleaned frame minus the per-pixel median of ``frames`` (default all).

    Pass the undyed frames, so dye arriving or leaving does not light up as
    motion. Zero on ignored pixels.
    """
    stack = np.stack([np.asarray(clean, dtype=np.float32) for clean in cleans])
    frames = list(range(len(stack))) if frames is None else list(frames)
    if not frames:
        raise ValueError("the median needs at least one frame")
    reference = np.median(stack[frames], axis=0)
    return [np.where(ignore, 0.0, clean - reference).astype(np.float32)
            for clean, ignore in zip(stack, ignores)]


def flat_channel(clean, ignore=None, *, sigma=60.0):
    """Background flattening of a cleaned frame: pixel / its Gaussian blur, scaled to mean 0.5.

    The frame edge and overlays were refilled before the blur, so their
    pixels do not leak into the background estimate; ignored pixels read 0.5.
    """
    clean = np.asarray(clean, dtype=np.float32)
    out = np.clip(0.5 * clean / np.maximum(gaussian(clean, sigma), 1e-3), 0.0, 1.0)
    if ignore is not None:
        out = np.where(ignore, 0.5, out)
    return out.astype(np.float32)


# --- One case -----------------------------------------------------------------

def case_structures(case, *, static=None, margin=EDGE_MARGIN, cursor=CURSOR, wire=None,
                    catheter=None, dye_tolerance=0.5, dye_floor=0.01):
    """Ignore masks, cleaned frames, dye scores, catheter, wire masks and tip of a raw case.

    ``static`` is the fixed-overlay mask; ``wire`` and ``catheter`` override
    ``WIRE`` / ``CATHETER`` options. The goal's wire mask comes from the
    unmarked goal alone (it is a separate frame, so no recurrence check);
    the tip is found in the newest history frame.
    """
    goal_gray = gray_array(case["goal_raw"])
    history_gray = [gray_array(frame) for frame in case["history"]]
    options = {"static": static, "margin": margin, "cursor": cursor}
    goal_ignore = ignore_mask(goal_gray, **options)
    history_ignore = [ignore_mask(gray, **options) for gray in history_gray]
    goal_clean = clean_frame(goal_gray, goal_ignore)
    history_clean = [clean_frame(gray, ignore) for gray, ignore in zip(history_gray, history_ignore)]
    scores = dye_scores(history_clean, history_ignore)
    undyed = undyed_frames(scores, tolerance=dye_tolerance, floor=dye_floor)
    tube = catheter_mask([history_clean[k] for k in undyed], [history_ignore[k] for k in undyed],
                         catheter)
    history_wire = wire_masks(history_clean, history_ignore, catheter=tube, options=wire)
    goal_wire = wire_masks([goal_clean], [goal_ignore], catheter=tube, temporal=False,
                           options=wire)[0]
    max_gap = merged_options(WIRE, wire)["max_gap"]
    tip, tip_kind = wire_tip(history_wire[-1]["wire"], anchor=tube, max_gap=max_gap)
    return {
        "goal_gray": goal_gray, "goal_ignore": goal_ignore, "goal_clean": goal_clean,
        "history_gray": history_gray, "history_ignore": history_ignore,
        "history_clean": history_clean,
        "marking": annotation_mask(case["goal"], case["goal_raw"]),
        "dye_scores": scores, "undyed": undyed, "catheter": tube,
        "history_wire": history_wire, "goal_wire": goal_wire,
        "tip": tip, "tip_kind": tip_kind,
    }

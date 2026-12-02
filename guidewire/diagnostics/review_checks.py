"""Checks proposed in ``docs/grp1/PREPROCESSING_PHASE1_REVIEW.md`` section 7.

Shown in ``notebooks/preprocessing_phase_2.ipynb``; ``tests/test_review_checks.py``
checks this module on invented inputs. Real images, masks and hand marks stay
on Perlmutter. Phase 1 (``frame_structures``, ``realistic_edits``) and the
explorations (``structure_explorations``) are unchanged and are the baselines.

Points are (x, y) in original pixels. Marks are ordered tip first.
"""

import math

import numpy as np
from scipy import ndimage

from guidewire.diagnostics import frame_structures as fs
from guidewire.diagnostics import structure_explorations as ex
from guidewire.diagnostics.image_probes import (
    dilate, gray_array, image_array, rgb_array, shift, to_image,
)
from guidewire.diagnostics.realistic_edits import soft_window


def wilson_interval(held, count, z=1.96):
    """95% Wilson interval for ``held`` of ``count``; unlike a bootstrap it stays open at 100%."""
    if not 0 <= held <= count or count == 0:
        raise ValueError("need 0 <= held <= count and count > 0")
    share = held / count
    scale = 1 + z * z / count
    centre = (share + z * z / (2 * count)) / scale
    half = z * math.sqrt(share * (1 - share) / count + z * z / (4 * count * count)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


# --- Overlays -----------------------------------------------------------------

def icon_shift(gray, reference, mask, *, radius=4, sigma=2.0):
    """((dx, dy), correlation): the integer shift that best moves ``reference`` onto ``gray``.

    Only the fine detail under ``mask`` (the overlay boxes) is compared.
    """
    frame, base = fs.grain(gray, sigma), fs.grain(reference, sigma)
    inside = np.asarray(mask, dtype=bool) & ~fs.edge_mask(base.shape, radius)
    ys, xs = np.nonzero(inside)
    if len(ys) < 2:
        raise ValueError("mask holds too few pixels")
    target = base[ys, xs] - base[ys, xs].mean()
    best, offset = -math.inf, (0, 0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            value = frame[ys + dy, xs + dx]
            value = value - value.mean()
            norm = math.sqrt(float((value ** 2).sum()) * float((target ** 2).sum()))
            score = float((value * target).sum()) / norm if norm else 0.0
            # Ties keep the smaller shift, so a flat frame reads as unshifted.
            if score > best or (score == best and abs(dx) + abs(dy) < sum(map(abs, offset))):
                best, offset = score, (dx, dy)
    return offset, best


# --- Dye audit ----------------------------------------------------------------

def dye_pixels(clean, ignore, *, c, cutoff=0.15, downsample=2):
    """The full-size mask of the pixels that ``structure_explorations.dye_area`` counts."""
    small = fs.block_reduce(np.asarray(clean, dtype=np.float32), downsample, np.mean)
    valid = ~fs.block_reduce(ignore, downsample, np.any)
    eigenvalues = [fs.hessian_eigenvalues(small, sigma / downsample) for sigma in fs.VESSEL_SIGMAS]
    counted = (fs.vesselness(eigenvalues, c=c) >= cutoff) & valid
    grown = np.repeat(np.repeat(counted, downsample, axis=0), downsample, axis=1)
    out = np.zeros(np.shape(clean), dtype=bool)
    out[:grown.shape[0], :grown.shape[1]] = grown
    return out


def low_middle_high(scores):
    """Indices of the lowest, the middle and the highest of at least three scores."""
    if len(scores) < 3:
        raise ValueError("need at least three scores")
    order = np.argsort(scores, kind="stable")
    return int(order[0]), int(order[len(order) // 2]), int(order[-1])


def order_agreement(scores, judged, ambiguous=()):
    """(agreeing, compared) pairs between scores and a least-to-most-dyed ordering.

    ``judged`` lists indices of ``scores``; pairs with an ``ambiguous`` index are skipped.
    """
    judged = [index for index in judged if index not in ambiguous]
    pairs = [(a, b) for i, a in enumerate(judged) for b in judged[i + 1:]]
    return sum(scores[a] < scores[b] for a, b in pairs), len(pairs)


# --- Hand marks against masks -------------------------------------------------

def polyline(points, step=1.0):
    """Points every ``step`` px or closer along the marked line, as float (x, y) rows."""
    points = [tuple(map(float, point)) for point in points]
    if not points:
        raise ValueError("a mark needs at least the tip")
    rows = [points[0]]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        count = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / step)))
        rows += [(x0 + (x1 - x0) * k / count, y0 + (y1 - y0) * k / count)
                 for k in range(1, count + 1)]
    return np.array(rows)


def near_mark(shape, points, tolerance):
    """Pixels within ``tolerance`` px of the marked line."""
    rows = np.rint(polyline(points)).astype(int)
    inside = ((rows[:, 0] >= 0) & (rows[:, 0] < shape[1])
              & (rows[:, 1] >= 0) & (rows[:, 1] < shape[0]))
    line = np.zeros(shape, dtype=bool)
    line[rows[inside, 1], rows[inside, 0]] = True
    if not line.any():
        return line
    return ndimage.distance_transform_edt(~line) <= tolerance


def mark_coverage(mask, points, tolerance=8):
    """Share of the marked line that lies within ``tolerance`` px of ``mask``."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    distance = ndimage.distance_transform_edt(~mask)
    rows = np.rint(polyline(points)).astype(int)
    xs = np.clip(rows[:, 0], 0, mask.shape[1] - 1)
    ys = np.clip(rows[:, 1], 0, mask.shape[0] - 1)
    return float((distance[ys, xs] <= tolerance).mean())


def verified_wire(mask, points, *, tolerance=8, min_coverage=0.5):
    """The part of ``mask`` on the hand-marked wire; ValueError when the gate fails.

    Every edit must go through this gate. It needs at least two marked points
    and a mask that follows at least ``min_coverage`` of the marked line.
    """
    if len(points) < 2:
        raise ValueError("gate: the mark has no wire, only a tip or nothing")
    coverage = mark_coverage(mask, points, tolerance)
    if coverage < min_coverage:
        raise ValueError("gate: the mask follows {:.0%} of the marked wire".format(coverage))
    kept = np.asarray(mask, dtype=bool) & near_mark(np.shape(mask), points, tolerance)
    if not kept.any():
        raise ValueError("gate: no mask pixel lies on the marked wire")
    return kept


def classify_tip(tip, ends, wire, points, *, near=25, tolerance=10, min_coverage=0.5):
    """"missing", "right", "wrong end", "past or short of tip" or "wrong structure".

    A wrong end is a piece whose other end is at the marked tip. A trace that
    follows the marked wire but ends elsewhere is past or short of the tip.
    """
    if tip is None:
        return "missing"
    x, y = points[0]
    if math.hypot(tip[0] - x, tip[1] - y) <= near:
        return "right"
    if any(math.hypot(end[0] - x, end[1] - y) <= near for end in ends):
        return "wrong end"
    if mark_coverage(wire, points, tolerance) >= min_coverage:
        return "past or short of tip"
    return "wrong structure"


def marked_piece_rank(labels, ranking, points, *, tolerance=8):
    """1-based rank of the piece holding most of the marked line's pixels, or None."""
    owners = labels[near_mark(labels.shape, points, tolerance)]
    owners = owners[owners > 0]
    if owners.size == 0:
        return None
    marked = int(np.argmax(np.bincount(owners)))
    return next(rank for rank, piece in enumerate(ranking, 1) if piece["label"] == marked)


def tophat_contrast(response, points, ignore, *, tolerance=4, quantile=0.99):
    """Mean response along the marked wire over a background ``quantile`` of the response.

    The wire value is the largest response within ``tolerance`` px of each
    line sample, so a mark a few pixels off still reads the wire.
    """
    peak = ndimage.maximum_filter(np.where(ignore, 0.0, response), size=2 * tolerance + 1)
    rows = np.rint(polyline(points)).astype(int)
    xs = np.clip(rows[:, 0], 0, response.shape[1] - 1)
    ys = np.clip(rows[:, 1], 0, response.shape[0] - 1)
    background = response[~near_mark(response.shape, points, 3 * tolerance) & ~ignore]
    level = float(np.quantile(background, quantile)) if background.size else 0.0
    return float(peak[ys, xs].mean()) / level if level > 0 else math.nan


# --- End selection by a clean stop --------------------------------------------

def continuation(response, piece, end, ignore, *, start=6, reach=48, cone=30.0, rays=13):
    """Strongest mean response along a ray leaving ``piece`` at ``end``.

    Samples run ``start``-``reach`` px out, within ``cone`` degrees of the
    outward direction. A wire that leaves the usable frame has no valid ray;
    it continues out of view, so the value is then infinite.
    """
    dx, dy = ex.end_direction(piece, end)
    heading = math.atan2(dy, dx)
    peak = ndimage.maximum_filter(response, size=3)
    steps = np.arange(start, reach + 1)
    height, width = response.shape
    best = None
    for turn in np.radians(np.linspace(-cone, cone, rays)):
        xs = np.rint(end[0] + steps * math.cos(heading + turn)).astype(int)
        ys = np.rint(end[1] + steps * math.sin(heading + turn)).astype(int)
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        xs, ys = xs[inside], ys[inside]
        usable = ~ignore[ys, xs]
        if usable.sum() < len(steps) / 2:
            continue
        value = float(peak[ys[usable], xs[usable]].mean())
        best = value if best is None else max(best, value)
    return math.inf if best is None else best


def clean_stop_tip(response, seed, ignore, *, min_ratio=1.25):
    """(tip, kind, values): the end of ``seed`` with the weaker continuation is the tip.

    The proximal end is the one with a faint continuation of the wire. If the
    two differ by less than ``min_ratio`` the end farther from the image
    border is used, as in ``frame_structures.wire_tip``, with kind "border".
    """
    ends = ex.piece_ends(seed)
    values = [continuation(response, seed, end, ignore) for end in ends]
    low, high = sorted(values)
    if high > min_ratio * low:
        return ends[int(np.argmin(values))], "clean stop", values
    height, width = np.shape(seed)
    inset = [min(x, y, width - 1 - x, height - 1 - y) for x, y in ends]
    return ends[int(np.argmax(inset))], "border", values


def mask_ends(wire, tip, *, grow=6):
    """The two ends of the part of ``wire`` holding ``tip``, gaps up to 2 x ``grow`` bridged."""
    region = dilate(np.asarray(wire, dtype=bool), grow)
    labels, _ = fs.label_pieces(region)
    label = labels[int(tip[1]), int(tip[0])]
    if label == 0:
        raise ValueError("tip is not on the wire")
    return ex.piece_ends(labels == label)


# --- Edits --------------------------------------------------------------------

def feathered_edit(gray, wire, mode, rng, *, strength=1.0, ignore=None, feather=1.0, along=4.0):
    """Gray array with the wire faded or darkened under a soft-edged mask.

    The darkness is averaged along the wire (Gaussian ``along`` px, wire
    pixels only), so "darken" does not amplify noise pixel by pixel. Nothing
    changes farther than 3 px from ``wire`` or inside ``ignore``.
    """
    if mode not in ("fade", "darken"):
        raise ValueError("mode must be fade or darken")
    if not (math.isfinite(strength) and strength >= 0):
        raise ValueError("strength must be finite and non-negative")
    gray = np.asarray(gray, dtype=np.float32)
    wire = np.asarray(wire, dtype=bool)
    ignore = np.zeros(gray.shape, dtype=bool) if ignore is None else ignore
    wire = wire & ~ignore
    if not wire.any():
        return gray.copy()
    support = dilate(wire, 3) & ~ignore
    alpha = np.where(support, fs.gaussian(dilate(wire, 1).astype(np.float32), feather), 0.0)
    if mode == "fade":
        target = fs.realistic_fill(gray, support, rng, ignore=ignore)
        out = gray + strength * alpha * (target - gray)
    else:
        darkness = np.where(wire, np.maximum(fs.smooth_fill(gray, support | ignore) - gray, 0.0), 0.0)
        weight = fs.gaussian(wire.astype(np.float32), along)
        level = fs.gaussian(darkness, along) / np.maximum(weight, 1e-3)
        out = gray - strength * alpha * level
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# --- Transplant ---------------------------------------------------------------

def align_anatomy(recipient, donor, center, *, half=96, radius=40, step=2, exclude=None,
                  donor_exclude=None):
    """((dx, dy), correlation): recipient pixel (x, y) matches donor pixel (x + dx, y + dy).

    Weighted normalized correlation of band-passed frames in a square around
    ``center``, on a ``step`` px grid. Excluded pixels (wire, overlays) of
    either frame do not count. Returns ((0, 0), nan) without enough overlap.
    """
    def band(gray):
        return fs.gaussian(gray, 2.0) - fs.gaussian(gray, 16.0)

    first, second = band(recipient), band(donor)
    height, width = first.shape
    free = np.ones(first.shape, dtype=bool) if exclude is None else ~exclude
    donor_free = np.ones(second.shape, dtype=bool) if donor_exclude is None else ~donor_exclude
    cx, cy = (int(math.floor(value + 0.5)) for value in center)
    yy, xx = np.mgrid[max(0, cy - half):min(height, cy + half):step,
                      max(0, cx - half):min(width, cx + half):step]
    ys, xs = yy.ravel(), xx.ravel()
    keep = free[ys, xs]
    ys, xs = ys[keep], xs[keep]
    best, offset = -math.inf, (0, 0)
    for dy in range(-radius, radius + 1, step):
        for dx in range(-radius, radius + 1, step):
            inside = ((ys + dy >= 0) & (ys + dy < height) & (xs + dx >= 0) & (xs + dx < width))
            y, x = ys[inside], xs[inside]
            usable = donor_free[y + dy, x + dx]
            y, x = y[usable], x[usable]
            # A shift that keeps few pixels could win by chance.
            if len(y) < 0.5 * max(len(ys), 1) or len(y) < 50:
                continue
            a, b = first[y, x], second[y + dy, x + dx]
            a, b = a - a.mean(), b - b.mean()
            norm = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
            score = float((a * b).sum()) / norm if norm else 0.0
            if score > best:
                best, offset = score, (dx, dy)
    return (offset, best) if math.isfinite(best) else ((0, 0), math.nan)


def move_donor(donor_gray, donor_wire, donor_ignore, offset):
    """Donor arrays moved by the ``align_anatomy`` offset; vacated pixels become ignored."""
    dx, dy = offset
    inside = shift(np.ones(np.shape(donor_gray), dtype=bool), -dy, -dx)
    return (shift(np.asarray(donor_gray, dtype=np.float32), -dy, -dx),
            shift(np.asarray(donor_wire, dtype=bool), -dy, -dx),
            shift(np.asarray(donor_ignore, dtype=bool), -dy, -dx) | ~inside)


# --- Occlusion ----------------------------------------------------------------

def texture_source(gray, box, *, avoid, sigma=3.0, search=3, step=8):
    """Top-left (left, top) of a same-size patch whose grain is closest to the box surroundings.

    Candidates lie within ``search`` patch sizes, do not overlap ``box`` and
    hold no ``avoid`` pixel. Returns None when there is none.
    """
    left, top, right, bottom = box
    patch_w, patch_h = right - left, bottom - top
    height, width = gray.shape
    coarse = fs.grain(gray, sigma)
    ring = np.zeros(gray.shape, dtype=bool)
    ring[max(0, top - patch_h // 2):bottom + patch_h // 2,
         max(0, left - patch_w // 2):right + patch_w // 2] = True
    ring[top:bottom, left:right] = False
    ring &= ~avoid
    if not ring.any():
        return None
    target = float(coarse[ring].std())
    best, source = math.inf, None
    for y in range(max(0, top - search * patch_h), min(height - patch_h, top + search * patch_h) + 1, step):
        for x in range(max(0, left - search * patch_w), min(width - patch_w, left + search * patch_w) + 1, step):
            if abs(x - left) < patch_w and abs(y - top) < patch_h:
                continue
            region = (slice(y, y + patch_h), slice(x, x + patch_w))
            if avoid[region].any():
                continue
            difference = abs(float(coarse[region].std()) - target)
            if difference < best:
                best, source = difference, (x, y)
    return source


def occlude_textured(image, box, *, avoid, reference=None, feather=16.0, sigma=None,
                     grain_sigma=3.0, source=None):
    """``image`` with ``box`` replaced by a local blur plus real grain from nearby.

    Unlike ``realistic_edits.occlude`` the grain is copied from a textured
    region of the same frame, so coarse grain is kept. ``reference`` (the
    unmarked goal) supplies the gray for the marked goal. Raises ValueError
    when no grain source is free of ``avoid`` pixels.
    """
    gray = gray_array(image if reference is None else reference)
    left, top, right, bottom = box
    if not (0 <= left < right <= gray.shape[1] and 0 <= top < bottom <= gray.shape[0]):
        raise ValueError("box must be non-empty and inside the image")
    source = texture_source(gray, box, avoid=avoid) if source is None else source
    if source is None:
        raise ValueError("no free textured region near the box")
    sigma = (right - left) / 6.0 if sigma is None else sigma
    x, y = source
    patch_h, patch_w = bottom - top, right - left
    texture = fs.grain(gray, grain_sigma)[y:y + patch_h, x:x + patch_w]
    fill = fs.gaussian(gray, sigma)[top:bottom, left:right] + texture
    alpha = soft_window(patch_h, patch_w, feather)
    array = image_array(image).copy()
    patch = array[top:bottom, left:right]
    if patch.ndim == 3:
        alpha, fill = alpha[..., None], fill[..., None]
    array[top:bottom, left:right] = (1 - alpha) * patch + alpha * fill
    return to_image(np.clip(array, 0.0, 1.0))


OCCLUSION_PARTS = ("marking", "anatomy", "both")


def occlude_part(case, box, part, *, avoids, goal_avoid, marking):
    """Copy of ``case`` with the marking, the anatomy or both hidden in ``box``.

    - marking: the marked goal shows the unmarked pixels in ``box``; nothing
      else changes.
    - anatomy: all seven images are occluded and the marking is put back.
    - both: all seven images are occluded.

    ``avoids`` holds one mask per history frame and ``goal_avoid`` one for
    the goal: pixels that may not supply grain.
    """
    if part not in OCCLUSION_PARTS:
        raise ValueError("part must be one of {}".format(OCCLUSION_PARTS))
    left, top, right, bottom = box
    edited = dict(case)
    if part == "marking":
        goal = rgb_array(case["goal"]).copy()
        goal[top:bottom, left:right] = rgb_array(case["goal_raw"])[top:bottom, left:right]
        edited["goal"] = to_image(goal)
        return edited
    edited["history"] = [occlude_textured(frame, box, avoid=avoid)
                         for frame, avoid in zip(case["history"], avoids)]
    edited["goal_raw"] = occlude_textured(case["goal_raw"], box, avoid=goal_avoid)
    goal = rgb_array(occlude_textured(case["goal"], box, avoid=goal_avoid,
                                      reference=case["goal_raw"])).copy()
    if part == "anatomy":
        goal[marking] = rgb_array(case["goal"])[marking]
    edited["goal"] = to_image(goal)
    return edited


def control_boxes(shape, patch, *, avoid, rng, count=3, stride=16):
    """Up to ``count`` random ``patch`` boxes that hold no ``avoid`` pixel and do not overlap."""
    height, width = shape
    boxes = [(x, y, x + patch, y + patch) for y in range(0, height - patch + 1, stride)
             for x in range(0, width - patch + 1, stride)
             if not avoid[y:y + patch, x:x + patch].any()]
    rng.shuffle(boxes)
    chosen = []
    for box in boxes:
        if all(abs(box[0] - other[0]) >= patch or abs(box[1] - other[1]) >= patch
               for other in chosen):
            chosen.append(box)
            if len(chosen) == count:
                break
    return chosen


# --- Matched control crops ----------------------------------------------------

def matched_centers(goal_xy, wire, contents, *, crop, tolerances, distance_tolerance=8.0,
                    count=3, min_separation=None, spacing=32, rng):
    """Crop centres that match the goal crop's wire distance and contents.

    ``contents`` maps names to per-pixel arrays (for example the vessel mask,
    the dye mask and the gray level); a centre's crop mean must be within
    ``tolerances[name]`` of the goal crop's. Crops lie fully inside the frame
    and centres are at least ``min_separation`` px (default ``crop``) from
    the goal. Returns ([(x, y), ...], goal values, qualifying pixel count).
    """
    wire = np.asarray(wire, dtype=bool)
    if not wire.any():
        raise ValueError("matched_centers needs a wire mask")
    if set(contents) != set(tolerances):
        raise ValueError("contents and tolerances must have the same names")
    height, width = wire.shape
    half = crop // 2
    if 2 * half >= min(height, width):
        raise ValueError("the crop leaves no centre inside the frame")
    gx, gy = (int(math.floor(value + 0.5)) for value in goal_xy)
    distance = ndimage.distance_transform_edt(~wire)
    goal_values = {"wire distance": float(distance[gy, gx])}
    allowed = np.zeros(wire.shape, dtype=bool)
    allowed[half:height - half, half:width - half] = True
    allowed &= np.abs(distance - distance[gy, gx]) <= distance_tolerance
    for name, array in contents.items():
        means = ndimage.uniform_filter(np.asarray(array, dtype=np.float32), size=crop, mode="nearest")
        goal_values[name] = float(means[gy, gx])
        allowed &= np.abs(means - means[gy, gx]) <= tolerances[name]
    ys, xs = np.nonzero(allowed)
    far = np.hypot(xs - gx, ys - gy) >= (crop if min_separation is None else min_separation)
    points = list(zip(xs[far].tolist(), ys[far].tolist()))
    qualifying = len(points)
    rng.shuffle(points)
    chosen = []
    for point in points:
        if all(math.dist(point, other) >= spacing for other in chosen):
            chosen.append(point)
            if len(chosen) == count:
                break
    return chosen, goal_values, qualifying

"""Follow-ups to the phase-1 preprocessing hypotheses 1-4.

Shown in ``notebooks/preprocessing_explorations.ipynb``;
``tests/test_structure_explorations.py`` checks this module on invented
inputs. Phase 1 (``frame_structures``) is unchanged and is the baseline here.
Real images, masks and hand marks stay on Perlmutter.

- H1: whole-overlay boxes and the width of the dark frame edge.
- H2: a calibrated dye score, two-sided tubes, wire pieces ranked by contrast,
  directional gap bridging, and tip motion checked against depth.
- H3: Frangi variants (scale, ``c``, hysteresis, dyed minus undyed).
- H4: hand marks, tip errors and crop coverage.

Masks are heuristics. Only hand marks are treated as reference positions.
"""

import csv
import math
from pathlib import Path
import random

import numpy as np
from scipy import ndimage

from guidewire.diagnostics import frame_structures as fs
from guidewire.diagnostics.image_probes import dilate, drop_small_components

# ``high``/``low`` are shares of the frame's 99.9th-percentile top-hat.
RELATIVE_WIRE = {"high": 0.45, "low": 0.20, "faint_high": 0.16, "faint_low": 0.08,
                 "min_contrast": 0.02, "width_range": (2.0, 6.0), "min_length": 20.0,
                 "min_elongation": 4.0, "faint_length": 10.0, "faint_elongation": 2.0,
                 "recur_radius": 8, "min_support": 1}
MARK_FIELDS = ("position", "role", "points")


# --- H1: overlays and the frame edge ------------------------------------------

def overlay_boxes(static, edge, *, join=8, min_pixels=30, pad=6, max_share=0.03):
    """Padded (left, top, right, bottom) boxes around static pieces off the frame edge.

    Pieces within about 2 x ``join`` px share a box. Returns (boxes, dropped);
    a box over ``max_share`` of the frame is dropped, since no overlay is that
    large and one merged piece must not blank the anatomy.
    """
    core = np.asarray(static, dtype=bool) & ~edge
    height, width = core.shape
    labels, _ = fs.label_pieces(dilate(core, join))
    boxes, dropped = [], []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        ys, xs = np.nonzero(core[box] & (labels[box] == index))
        if len(ys) < min_pixels:
            continue
        top, left = box[0].start + int(ys.min()), box[1].start + int(xs.min())
        bottom, right = box[0].start + int(ys.max()) + 1, box[1].start + int(xs.max()) + 1
        padded = (max(0, left - pad), max(0, top - pad),
                  min(width, right + pad), min(height, bottom + pad))
        area = (padded[2] - padded[0]) * (padded[3] - padded[1])
        (dropped if area > max_share * core.size else boxes).append(padded)
    return boxes, dropped


def box_mask(shape, boxes):
    """True inside any (left, top, right, bottom) box."""
    mask = np.zeros(shape, dtype=bool)
    for left, top, right, bottom in boxes:
        mask[top:bottom, left:right] = True
    return mask


def edge_band_widths(frame, *, plateau=(60, 120), level=0.9):
    """Width in px of the dark band on each side of ``frame`` (for example a mean frame).

    Each side's profile is the median gray per distance from that side. The
    band ends where the profile stays at or above ``level`` x its median over
    the ``plateau`` distances.
    """
    frame = np.asarray(frame, dtype=np.float64)
    start, stop = plateau
    if stop > min(frame.shape):
        raise ValueError("plateau does not fit the frame")
    columns, rows = np.median(frame, axis=0), np.median(frame, axis=1)
    profiles = {"left": columns, "right": columns[::-1], "top": rows, "bottom": rows[::-1]}
    widths = {}
    for side, profile in profiles.items():
        below = np.flatnonzero(profile[:start] < level * np.median(profile[start:stop]))
        widths[side] = int(below[-1]) + 1 if below.size else 0
    return widths


def ring_leftover(response, overlay, ignore, *, width=12, quantile=0.999):
    """(near, elsewhere) response quantiles: a ring around ``overlay`` against the rest.

    Only pixels outside ``ignore`` count. A complete overlay mask makes the
    two similar; an empty region gives NaN.
    """
    ring = dilate(overlay, width) & ~ignore
    rest = ~dilate(overlay, width) & ~ignore

    def value(mask):
        return float(np.quantile(response[mask], quantile)) if mask.any() else math.nan

    return value(ring), value(rest)


# --- H2: dye score ------------------------------------------------------------

def _small(clean, ignore, sigmas, downsample):
    small = fs.block_reduce(np.asarray(clean, dtype=np.float32), downsample, np.mean)
    valid = ~fs.block_reduce(ignore, downsample, np.any)
    return [fs.hessian_eigenvalues(small, sigma / downsample) for sigma in sigmas], valid


def quantile_c(eigenvalues, valid=None, quantile=0.995):
    """Frangi ``c`` from a Hessian-norm quantile instead of the single largest norm."""
    norm = np.max([np.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues], axis=0)
    values = norm if valid is None else norm[valid]
    return 0.5 * float(np.quantile(values, quantile)) if values.size else 0.0


def dye_c(clean, ignore, *, sigmas=fs.VESSEL_SIGMAS, downsample=2, quantile=0.995):
    """One frame's ``c``; use the median over many training frames as the fixed ``c``."""
    return quantile_c(*_small(clean, ignore, sigmas, downsample), quantile)


def dye_area(clean, ignore, *, c, cutoff=0.15, sigmas=fs.VESSEL_SIGMAS, downsample=2):
    """Share of usable pixels whose vesselness is at least ``cutoff``, at a fixed ``c``."""
    eigenvalues, valid = _small(clean, ignore, sigmas, downsample)
    if not valid.any():
        return 0.0
    return float((fs.vesselness(eigenvalues, c=c)[valid] >= cutoff).mean())


def otsu(values, bins=64):
    """(threshold, separation): Otsu's split and its between / total variance ratio.

    The ratio is 0-1. A single flat or Gaussian-like group also scores about
    0.6-0.75, so look at the histogram before trusting the threshold.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2 or values.max() <= values.min():
        return float(values.max()) if values.size else 0.0, 0.0
    edges = np.linspace(values.min(), values.max(), bins + 1)
    best, threshold = -1.0, float(edges[1])
    for edge in edges[1:-1]:
        low, high = values[values < edge], values[values >= edge]
        if low.size == 0 or high.size == 0:
            continue
        between = low.size * high.size * (high.mean() - low.mean()) ** 2 / values.size ** 2
        if between > best:
            best, threshold = between, float(edge)
    return threshold, float(max(best, 0.0) / values.var())


# --- H2: two-sided tubes ------------------------------------------------------

def two_sided_pieces(gray, mask, *, sigma=4.0, gap=4.0, balance=0.5, min_share=0.7,
                     max_width_variation=0.35):
    """Pieces of ``mask`` that are darker than both sides, at a steady width.

    At each medial pixel the gray is sampled across the tube, half a width
    plus ``gap`` px out on both sides. A one-sided edge (bone, rib) is
    brighter on one side only. A piece stays when the weaker rise is at least
    ``balance`` x the stronger one on ``min_share`` of its medial pixels and
    its width varies by at most ``max_width_variation`` (std / mean).
    """
    gray = np.asarray(gray, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    labels, count = fs.label_pieces(mask)
    if count == 0:
        return mask.copy()
    hyy = ndimage.gaussian_filter(gray, sigma, order=(2, 0), mode="nearest")
    hxx = ndimage.gaussian_filter(gray, sigma, order=(0, 2), mode="nearest")
    hxy = ndimage.gaussian_filter(gray, sigma, order=(1, 1), mode="nearest")
    # A dark tube curves up most across itself.
    angle = 0.5 * np.arctan2(2 * hxy, hxx - hyy)
    distance = ndimage.distance_transform_edt(mask)
    crest = mask & (distance >= ndimage.maximum_filter(distance, size=3))
    smooth = fs.gaussian(gray, 1.0)
    ys, xs = np.nonzero(crest)
    offset = distance[ys, xs] + gap
    nx, ny = np.cos(angle[ys, xs]), np.sin(angle[ys, xs])
    center = smooth[ys, xs]

    def rise(sign):
        points = [ys + sign * offset * ny, xs + sign * offset * nx]
        return ndimage.map_coordinates(smooth, points, order=1, mode="nearest") - center

    first, second = rise(1), rise(-1)
    weaker, stronger = np.minimum(first, second), np.maximum(first, second)
    paired = (weaker > 0) & (weaker >= balance * stronger)
    owner, widths = labels[ys, xs], distance[ys, xs]
    keep = np.zeros(count + 1, dtype=bool)
    for label in range(1, count + 1):
        own = owner == label
        if own.any():
            variation = float(widths[own].std() / max(widths[own].mean(), 1e-6))
            keep[label] = paired[own].mean() >= min_share and variation <= max_width_variation
    return keep[labels]


# --- H2: wire pieces ranked by contrast ---------------------------------------

def relative_stages(cleans, ignores, options=None):
    """Per frame: top-hat response, ``thin``, ``recurring`` and ``faint`` pieces.

    Thresholds are shares of the frame's 99.9th-percentile response. ``faint``
    holds weaker, shorter pieces, used only to continue an already chosen wire.
    """
    o = fs.merged_options(RELATIVE_WIRE, options)
    stages = []
    for clean, ignore in zip(cleans, ignores):
        response = fs.wire_response(clean, ignore)
        values = response[~ignore]
        top = float(np.quantile(values, 0.999)) if values.size else 0.0

        def pieces(low, high, length, elongation):
            mask = fs.hysteresis(response, max(low * top, o["min_contrast"] / 2),
                                 max(high * top, o["min_contrast"]))
            return fs.select_pieces(mask, width_range=o["width_range"], min_length=length,
                                    min_elongation=elongation)

        stages.append({"response": response,
                       "thin": pieces(o["low"], o["high"], o["min_length"], o["min_elongation"]),
                       "faint": pieces(o["faint_low"], o["faint_high"], o["faint_length"],
                                       o["faint_elongation"])})
    recurring = fs.keep_recurring([stage["thin"] for stage in stages], radius=o["recur_radius"],
                                  min_support=o["min_support"] if len(stages) > 1 else 0)
    for stage, mask in zip(stages, recurring):
        stage["recurring"] = mask
    return stages


def rank_pieces(mask, response):
    """(labels, ranking): pieces by total response (contrast x length), strongest first."""
    labels, count = fs.label_pieces(mask)
    if count == 0:
        return labels, []
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    totals = np.bincount(labels.ravel(), weights=np.asarray(response, dtype=np.float64).ravel(),
                         minlength=count + 1)
    ranking = [{"label": label, "score": float(totals[label]), "pixels": int(sizes[label])}
               for label in range(1, count + 1)]
    return labels, sorted(ranking, key=lambda piece: -piece["score"])


def piece_ends(piece):
    """The two (x, y) ends of one piece's longest path, in no particular order."""
    piece = np.asarray(piece, dtype=bool)
    ys, xs = np.nonzero(piece)
    if len(ys) == 0:
        raise ValueError("piece is empty")
    top, left = int(ys.min()), int(xs.min())
    local = piece[top:int(ys.max()) + 1, left:int(xs.max()) + 1]
    seed = np.zeros(local.shape, dtype=bool)
    seed[int(ys[0]) - top, int(xs[0]) - left] = True
    ends = []
    for _ in range(2):
        x, y = fs.farthest_point(fs.geodesic_distance(local, seed), local)
        ends.append((x + left, y + top))
        seed = np.zeros(local.shape, dtype=bool)
        seed[y, x] = True
    return tuple(ends)


def end_direction(piece, end, *, inner=8, outer=24):
    """Unit (dx, dy) pointing out of ``piece`` at ``end``; (0, 0) when undefined."""
    ys, xs = np.nonzero(piece)
    distance = np.hypot(xs - end[0], ys - end[1])
    near = (distance >= inner) & (distance <= outer)
    if not near.any():
        near = np.ones(len(xs), dtype=bool)
    dx, dy = end[0] - float(xs[near].mean()), end[1] - float(ys[near].mean())
    length = math.hypot(dx, dy)
    return (dx / length, dy / length) if length > 0 else (0.0, 0.0)


def extend_wire(seed, faint, *, max_gap=60, cone=30.0, align=40.0, max_steps=8):
    """Follow ``seed`` outward from both ends through ``faint`` pieces.

    A step takes the nearest unused faint pixel within ``max_gap`` px and
    ``cone`` degrees of the outward direction, if its piece also runs within
    ``align`` degrees of it. Returns (mask, ends, added); ``added`` is the
    pixels gained from each seed end. Gaps between pieces stay unmarked.
    """
    seed = np.asarray(seed, dtype=bool)
    ends = piece_ends(seed)
    labels, _ = fs.label_pieces(np.asarray(faint, dtype=bool) & ~dilate(seed, 3))
    ys, xs = np.nonzero(labels)
    owner = labels[ys, xs]
    cos_cone, cos_align = math.cos(math.radians(cone)), math.cos(math.radians(align))
    out, used, added = seed.copy(), set(), []
    for end in ends:
        point, direction, gained, steps = end, end_direction(seed, end), 0, 0
        rejected = set()
        while steps < max_steps and len(xs):
            dx, dy = xs - point[0], ys - point[1]
            distance = np.hypot(dx, dy)
            free = ~np.isin(owner, list(used | rejected))
            ahead = (free & (distance > 0) & (distance <= max_gap)
                     & (dx * direction[0] + dy * direction[1] >= cos_cone * distance))
            if not ahead.any():
                break
            label = int(owner[np.argmin(np.where(ahead, distance, np.inf))])
            own = owner == label
            points = np.stack([xs[own], ys[own]]).astype(np.float64)
            axis = np.linalg.eigh(np.cov(points))[1][:, -1] if own.sum() >= 3 else np.zeros(2)
            if abs(float(axis @ np.array(direction))) < cos_align:
                rejected.add(label)
                continue
            piece = labels == label
            used.add(label)
            out |= piece
            gained += int(own.sum())
            previous = point
            point = max(piece_ends(piece),
                        key=lambda p: math.hypot(p[0] - previous[0], p[1] - previous[1]))
            direction = end_direction(piece, point)
            steps += 1
        added.append(gained)
    return out, ends, tuple(added)


# --- H2: depth motion and tip choice ------------------------------------------

def depth_motion(ends, thins, depths, *, radius=8, reach=120, min_depth=1.0):
    """How well wire gained or lost near each end follows the recorded depth.

    For each earlier frame at least ``min_depth`` mm from the newest one, count
    newest-frame wire pixels near the end that the earlier frame lacks, minus
    the reverse. Each pixel counts only for its closest end. Increasing depth
    should add wire at the tip. ``agreement`` is the cosine (-1 to 1) between
    depth changes and those counts, ``motion`` the mean absolute count. No usable depth
    change gives 0 and 0 pairs.
    """
    if len(thins) != len(depths):
        raise ValueError("one depth per frame is required")
    newest = thins[-1]
    grown_newest = dilate(newest, radius)
    pairs = []
    for thin, depth in zip(thins[:-1], depths[:-1]):
        change = float(depths[-1] - depth)
        if abs(change) >= min_depth:
            pairs.append((change, newest & ~dilate(thin, radius), thin & ~grown_newest))
    yy, xx = np.ogrid[:newest.shape[0], :newest.shape[1]]
    squared = np.stack([(xx - x) ** 2 + (yy - y) ** 2 for x, y in ends])
    closest = squared.argmin(axis=0)
    results = []
    for index in range(len(ends)):
        near = (squared[index] <= reach ** 2) & (closest == index)
        changes = np.array([pair[0] for pair in pairs])
        counts = np.array([float((gained & near).sum()) - float((lost & near).sum())
                           for _, gained, lost in pairs])
        scale = math.sqrt(float((changes ** 2).sum()) * float((counts ** 2).sum()))
        results.append({"agreement": float((changes * counts).sum()) / scale if scale else 0.0,
                        "motion": float(np.abs(counts).mean()) if len(pairs) else 0.0,
                        "pairs": len(pairs)})
    return results


def select_wire(stages, depths, *, use_depth=False, extend=False, top=5, within=0.3,
                min_agreement=0.3, min_motion=5.0):
    """Choose the newest frame's wire piece and tip without a catheter.

    The strongest recurring thin piece wins. With ``use_depth``, any of the
    ``top`` pieces scoring at least ``within`` x the best can replace it when
    its motion agrees better with depth. The tip end is chosen by depth, then
    by which end has no faint continuation (with ``extend``), then by the
    larger distance from the image border. Returns wire, seed, tip, tip_kind, motion.
    """
    newest = stages[-1]
    labels, ranking = rank_pieces(newest["recurring"], newest["response"])
    if not ranking:
        empty = np.zeros(newest["recurring"].shape, dtype=bool)
        return {"wire": empty, "seed": empty, "tip": None, "tip_kind": "no wire", "motion": []}
    contenders = [piece for piece in ranking[:top] if piece["score"] >= within * ranking[0]["score"]]
    thins = [stage["thin"] for stage in stages]

    def motion_of(piece):
        return depth_motion(piece_ends(labels == piece["label"]), thins, depths)

    def evidence(motion):
        clear = motion["agreement"] >= min_agreement and motion["motion"] >= min_motion
        return motion["agreement"] * motion["motion"] if clear else 0.0

    chosen, motion = contenders[0], []
    if use_depth:
        scored = [(piece, motion_of(piece)) for piece in contenders]
        best = max(scored, key=lambda item: max(evidence(m) for m in item[1]))
        if max(evidence(m) for m in best[1]) > 0:
            chosen, motion = best
        else:
            motion = scored[0][1]
    seed = labels == chosen["label"]
    ends, wire, added = piece_ends(seed), seed, (0, 0)
    if extend:
        wire, ends, added = extend_wire(seed, newest["faint"])
    height, width = seed.shape
    inset = [min(x, y, width - 1 - x, height - 1 - y) for x, y in ends]
    index, kind = int(np.argmax(inset)), "border"
    if (added[0] > 0) != (added[1] > 0):
        index, kind = int(added[0] > 0), "no continuation"
    if motion:
        values = [evidence(m) for m in motion]
        if max(values) > 1.5 * min(values):
            index, kind = int(np.argmax(values)), "depth"
    return {"wire": wire, "seed": seed, "tip": ends[index], "tip_kind": kind, "motion": motion}


# --- H3: vessels --------------------------------------------------------------

def vessel_response(clean, ignore, *, sigmas=fs.VESSEL_SIGMAS, c_quantile=None, c=None):
    """Frangi response; ``c_quantile`` replaces the largest-norm ``c`` with a quantile."""
    if c is None and c_quantile is not None:
        eigenvalues = [fs.hessian_eigenvalues(clean, sigma) for sigma in sigmas]
        c = quantile_c(eigenvalues, ~ignore, c_quantile)
        response = fs.vesselness(eigenvalues, c=c)
        return np.where(ignore, 0.0, response).astype(np.float32)
    return fs.frangi(clean, sigmas, c=c, ignore=ignore)


def vessel_pieces(response, *, high=0.15, low=None, min_pixels=300, exclude=None):
    """Vessel mask: a plain cutoff at ``high``, or hysteresis when ``low`` is given."""
    mask = response >= high if low is None else fs.hysteresis(response, low, high)
    if exclude is not None:
        mask = mask & ~exclude
    return drop_small_components(mask, min_pixels)


def dyed_minus_undyed(dyed, undyed):
    """Response above the per-pixel median of the undyed responses (same ``c`` for all)."""
    if not len(undyed):
        raise ValueError("needs at least one undyed response")
    return np.maximum(dyed - np.median(np.stack(undyed), axis=0), 0.0).astype(np.float32)


def vessel_summary(mask, xy, *, radius=10):
    """Area share, piece count, and whether the mask comes within ``radius`` px of ``xy``.

    ``chance`` is the share of the frame within ``radius`` px (square) of the
    mask: the hit rate of a random target. A target is expected on a vessel,
    so compare ``hit`` with ``chance`` over many cases, not ``hit`` alone.
    """
    near = dilate(mask, radius)
    x, y = (int(math.floor(value + 0.5)) for value in xy)
    inside = 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]
    return {"area": float(mask.mean()), "pieces": int(fs.label_pieces(mask)[1]),
            "hit": bool(inside and near[y, x]), "chance": float(near.mean())}


# --- H4: hand marks, tip errors and crop coverage -----------------------------

def choose_marking(episodes, *, count=50, holdout=20, seed=0):
    """{position: "tune" | "holdout"}: one random case from each of ``count`` episodes.

    One case per episode keeps the two roles from sharing an episode.
    """
    by_episode = {}
    for position, episode in enumerate(episodes):
        by_episode.setdefault(episode, []).append(position)
    if count > len(by_episode) or not 0 <= holdout <= count:
        raise ValueError("count must not exceed the episodes, nor holdout the count")
    rng = random.Random(seed)
    picked = rng.sample(sorted(by_episode), count)
    return {rng.choice(by_episode[episode]): "holdout" if index < holdout else "tune"
            for index, episode in enumerate(picked)}


def read_marks(path):
    """{position: {"role", "points"}}; points are (x, y), tip first, [] for no visible wire."""
    path = Path(path)
    if not path.is_file():
        return {}
    marks = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            points = [tuple(float(value) for value in point.split())
                      for point in row["points"].split(";") if point]
            marks[int(row["position"])] = {"role": row["role"], "points": points}
    return marks


def save_mark(path, position, role, points):
    """Add or replace one mark; the whole file is rewritten through a temporary file."""
    path = Path(path)
    marks = read_marks(path)
    marks[int(position)] = {"role": role, "points": [(float(x), float(y)) for x, y in points]}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MARK_FIELDS)
        for key in sorted(marks):
            text = ";".join("{} {}".format(x, y) for x, y in marks[key]["points"])
            writer.writerow([key, marks[key]["role"], text])
    temporary.replace(path)


def bootstrap_interval(values, statistic, *, repeats=2000, seed=0):
    """95% percentile interval of ``statistic`` over resampled ``values``."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    scores = [statistic(values[rng.integers(len(values), size=len(values))])
              for _ in range(repeats)]
    return tuple(float(value) for value in np.quantile(scores, [0.025, 0.975]))


def tip_error_summary(errors):
    """Median tip error and shares within 10 / 25 px; a missing tip counts as infinite."""
    errors = np.array([math.inf if error is None else error for error in errors], dtype=np.float64)
    if errors.size == 0:
        raise ValueError("no errors to summarize")
    return {"n": int(errors.size), "missing": int(np.isinf(errors).sum()),
            "median": float(np.sort(errors)[(errors.size - 1) // 2]),
            "within_10": float((errors <= 10).mean()), "within_25": float((errors <= 25).mean())}


def crop_coverage(distances, crop, *, margin=32):
    """(share, interval): tips held by a ``crop`` square centred on the goal, ``margin`` px inside."""
    held = (np.asarray(distances, dtype=np.float64) <= crop / 2 - margin).astype(np.float64)
    if held.size == 0:
        raise ValueError("no distances")
    return float(held.mean()), bootstrap_interval(held, np.mean)

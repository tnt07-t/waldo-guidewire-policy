"""Checks proposed in ``docs/grp1/PREPROCESSING_EXPLORATIONS_FINDINGS.md``.

Shown in ``notebooks/preprocessing_phase_3.ipynb``; ``tests/test_findings_checks.py``
checks this module on invented inputs. Real images, masks and hand marks stay
on Perlmutter. Phase 1 (``frame_structures``), the explorations
(``structure_explorations``) and phase 2 (``review_checks``) are unchanged and
are the baselines.

Points are (x, y) in original pixels. Marks are ordered tip first.
"""

import numpy as np
from scipy import ndimage

from guidewire.diagnostics import frame_structures as fs
from guidewire.diagnostics import structure_explorations as ex
from guidewire.diagnostics.image_probes import dilate


# --- Marking convention -------------------------------------------------------

def moving_end(motions, *, min_agreement=0.3, min_motion=5.0, ratio=1.5):
    """Index of the end whose wire follows the recorded depth, or None when neither is clear.

    ``motions`` is the ``structure_explorations.depth_motion`` result for two
    ends. The evidence is the one ``select_wire`` uses: agreement x motion,
    counted only above both minimums. One end must beat the other by ``ratio``.
    """
    if len(motions) != 2:
        raise ValueError("moving_end compares exactly two ends")
    values = [m["agreement"] * m["motion"]
              if m["agreement"] >= min_agreement and m["motion"] >= min_motion else 0.0
              for m in motions]
    if max(values) <= ratio * min(values):
        return None
    return int(np.argmax(values))


# --- Pieces: midpoint and overrun ---------------------------------------------

def end_distances(piece):
    """(ends, first, second): the two ends of ``piece`` and the geodesic distance from each."""
    piece = np.asarray(piece, dtype=bool)
    ends = ex.piece_ends(piece)
    maps = []
    for x, y in ends:
        seed = np.zeros(piece.shape, dtype=bool)
        seed[y, x] = True
        maps.append(fs.geodesic_distance(piece, seed))
    return ends, maps[0], maps[1]


def piece_midpoint(piece):
    """(x, y) of the ``piece`` pixel halfway along its longest path."""
    piece = np.asarray(piece, dtype=bool)
    _, first, second = end_distances(piece)
    worst = np.where(piece, np.maximum(first, second), np.inf)
    y, x = np.unravel_index(int(np.argmin(worst)), worst.shape)
    return int(x), int(y)


def centreline_profile(piece, response, distance, *, step=2.0):
    """Largest ``response`` across ``piece`` in each ``step`` px of geodesic ``distance``.

    Neighbouring pixels are at most sqrt(2) px apart, so with ``step`` of 2 or
    more no bin along a connected piece is empty.
    """
    reach = np.asarray(piece, dtype=bool) & np.isfinite(distance)
    if not reach.any():
        raise ValueError("no piece pixel is reachable")
    bins = (distance[reach] // step).astype(int)
    profile = np.zeros(int(bins.max()) + 1)
    np.maximum.at(profile, bins, np.asarray(response, dtype=np.float64)[reach])
    return profile


def cut_overrun(piece, response, *, drop=0.5, min_run=16.0, step=2.0):
    """Split ``piece`` where the response along its centreline drops and stays low.

    The centreline profile is divided at the point that best separates a
    strong part from a weak part (the largest between-part variance). The cut
    is made only if the weak part's mean is at most ``drop`` x the strong
    part's mean and both parts are at least ``min_run`` px long, so a short
    dip or a gradual fade leaves the piece whole.

    Returns wire (the strong part, or the whole piece), cut (the (x, y) end
    made by the cut, or None), ends (the two ends of ``wire``; the cut end is
    last) and levels (strong mean, weak mean; None without a cut).
    """
    piece = np.asarray(piece, dtype=bool)
    ends, first, second = end_distances(piece)
    profile = centreline_profile(piece, response, first, step=step)
    whole = {"wire": piece, "cut": None, "ends": ends, "levels": None}
    least = max(1, int(np.ceil(min_run / step)))
    count = len(profile)
    if count < 2 * least:
        return whole
    sizes = np.arange(least, count - least + 1)
    total = np.cumsum(profile)
    left = total[sizes - 1] / sizes
    right = (total[-1] - total[sizes - 1]) / (count - sizes)
    best = int(np.argmax(sizes * (count - sizes) * (left - right) ** 2))
    strong, weak = max(left[best], right[best]), min(left[best], right[best])
    if not strong > 0 or weak > drop * strong:
        return whole
    limit = sizes[best] * step
    if left[best] >= right[best]:
        kept, kept_end, along = piece & (first < limit), ends[0], first
    else:
        kept, kept_end, along = piece & (first >= limit), ends[1], second
    cut = fs.farthest_point(along, kept)
    return {"wire": kept, "cut": cut, "ends": (kept_end, cut),
            "levels": (float(strong), float(weak))}


# --- Segmenter: a tip tied to the predicted wire ------------------------------

def tip_on_piece(wire_probability, tip_probability, *, level=0.5, min_pixels=20, radius=6):
    """(tip, ends): the end of the strongest predicted wire piece with the higher tip probability.

    The piece is the one with the largest total wire probability among those
    above ``level`` with at least ``min_pixels`` pixels. Each end reads the
    largest tip probability within ``radius`` px. Returns (None, ()) when no
    piece qualifies, so stray tip specks elsewhere in the frame cannot win.
    """
    labels, ranking = ex.rank_pieces(np.asarray(wire_probability) > level, wire_probability)
    ranking = [piece for piece in ranking if piece["pixels"] >= min_pixels]
    if not ranking:
        return None, ()
    ends = ex.piece_ends(labels == ranking[0]["label"])
    near = ndimage.maximum_filter(np.asarray(tip_probability, dtype=np.float32),
                                  size=2 * radius + 1)
    return max(ends, key=lambda end: near[end[1], end[0]]), ends


# --- Dye: between-episode variance, excess and valleys ------------------------

def _group_index(groups, count):
    names, index = np.unique(np.asarray(groups).ravel(), return_inverse=True)
    index = index.ravel()
    if len(index) != count or count == 0:
        raise ValueError("one group per value is required, and at least one value")
    return len(names), index


def variance_shares(values, groups):
    """(between, within): variance of the group means and mean variance inside the groups.

    Both are over all values, so they add up to the total variance.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    count, index = _group_index(groups, len(values))
    means = (np.bincount(index, weights=values, minlength=count)
             / np.bincount(index, minlength=count))[index]
    return (float(((means - values.mean()) ** 2).mean()),
            float(((values - means) ** 2).mean()))


def group_lowest(values, groups):
    """Per row of ``values``: the lowest value in any row of the same group."""
    values = np.asarray(values, dtype=np.float64)
    count, index = _group_index(groups, len(values))
    lowest = np.full(count, np.inf)
    np.minimum.at(lowest, index, values.reshape(len(values), -1).min(axis=1))
    return lowest[index]


def valley(values, *, bins=40, smooth=1.5, min_share=0.05):
    """The deepest valley between two peaks of the histogram of ``values``.

    Returns depth, threshold and minor_share. ``depth`` is 1 - valley height /
    lower peak height on the Gaussian-smoothed histogram: 0 for a single
    group, near 1 for two well separated groups. ``threshold`` is the valley
    position and ``minor_share`` the share of values on its smaller side. A
    valley with under ``min_share`` on one side is ignored, so a few outliers
    do not count as a second group.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    none = {"depth": 0.0, "threshold": None, "minor_share": 0.0}
    if values.size < 2 or values.max() <= values.min():
        return none
    counts, edges = np.histogram(values, bins=bins)
    height = ndimage.gaussian_filter1d(counts.astype(np.float64), smooth, mode="constant")
    padded = np.concatenate([[-np.inf], height, [-np.inf]])
    peaks = np.flatnonzero((padded[1:-1] > padded[:-2]) & (padded[1:-1] >= padded[2:]))
    best = none
    for position, low in enumerate(peaks):
        for high in peaks[position + 1:]:
            floor = low + int(np.argmin(height[low:high + 1]))
            depth = 1.0 - height[floor] / min(height[low], height[high])
            threshold = float((edges[floor] + edges[floor + 1]) / 2)
            below = float((values < threshold).mean())
            minor = min(below, 1.0 - below)
            if minor >= min_share and depth > best["depth"]:
                best = {"depth": float(depth), "threshold": threshold, "minor_share": minor}
    return best


# --- Vessels: hits on other episodes' goals -----------------------------------

def goal_hits(mask, goals, *, radius=10):
    """One bool per (x, y) in ``goals``: does ``mask`` come within ``radius`` px (square)?

    Scoring one episode's mask against the goals of the other episodes gives
    a chance level that follows where goals actually lie, unlike the share of
    the frame near the mask.
    """
    near = dilate(np.asarray(mask, dtype=bool), radius)
    height, width = near.shape
    hits = []
    for goal in goals:
        x, y = (int(np.floor(value + 0.5)) for value in goal)
        hits.append(bool(0 <= y < height and 0 <= x < width and near[y, x]))
    return hits


def own_and_other_rate(hits):
    """(own, other) hit rates of a square table: ``hits[i][j]`` is mask i against goal j."""
    hits = np.asarray(hits, dtype=bool)
    if hits.ndim != 2 or hits.shape[0] != hits.shape[1] or len(hits) < 2:
        raise ValueError("need a square table of at least two masks")
    own = np.eye(len(hits), dtype=bool)
    return float(hits[own].mean()), float(hits[~own].mean())


# --- Oracle and probe: repeated grouped folds ---------------------------------

def depth_trend(depths, offsets):
    """(net, slope): depth change over the window in mm, and its least-squares slope in mm/s."""
    depths = np.asarray(depths, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    if depths.shape != offsets.shape or depths.size < 2:
        raise ValueError("need matching depths and offsets, at least two")
    spread = offsets - offsets.mean()
    scale = float((spread ** 2).sum())
    slope = float((spread * (depths - depths.mean())).sum() / scale) if scale > 0 else 0.0
    return float(depths[-1] - depths[0]), slope


def shuffled_group_folds(groups, n_splits, rng):
    """Fold index per sample: whole groups are shuffled, then dealt to the folds in turn."""
    names, index = np.unique(np.asarray(groups).ravel(), return_inverse=True)
    index = index.ravel()
    if not 2 <= n_splits <= len(names):
        raise ValueError("n_splits must be between 2 and the number of groups")
    fold = np.empty(len(names), dtype=int)
    fold[rng.permutation(len(names))] = np.arange(len(names)) % n_splits
    return fold[index]


def repeated_oof(x, y, groups, *, repeats=20, n_splits=5, strength=0.1, seed=0):
    """[repeats, n] out-of-fold P(ADVANCE) of the standard probe on reshuffled group folds.

    The folds depend only on ``groups``, ``n_splits`` and ``seed``, so
    different ``x`` are scored on identical folds and can be compared case by
    case. ``strength`` is fixed, so no choice of C adds noise.
    """
    from guidewire.evaluation.probes import fit_checked

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y)
    rng = np.random.default_rng(seed)
    out = np.empty((repeats, len(y)))
    for repeat in range(repeats):
        fold = shuffled_group_folds(groups, n_splits, rng)
        for k in range(n_splits):
            held = fold == k
            if len(np.unique(y[~held])) < 2:
                raise ValueError("a training fold holds one class only")
            out[repeat, held] = fit_checked(strength, x[~held], y[~held]).predict_proba(x[held])[:, 1]
    return out


def pooled_scores(y, probabilities, groups, *, baseline=None, repeats=2000, seed=0):
    """Balanced accuracy of pooled out-of-fold predictions, with a group bootstrap interval.

    ``probabilities`` is a ``repeated_oof`` result. Returns mean (over its
    repeats), interval (95%, whole groups resampled) and fold_noise (std over
    its repeats). With ``baseline``, another result on the same folds, all
    three describe the difference to it, paired case by case.
    """
    y = np.asarray(y)
    classes = np.stack([y == 0, y == 1]).astype(np.float64)
    if not classes.any(axis=1).all():
        raise ValueError("both classes are required")
    count, index = _group_index(groups, len(y))

    def recalls(weights, probability):
        correct = ((np.asarray(probability) >= 0.5) == y).astype(np.float64)
        return 0.5 * sum((weights * classes[k]) @ correct.T / (weights @ classes[k])[:, None]
                         for k in (0, 1))

    def score(weights):
        value = recalls(weights, probabilities)
        return value if baseline is None else value - recalls(weights, baseline)

    value = score(np.ones((1, len(y))))[0]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(count, np.full(count, 1.0 / count), size=repeats)[:, index]
    weights = weights[((weights @ classes.T) > 0).all(axis=1)].astype(np.float64)
    interval = (np.quantile(score(weights).mean(axis=1), [0.025, 0.975]).tolist()
                if len(weights) else None)
    return {"mean": float(value.mean()), "interval": interval,
            "fold_noise": float(value.std(ddof=1)) if len(value) > 1 else 0.0}

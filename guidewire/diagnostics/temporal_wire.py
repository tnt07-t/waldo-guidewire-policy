"""Review wire candidates and endpoint motion over the last two or three frames."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from guidewire.data import wire_localization as wire


@dataclass
class TemporalWire:
    candidates: tuple
    selected: tuple
    support: np.ndarray
    tips: np.ndarray | None
    tangent: np.ndarray | None
    status: str
    recovered: np.ndarray | None = None


def track_wire(candidates, responses):
    """Favor recurring f6 pieces and estimate tip motion from matched components."""
    if len(candidates) not in (2, 3) or len(candidates) != len(responses):
        raise ValueError("Expected two or three matching candidate and response images")
    if any(image.shape != candidates[-1].shape for image in (*candidates, *responses)):
        raise ValueError("Temporal frames and masks must share native dimensions")
    support = np.sum([wire.dilate(mask, 5) for mask in candidates[:-1]], axis=0)
    ranked = [wire.rank_pieces(mask, response)
              for mask, response in zip(candidates, responses)]

    labels, pieces = ranked[-1]
    if not pieces:
        selected = tuple(np.zeros_like(mask, dtype=bool) for mask in candidates)
        return TemporalWire(candidates, tuple(selected), support, None, None, "No latest wire candidate")

    # Boost pieces with history support, but keep new wire pixels visible in f6.
    overlap = np.bincount(labels.ravel(), weights=(support > 0).ravel())

    def supported_score(piece):
        return piece["score"] * (1 + 0.5 * overlap[piece["label"]] / piece["pixels"])

    winner = max(pieces, key=supported_score)
    return _match(candidates, ranked, support, winner)


def _match(candidates, ranked, support, winner):
    selected = [np.zeros_like(mask, dtype=bool) for mask in candidates]
    labels = ranked[-1][0]
    selected[-1] = labels == winner["label"]
    for index in range(len(selected) - 2, -1, -1):
        labels, pieces = ranked[index]
        adjacent = selected[index + 1]
        near = wire.dilate(adjacent, 5)
        overlaps = np.bincount(labels.ravel(), weights=near.ravel())
        if not pieces:
            break
        match = max(pieces, key=lambda piece: overlaps[piece["label"]])
        hits = overlaps[match["label"]]
        if hits < 8 or hits < 0.25 * match["pixels"]:
            break
        selected[index] = labels == match["label"]

    if any(mask.sum() < 8 for mask in selected):
        return TemporalWire(candidates, tuple(selected), support, None, None,
                            "Wire sequence incomplete")

    ends = [np.asarray(wire.piece_ends(mask), dtype=float) for mask in selected]
    for index in range(1, len(ends)):
        direct = np.linalg.norm(ends[index] - ends[index - 1], axis=1).sum()
        reverse = np.linalg.norm(ends[index][::-1] - ends[index - 1], axis=1).sum()
        if abs(direct - reverse) < 4:
            return TemporalWire(candidates, tuple(selected), support, None, None,
                                "Endpoint match ambiguous")
        if reverse < direct:
            ends[index] = ends[index][::-1]
    endpoints = np.asarray(ends)
    steps = np.diff(endpoints, axis=0)
    travel = np.linalg.norm(steps, axis=2).sum(axis=0)
    moving = int(travel.argmax())
    fixed = 1 - moving
    if travel[moving] < 4 or travel[fixed] > max(2, travel[moving] * 0.5):
        return TemporalWire(candidates, tuple(selected), support, None, None,
                            "No clearly more mobile endpoint")

    tips = endpoints[:, moving].astype(int)
    newest = selected[-1]
    latest_ends, *distances = wire.end_distances(newest)
    tip = tuple(tips[-1])
    distance = distances[latest_ends.index(tip)]
    rows, cols = np.nonzero(newest & (distance >= 8) & (distance <= 24))
    tangent = None
    if len(rows):
        tangent = tips[-1] - np.array([cols.mean(), rows.mean()])
        norm = np.linalg.norm(tangent)
        tangent = tangent / norm if norm else None
    return TemporalWire(candidates, tuple(selected), support, tips, tangent, "Candidate tip track")


def _appearance(mask, response):
    """Median contrast times projected length, penalizing turns in 8 px bins."""
    y, x = np.nonzero(mask)
    points = np.column_stack((x, y)).astype(float)
    points -= points.mean(axis=0)
    axis = np.linalg.eigh(points.T @ points)[1][:, -1]
    projection = points @ axis
    bins = ((projection - projection.min()) / 8).astype(int)
    counts = np.bincount(bins)
    centers = np.column_stack([np.bincount(bins, weights=v) for v in points.T])
    centers = centers[counts > 0] / counts[counts > 0, None]
    steps = np.diff(centers, axis=0)
    turn = 0.
    if len(steps) > 1:
        directions = steps / np.maximum(np.linalg.norm(steps, axis=1, keepdims=True), 1e-6)
        turn = np.arccos(np.clip((directions[:-1] * directions[1:]).sum(1), -1, 1)).mean()
    return np.median(response[y, x]) * (1 + np.ptp(projection)) / (1 + turn)


# Initial native-resolution tolerances, pending a marked real-frame audit.
GRAY_TOLERANCE = 24 / 255
WIDTH_TOLERANCE = 0.45
COMPETITIVE_SCORE = 0.70


@dataclass(frozen=True)
class _Profile:
    gray: float
    width: float
    variation: float
    uniform: bool


def _profile(mask, clean):
    """Measure center intensity and effective width along a connected piece."""
    y, x = np.nonzero(mask)
    box = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    local = mask[box]
    rows, cols = np.nonzero(local)
    # Follow geodesic distance around bends rather than sorting by x or y.
    source = np.zeros_like(local)
    source[rows[0], cols[0]] = True
    distance = wire.geodesic_distance(local, source)
    source[:] = False
    source[np.unravel_index(np.argmax(np.where(local, distance, -1)), local.shape)] = True
    d = wire.geodesic_distance(local, source)[local]
    length = d.max() + 1
    count = max(1, int(length // 5))
    bins = np.minimum((d * count / length).astype(int), count - 1)
    widths = np.bincount(bins, minlength=count) / (length / count)
    # One sample closest to the center of each 1px cross section.
    section = d.astype(int)
    n = np.maximum(np.bincount(section), 1)
    radius2 = sum((v - (np.bincount(section, weights=v) / n)[section])**2
                  for v in (rows, cols))
    order = np.lexsort((radius2, section))
    center = order[np.r_[True, np.diff(section[order]) != 0]]
    samples = clean[box][local][center]
    gray = float(np.median(samples))
    width = float(np.median(widths))
    spread = np.quantile(np.abs(samples - gray), .95)
    jumps = np.quantile(np.abs(np.diff(samples)), .95) if len(samples) > 1 else 0
    thickness = np.quantile(np.abs(widths - width), .90) / max(width, 1)
    variation = max(spread, jumps / 1.5) / GRAY_TOLERANCE + thickness / WIDTH_TOLERANCE
    # Require every five-sample neighborhood to stay near the shaft median.
    windows = np.lib.stride_tricks.sliding_window_view(samples, min(5, len(samples)))
    uniform = np.max(np.abs(np.median(windows, axis=1) - gray)) <= GRAY_TOLERANCE
    return _Profile(gray, width, variation, bool(uniform))


def _difference(a, b):
    return max(abs(a.gray - b.gray) / GRAY_TOLERANCE,
               abs(a.width - b.width) / (max(a.width, 1) * WIDTH_TOLERANCE))


def _coherent_motion(track):
    """Prefer persistent shaft overlap and sustained endpoint travel over jitter."""
    if track.tips is None or len(track.tips) < 2:
        return False
    steps = np.diff(track.tips, axis=0)
    travel = np.linalg.norm(steps, axis=1).sum()
    if np.linalg.norm(track.tips[-1] - track.tips[0]) < max(4, .8 * travel):
        return False
    for first, second in zip(track.selected, track.selected[1:]):
        if np.count_nonzero(first & second) < .55 * min(first.sum(), second.sum()):
            return False
    return True


def _continuation(track, faint, response, clean):
    """Extend only a known tip along a short, unambiguous faint continuation."""
    if track.tips is None or track.tangent is None:
        return
    seed = track.selected[-1]
    tip = track.tips[-1]
    y, x = np.nonzero(faint & ~seed & (response > 0))
    delta = np.column_stack((x, y)) - tip
    along = delta @ track.tangent
    across = delta @ np.array([-track.tangent[1], track.tangent[0]])
    near = (along > 0) & (along <= 40) & (np.abs(across) <= 6)
    region = np.zeros_like(seed)
    region[y[near], x[near]] = True
    labels, _ = wire.label_pieces(region)
    choices = []
    ids = labels[y, x]
    for label in np.unique(ids[near & (along <= 6) & (np.abs(across) <= 2)]):
        idx = np.flatnonzero(ids == label)
        end = idx[along[idx].argmax()]
        # Reject truncated, sideways, branching or poorly supported fragments.
        if (np.ptp(along[idx]) < 7 or along[end] >= 39 or
                np.max(np.abs(across[idx])) > 4 or np.ptp(across[idx]) > 5):
            continue
        if along[idx].min() > 2 and not track.support[y[idx], x[idx]].any():
            continue
        choices.append((idx, end))
    if len(choices) != 1:
        return
    idx, end = choices[0]
    fragment = np.zeros_like(seed)
    fragment[y[idx], x[idx]] = True
    extension = _profile(fragment, clean)
    if not extension.uniform or extension.variation > 2 or _difference(_profile(seed, clean), extension) > 1:
        track.status += " | Fragment mismatch"
        return
    track.recovered = fragment
    track.tips = track.tips.copy()
    track.tips[-1] = (x[end], y[end])
    track.tangent = delta[end] / np.linalg.norm(delta[end])
    track.status += " | Faint extension (orange)"


def layered_wire(stages, *, recover=True):
    """Compare up to four strong pieces. Prefer coherent motion among visually similar candidates."""
    candidates = tuple(s["thin"] for s in stages)
    responses = tuple(s["response"] for s in stages)
    ranked = [wire.rank_pieces(m, r) for m, r in zip(candidates, responses)]
    if not ranked[-1][1]:
        return track_wire(candidates, responses)
    support = np.sum([wire.dilate(m, 5) for m in candidates[:-1]], axis=0)
    choices = []
    for piece in ranked[-1][1][:4]:
        track = _match(candidates, ranked, support, piece)
        seed = track.selected[-1]
        score = _appearance(seed, responses[-1])
        score *= 1 + 0.2 * (support[seed] > 0).mean()
        current = _profile(seed, stages[-1]["clean"])
        if not current.uniform:
            continue
        history = [_profile(mask, stage["clean"])
                   for mask, stage in zip(track.selected[:-1], stages[:-1]) if mask.any()]
        drift = max((_difference(current, prior) for prior in history), default=0.)
        score /= 1 + current.variation + .5 * drift
        moving = drift <= 1 and current.variation <= 2 and _coherent_motion(track)
        choices.append((score, moving, track))

    if not choices:
        empty = tuple(np.zeros_like(mask, dtype=bool) for mask in candidates)
        return TemporalWire(candidates, empty, support, None, None, "No uniform candidate")

    # Motion breaks close calls only after evaluating appearance and uniformity.
    cutoff = COMPETITIVE_SCORE * max(score for score, _, _ in choices)
    _, moving, track = max(choices, key=lambda c: (c[1] and c[0] >= cutoff, c[0]))
    if moving:
        track.status += " | Coherent motion"
    if track.tips is None:
        seed = track.selected[-1]
        h, w = seed.shape
        ends, *distances = wire.end_distances(seed)
        inset = [min(x, y, w - 1 - x, h - 1 - y) for x, y in ends]
        if min(inset) <= wire.EDGE_MARGIN + 12 and abs(inset[0] - inset[1]) >= 12:
            i = int(np.argmax(inset))
            track.tips = np.array([ends[i]])
            track.status = "Border estimate only | " + track.status
            y, x = np.nonzero(seed & (distances[i] >= 8) & (distances[i] <= 24))
            if len(x):
                direction = track.tips[0] - [x.mean(), y.mean()]
                norm = np.linalg.norm(direction)
                track.tangent = direction / norm if norm else None
    return recover_tip(track, stages[-1]) if recover else track


def recover_tip(track, stage):
    extended = replace(track)
    _continuation(extended, stage["faint"], stage["response"], stage["clean"])
    return extended

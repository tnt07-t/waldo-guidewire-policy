"""Wire-piece localization from notebooks/results/08_wire_piece_localization.ipynb.

Direct port of Technique 8: across all six cleaned history frames (f1 to f6),
extract thin dark segments via 7 px black top-hat hysteresis that recur across
history frames, select the strongest recurring segment by total top-hat
response, and return a clamped 512x512 crop box centered on its geodesic
midpoint (falling back to the frame center if no recurring piece is found).

``localize_wire_crop`` runs the dense pixel math of all history frames as one
PyTorch batch (``wire_codes``), so it can use the GPU: refilling ignored
pixels, the blur, the top-hat, its 99.9th percentile and the hysteresis
thresholds. It mirrors the scipy.ndimage arithmetic of the numpy functions
here, which stay as the reference (tests/test_wire_localization.py).
Connected pieces, their shapes, the recurrence of the newest frame's pieces
and the geodesics of the chosen piece stay on the CPU with scipy
(``thin_pieces``, ``wire_crop_box``); they release the interpreter lock, so
``guidewire.data.batch_preparation`` runs them on worker threads for whole
batches of cases.
"""

import math

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
import torch
import torch.nn.functional as F

from guidewire.data.image_filters import torch_ops


NATIVE_SIZE = (1065, 1050)
EDGE_MARGIN = 15
STATIC_MAX_STD = 2.0 / 255.0
CURSOR = {"level": 0.92, "min_pixels": 15, "max_pixels": 800, "max_extent": 48, "grow": 3}
MANUAL_BOXES = {
    "eye": (945, 20, 1026, 84),
    "stopcocks": (900, 210, 1065, 282),
    "circle icon": (1022, 243, 1065, 280),
    "logo": (766, 970, 1065, 1050),
    "warning text": (10, 1005, 475, 1050),
}
SHIFT_PAD = 2
CROP_SIZE = 512

WIRE_WINDOW = 7
WIRE_BLUR = 0.7
RELATIVE_WIRE = {
    "high": 0.45,
    "low": 0.20,
    "faint_high": 0.16,
    "faint_low": 0.08,
    "min_contrast": 0.02,
    "width_range": (2.0, 6.0),
    "min_length": 20.0,
    "min_elongation": 4.0,
    "faint_length": 10.0,
    "faint_elongation": 2.0,
    "recur_radius": 8,
    "min_support": 1,
}
EIGHT = np.ones((3, 3), dtype=bool)
NEIGHBOURS = tuple(
    (dy, dx, math.hypot(dy, dx))
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if dy or dx
)
# Each neighbouring pair once: right, down-left, down, down-right.
HALF_NEIGHBOURS = tuple(step for step in NEIGHBOURS if step[:2] > (0, 0))


def gray_array(image):
    """Pillow image -> float32 [H, W] grayscale in 0-1 (Pillow 'L' weights)."""
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def grey_closing(gray, window):
    """Square grey closing: dark structures narrower than ``window`` filled in."""
    if type(window) is not int or window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer of at least 3")
    return ndimage.grey_closing(gray, size=(window, window), mode="nearest")


def black_tophat(gray, window):
    """closing - image: non-negative, large on dark structures narrower than ``window``."""
    return np.maximum(grey_closing(gray, window) - gray, 0.0)


def dilate(mask, pixels):
    """Grow a boolean mask by ``pixels`` in every direction (square neighborhood)."""
    if pixels <= 0:
        return mask.copy()
    return ndimage.maximum_filter(mask.astype(np.uint8), size=2 * pixels + 1) > 0


def gaussian(array, sigma):
    """Gaussian blur with edge replication."""
    return ndimage.gaussian_filter(np.asarray(array, dtype=np.float32), sigma, mode="nearest")


def label_pieces(mask):
    """8-connected pieces: (labels, count)."""
    return ndimage.label(mask, structure=EIGHT)


def merged_options(defaults, options):
    """``defaults`` updated by ``options``; unknown keys raise ValueError."""
    options = dict(options or {})
    unknown = sorted(set(options) - set(defaults))
    if unknown:
        raise ValueError("unknown options: {}".format(", ".join(unknown)))
    return {**defaults, **options}


def edge_mask(shape, margin=EDGE_MARGIN):
    """True within ``margin`` px of the image border."""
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
    """Running per-pixel spread of gray frames, for the fixed-overlay mask."""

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
        if self.count < 2:
            raise ValueError("need at least two frames")
        mean = self.total / self.count
        return np.sqrt(np.maximum(self.squares / self.count - mean * mean, 0.0))

    def mask(self, max_std=STATIC_MAX_STD, grow=2):
        return dilate(self.std() <= max_std, grow)


def cursor_mask(gray, *, level, min_pixels, max_pixels, max_extent, grow, exclude=None):
    """Small compact near-white blobs (a light mouse cursor), grown over its outline."""
    candidates = np.asarray(gray) >= level
    if exclude is not None:
        candidates &= ~exclude
    out = np.zeros(candidates.shape, dtype=bool)
    # Near-white pixels are rare, and the blobs with their grown outline stay
    # inside the candidates' bounding box grown by ``grow``.
    window = _bounds(candidates, max(grow, 0))
    if window is None:
        return out
    labels, count = label_pieces(candidates[window])
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = np.zeros(count + 1, dtype=bool)
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        extent = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
        keep[index] = min_pixels <= sizes[index] <= max_pixels and extent <= max_extent
    out[window] = dilate(keep[labels], grow)
    return out


def ignore_mask(gray, *, static=None, margin=EDGE_MARGIN, cursor=CURSOR):
    """Pixels no filter may use: frame edge, fixed overlays, cursor."""
    gray = np.asarray(gray)
    mask = edge_mask(gray.shape, margin)
    if static is not None:
        if static.shape != gray.shape:
            raise ValueError("static mask size must match the frame")
        mask |= static
    if cursor is not None:
        mask |= cursor_mask(gray, exclude=mask, **merged_options(CURSOR, cursor))
    return mask


def smooth_fill(gray, mask, *, sigma=3.0, min_weight=0.05):
    """``gray`` with masked pixels replaced by a Gaussian-weighted mean of unmasked neighbours."""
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
    """``gray`` with ignored pixels refilled from their surroundings."""
    return smooth_fill(gray, ignore, sigma=sigma)


def overlay_boxes(static, edge, *, join=8, min_pixels=30, pad=6, max_share=0.03):
    """Padded (left, top, right, bottom) boxes around static pieces off the frame edge."""
    core = np.asarray(static, dtype=bool) & ~edge
    height, width = core.shape
    labels, _ = label_pieces(dilate(core, join))
    boxes, dropped = [], []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        ys, xs = np.nonzero(core[box] & (labels[box] == index))
        if len(ys) < min_pixels:
            continue
        top, left = box[0].start + int(ys.min()), box[1].start + int(xs.min())
        bottom, right = box[0].start + int(ys.max()) + 1, box[1].start + int(xs.max()) + 1
        padded = (
            max(0, left - pad),
            max(0, top - pad),
            min(width, right + pad),
            min(height, bottom + pad),
        )
        area = (padded[2] - padded[0]) * (padded[3] - padded[1])
        (dropped if area > max_share * core.size else boxes).append(padded)
    return boxes, dropped


def box_mask(shape, boxes):
    """True inside any (left, top, right, bottom) box."""
    mask = np.zeros(shape, dtype=bool)
    for left, top, right, bottom in boxes:
        mask[top:bottom, left:right] = True
    return mask


def wire_response(clean, ignore=None, *, window=WIRE_WINDOW, blur=WIRE_BLUR):
    """Black top-hat of the lightly blurred cleaned frame; zero on ignored pixels."""
    gray = np.asarray(clean, dtype=np.float32)
    if blur > 0:
        gray = gaussian(gray, blur)
    response = black_tophat(gray, window)
    if ignore is not None:
        response = np.where(ignore, 0.0, response)
    return response.astype(np.float32)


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
    """8-connected pieces of ``mask`` with pixel count, width, length and elongation."""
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
        shapes.append({
            "label": index,
            "pixels": pixels,
            "width": width,
            "length": length,
            "elongation": length / width,
        })
    return labels, shapes


def select_pieces(mask, *, width_range, min_length, min_elongation):
    """Pieces of ``mask`` whose width, length and elongation fit."""
    labels, shapes = piece_shapes(mask)
    keep = np.zeros(int(labels.max()) + 1, dtype=bool)
    for shape in shapes:
        keep[shape["label"]] = (
            width_range[0] <= shape["width"] <= width_range[1]
            and shape["length"] >= min_length
            and shape["elongation"] >= min_elongation
        )
    return keep[labels]


def keep_recurring(masks, *, radius, min_support):
    """For each frame's mask, the pieces that recur in at least ``min_support`` other frames."""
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
            hits = np.bincount(
                flat,
                weights=other.ravel().astype(np.float64),
                minlength=count + 1,
            )
            support += hits >= 0.5 * sizes
        keep = support >= min_support
        keep[0] = False
        out.append(keep[labels])
    return out


def geodesic_distance(region, sources):
    """Shortest path length inside ``region`` from any ``sources`` pixel; inf if unreachable.

    Steps to the eight neighbours cost their Euclidean length. The pixel graph
    goes to scipy's compiled Dijkstra, which returns the lengths a Python heap
    over ``NEIGHBOURS`` does, bit for bit (tests/test_wire_localization.py).
    """
    region = np.asarray(region, dtype=bool)
    sources = np.asarray(sources, dtype=bool)
    if sources.shape != region.shape:
        raise ValueError("sources size must match the region")
    distance = np.full(region.shape, np.inf)
    start = sources & region
    if not start.any():
        return distance
    box = _bounds(region)
    inside = region[box]
    height, width = inside.shape
    # Region pixels are the graph nodes, numbered in raster order.
    node = np.cumsum(inside.ravel()).reshape(inside.shape) - 1
    count = int(node[-1, -1]) + 1
    tails, heads, steps = [], [], []
    for dy, dx, step in HALF_NEIGHBOURS:
        here = (slice(0, height - dy), slice(max(-dx, 0), width - max(dx, 0)))
        there = (slice(dy, height), slice(max(dx, 0), width - max(-dx, 0)))
        linked = inside[here] & inside[there]
        tails.append(node[here][linked])
        heads.append(node[there][linked])
        steps.append(np.full(len(tails[-1]), step))
    graph = sparse.csr_matrix(
        (np.concatenate(steps), (np.concatenate(tails), np.concatenate(heads))), shape=(count, count))
    lengths = csgraph.dijkstra(graph, directed=False, indices=node[start[box]], min_only=True)
    distance[box][inside] = lengths
    return distance


def farthest_point(distance, mask):
    """(x, y) of the ``mask`` pixel with the largest finite ``distance``, or None."""
    values = np.where(mask & np.isfinite(distance), distance, -1.0)
    index = int(np.argmax(values))
    if values.flat[index] < 0:
        return None
    y, x = np.unravel_index(index, values.shape)
    return int(x), int(y)


def relative_stages(cleans, ignores, options=None):
    """Per frame: top-hat response, ``thin``, ``recurring`` and ``faint`` pieces."""
    o = merged_options(RELATIVE_WIRE, options)
    stages = []
    for clean, ignore in zip(cleans, ignores):
        response = wire_response(clean, ignore)
        values = response[~ignore]
        top = float(np.quantile(values, 0.999)) if values.size else 0.0

        def pieces(low, high, length, elongation):
            mask = hysteresis(
                response,
                max(low * top, o["min_contrast"] / 2),
                max(high * top, o["min_contrast"]),
            )
            return select_pieces(
                mask,
                width_range=o["width_range"],
                min_length=length,
                min_elongation=elongation,
            )

        stages.append({
            "response": response,
            "thin": pieces(o["low"], o["high"], o["min_length"], o["min_elongation"]),
            "faint": pieces(o["faint_low"], o["faint_high"], o["faint_length"], o["faint_elongation"]),
        })
    recurring = keep_recurring(
        [stage["thin"] for stage in stages],
        radius=o["recur_radius"],
        min_support=o["min_support"] if len(stages) > 1 else 0,
    )
    for stage, mask in zip(stages, recurring):
        stage["recurring"] = mask
    return stages


def rank_pieces(mask, response):
    """(labels, ranking): pieces by total response (contrast x length), strongest first."""
    labels, count = label_pieces(mask)
    if count == 0:
        return labels, []
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    totals = np.bincount(
        labels.ravel(),
        weights=np.asarray(response, dtype=np.float64).ravel(),
        minlength=count + 1,
    )
    ranking = [
        {"label": label, "score": float(totals[label]), "pixels": int(sizes[label])}
        for label in range(1, count + 1)
    ]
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
        x, y = farthest_point(geodesic_distance(local, seed), local)
        ends.append((x + left, y + top))
        seed = np.zeros(local.shape, dtype=bool)
        seed[y, x] = True
    return tuple(ends)


def select_wire(stages, depths):
    """Choose the newest frame's strongest recurring thin piece."""
    newest = stages[-1]
    labels, ranking = rank_pieces(newest["recurring"], newest["response"])
    if not ranking:
        empty = np.zeros(newest["recurring"].shape, dtype=bool)
        return {"wire": empty, "seed": empty, "tip": None, "tip_kind": "no wire", "motion": []}
    seed = labels == ranking[0]["label"]
    ends = piece_ends(seed)
    height, width = seed.shape
    inset = [min(x, y, width - 1 - x, height - 1 - y) for x, y in ends]
    index = int(np.argmax(inset))
    return {"wire": seed, "seed": seed, "tip": ends[index], "tip_kind": "border", "motion": []}


def end_distances(piece):
    """(ends, first, second): the two ends of ``piece`` and the geodesic distance from each."""
    piece = np.asarray(piece, dtype=bool)
    ends = piece_ends(piece)
    maps = []
    for x, y in ends:
        seed = np.zeros(piece.shape, dtype=bool)
        seed[y, x] = True
        maps.append(geodesic_distance(piece, seed))
    return ends, maps[0], maps[1]


def piece_midpoint(piece):
    """(x, y) of the ``piece`` pixel halfway along its longest path."""
    piece = np.asarray(piece, dtype=bool)
    _, first, second = end_distances(piece)
    worst = np.where(piece, np.maximum(first, second), np.inf)
    y, x = np.unravel_index(int(np.argmin(worst)), worst.shape)
    return int(x), int(y)


def _effective_margin(shape, margin=EDGE_MARGIN):
    limit = (min(shape) - 1) // 2
    return min(margin, max(limit, 0))


def clamped_crop_box(center, width, height, size=CROP_SIZE):
    """Clamped square (left, top, right, bottom) crop box centered near ``center``."""
    crop = min(size, width, height)
    left = min(max(center[0] - crop // 2, 0), width - crop)
    top = min(max(center[1] - crop // 2, 0), height - crop)
    return (left, top, left + crop, top + crop)


def fit_static_mask(dataset, *, margin=EDGE_MARGIN, shift_pad=SHIFT_PAD):
    """Fit the static overlay mask on training episodes, matching notebook 08."""
    stats = StaticPixels()
    episodes = set()
    frame_size = None
    for position, row in enumerate(dataset.indices):
        episode = dataset.records[row]["episode"]
        if episode in episodes:
            continue
        episodes.add(episode)
        _, latest, _ = dataset.read_goal_and_latest(position)
        frame_size = latest.size
        stats.add(gray_array(latest))
    if frame_size is None:
        raise ValueError("fit_static_mask needs at least one training case")
    shape = (frame_size[1], frame_size[0])
    static = stats.mask() if stats.count >= 2 else np.zeros(shape, dtype=bool)
    edge = edge_mask(shape, _effective_margin(shape, margin))
    auto_boxes, _ = overlay_boxes(static, edge)
    boxes = list(auto_boxes)
    if frame_size == NATIVE_SIZE:
        boxes.extend(MANUAL_BOXES.values())
    if not boxes:
        return static
    return static | dilate(box_mask(shape, boxes), shift_pad)


def _bounds(mask, pad=0):
    """Slices of the bounding box of ``mask`` grown by ``pad``, or None if it is empty."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return None
    return (
        slice(max(int(rows[0]) - pad, 0), int(rows[-1]) + 1 + pad),
        slice(max(int(cols[0]) - pad, 0), int(cols[-1]) + 1 + pad),
    )


def _coded_pieces(code, **shape):
    """``select_pieces`` of the hysteresis of a threshold code (1: >= low, 2: >= high)."""
    kept = hysteresis(code, 1, 2)
    out = np.zeros(kept.shape, dtype=bool)
    # One background pixel around the pieces keeps their distance transform unchanged.
    box = _bounds(kept, 1)
    if box is not None:
        out[box] = select_pieces(kept[box], **shape)
    return out


def recurring_pieces(masks, *, radius, min_support, device="cpu"):
    """``keep_recurring`` with the dilation and the overlap lookups batched on ``device``."""
    labelled = [label_pieces(mask) for mask in masks]
    out = [np.zeros(mask.shape, dtype=bool) for mask in masks]
    if not any(count for _, count in labelled):
        return out
    device = torch.device(device)
    with torch.inference_mode():
        near = torch.from_numpy(np.stack(masks)[:, None]).to(device).float()
        if radius > 0:
            # Padding never wins a max, like scipy's reflected edge (it repeats window pixels).
            size = 2 * radius + 1
            near = F.max_pool2d(near, (1, size), stride=1, padding=(0, radius))
            near = F.max_pool2d(near, (size, 1), stride=1, padding=(radius, 0))
        near = near[:, 0] > 0
        for index, (labels, count) in enumerate(labelled):
            if count == 0:
                continue
            ys, xs = np.nonzero(labels)
            piece = labels[ys, xs]
            sizes = np.bincount(piece, minlength=count + 1)
            hits = near[:, torch.from_numpy(ys).to(device), torch.from_numpy(xs).to(device)].cpu().numpy()
            support = np.zeros(count + 1, dtype=np.int64)
            for other_index, other in enumerate(hits):
                if other_index != index:
                    support += 2 * np.bincount(piece[other], minlength=count + 1) >= sizes
            keep = support >= min_support
            keep[0] = False
            out[index] = keep[labels]
    return out


def newest_recurring(masks, *, radius, min_support):
    """``keep_recurring(masks, ...)[-1]``, computed only around the newest frame's pieces."""
    newest = masks[-1]
    out = np.zeros(newest.shape, dtype=bool)
    box = _bounds(newest)
    if box is None:
        return out
    labels, count = label_pieces(newest[box])
    ys, xs = np.nonzero(labels)
    piece = labels[ys, xs]
    sizes = np.bincount(piece, minlength=count + 1)
    # Whatever lies within ``radius`` of a piece pixel is inside the box grown by ``radius``.
    window = tuple(slice(max(side.start - radius, 0), side.stop + radius) for side in box)
    ys, xs = ys + box[0].start - window[0].start, xs + box[1].start - window[1].start
    support = np.zeros(count + 1, dtype=np.int64)
    for other in masks[:-1]:
        near = dilate(other[window], radius)[ys, xs]
        support += 2 * np.bincount(piece[near], minlength=count + 1) >= sizes
    keep = support >= min_support
    keep[0] = False
    out[box] = keep[labels]
    return out


def _piece_kinds(o, faint):
    """(name, low, high, min_length, min_elongation) of the piece kinds to extract."""
    kinds = [("thin", o["low"], o["high"], o["min_length"], o["min_elongation"])]
    if faint:
        kinds.append(("faint", o["faint_low"], o["faint_high"], o["faint_length"], o["faint_elongation"]))
    return kinds


def wire_codes(clean, ignore, options=None, *, faint=False):
    """Dense half of the wire stages, on the device of the refilled frames ``clean`` [N,1,H,W].

    Returns the top-hat response [N,1,H,W], zero on ignored pixels, and uint8
    threshold codes [N,K,H,W] with one channel per piece kind (``thin``, then
    ``faint`` if asked): 1 where the response reaches the kind's low level and
    2 where it reaches the high one.
    """
    o = merged_options(RELATIVE_WIRE, options)
    kinds = _piece_kinds(o, faint)
    if WIRE_BLUR > 0:
        clean = torch_ops.gaussian(clean, WIRE_BLUR)
    response = torch_ops.black_tophat(clean, WIRE_WINDOW)
    response = torch.where(ignore, torch.zeros_like(response), response)
    tops = torch_ops.masked_quantile(response, ~ignore, 0.999)
    # numpy compares a float32 frame with these levels rounded to float32.
    lows = [[max(kind[1] * top, o["min_contrast"] / 2) for kind in kinds] for top in tops]
    highs = [[max(kind[2] * top, o["min_contrast"]) for kind in kinds] for top in tops]
    above = [
        response >= torch.from_numpy(np.array(levels, dtype=np.float32)).to(response.device)[:, :, None, None]
        for levels in (lows, highs)
    ]
    return response, above[0].to(torch.uint8) + above[1].to(torch.uint8)


def thin_pieces(code):
    """The ``thin`` pieces of one frame, from its default-option threshold code [H,W]."""
    o = RELATIVE_WIRE
    return _coded_pieces(code, width_range=o["width_range"], min_length=o["min_length"],
                         min_elongation=o["min_elongation"])


def wire_crop_box(thin, response, *, crop_size=CROP_SIZE):
    """Clamped crop box of one case, from its frames' ``thin`` pieces (oldest first) and newest response.

    The box centers on the midpoint of the newest frame's strongest recurring
    piece, or on the frame when no piece recurs.
    """
    o = RELATIVE_WIRE
    recurring = newest_recurring(thin, radius=o["recur_radius"],
                                 min_support=o["min_support"] if len(thin) > 1 else 0)
    height, width = recurring.shape
    center = (width // 2, height // 2)
    # Piece labels, scores and geodesics only depend on the pieces' bounding box.
    box = _bounds(recurring)
    if box is not None:
        labels, ranking = rank_pieces(recurring[box], response[box])
        x, y = piece_midpoint(labels == ranking[0]["label"])
        center = (x + box[1].start, y + box[0].start)
    return clamped_crop_box(center, width, height, size=crop_size)


def batched_stages(grays, ignores, options=None, *, device="cpu", faint=True):
    """``relative_stages`` of the cleaned ``grays``, with the dense pixel math batched on ``device``.

    ``grays`` are same-sized raw gray frames and ``ignores`` their ignore
    masks; the frames are cleaned here. ``faint=False`` skips the ``faint``
    pieces, which do not affect ``thin`` or ``recurring``.
    """
    o = merged_options(RELATIVE_WIRE, options)
    kinds = _piece_kinds(o, faint)
    device = torch.device(device)
    with torch.inference_mode(), torch_ops.exact_float32():
        gray = torch.from_numpy(np.stack(grays)[:, None]).to(device)
        ignore = torch.from_numpy(np.stack(ignores)[:, None]).to(device)
        response, codes = wire_codes(torch_ops.smooth_fill(gray, ignore), ignore, o, faint=faint)
        codes = codes.cpu().numpy()
        responses = response[:, 0].cpu().numpy()
    stages = []
    for frame, code in zip(responses, codes):
        stage = {"response": frame}
        for (name, _, _, length, elongation), marks in zip(kinds, code):
            stage[name] = _coded_pieces(
                marks,
                width_range=o["width_range"],
                min_length=length,
                min_elongation=elongation,
            )
        stages.append(stage)
    recurring = recurring_pieces(
        [stage["thin"] for stage in stages],
        radius=o["recur_radius"],
        min_support=o["min_support"] if len(stages) > 1 else 0,
        device=device,
    )
    for stage, mask in zip(stages, recurring):
        stage["recurring"] = mask
    return stages


def localize_wire_crop(history, depth_relative_mm, *, static_mask=None,
                       crop_size=CROP_SIZE, margin=EDGE_MARGIN, device="cpu"):
    """Locate the strongest recurring wire piece across history and return a clamped crop box.

    The dense pixel math of all frames runs as one batch on ``device``. Only
    what the crop needs is computed: the ``thin`` pieces of every frame and
    the recurrence of the newest one. ``batch_preparation`` runs the same
    steps for many cases at once.
    """
    grays, ignores = [], []
    for image in history:
        gray = gray_array(image)
        eff_margin = _effective_margin(gray.shape, margin)
        ignores.append(ignore_mask(gray, static=static_mask, margin=eff_margin, cursor=CURSOR))
        grays.append(gray)
    device = torch.device(device)
    with torch.inference_mode(), torch_ops.exact_float32():
        gray = torch.from_numpy(np.stack(grays)[:, None]).to(device)
        ignore = torch.from_numpy(np.stack(ignores)[:, None]).to(device)
        response, codes = wire_codes(torch_ops.smooth_fill(gray, ignore), ignore)
        codes = codes[:, 0].cpu().numpy()
        newest = response[-1, 0].cpu().numpy()
    return wire_crop_box([thin_pieces(code) for code in codes], newest, crop_size=crop_size)

"""Wire-piece localization from notebooks/results/08_wire_piece_localization.ipynb.

Direct port of Technique 8: across all six cleaned history frames (f1 to f6),
extract thin dark segments via 7 px black top-hat hysteresis that recur across
history frames, select the strongest recurring segment by total top-hat
response, and return a clamped 512x512 crop box centered on its geodesic
midpoint (falling back to the frame center if no recurring piece is found).

``localize_wire_crop`` runs the dense pixel math of all history frames as one
PyTorch batch (``batched_stages``), so it can use the GPU: refilling ignored
pixels, the blur, the top-hat, its 99.9th percentile, the hysteresis
thresholds and the ridge distances that measure piece widths
(``code_crests``). It mirrors the scipy.ndimage arithmetic of the numpy
functions here, which stay as the reference (tests/test_wire_localization.py).
On the CPU, connected pieces are labelled once per frame and geodesics run
scipy's Dijkstra on the chosen piece's pixel graph. On a CUDA device the
pieces, their shapes, their recurrence and the strongest piece are found
there too (``guidewire.data.device_pieces``, by way of ``clean_stages`` and
``device_crop_box``); only the geodesics of the one chosen piece, a few
thousand pixels, run on the host.
"""

import contextlib
import heapq
import math

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
import torch
import torch.nn.functional as F

from guidewire.data import crest_kernels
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
CREST_REACH = WIRE_WINDOW // 2 + 1
CREST_UNKNOWN = 255
EIGHT = np.ones((3, 3), dtype=bool)
NEIGHBOURS = tuple(
    (dy, dx, math.hypot(dy, dx))
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if dy or dx
)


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


def region_graph(region):
    """(ys, xs, graph): ``region``'s pixels in raster order and its 8-neighbour steps between them."""
    region = np.asarray(region, dtype=bool)
    ys, xs = np.nonzero(region)
    if not len(ys):
        return ys, xs, sparse.csr_matrix((0, 0))
    top, left = int(ys[0]), int(xs.min())
    # Node numbers on the bounding box, with a ring of -1 so no step leaves the array.
    node = np.full((int(ys[-1]) - top + 3, int(xs.max()) - left + 3), -1, dtype=np.int64)
    rows, cols = ys - top + 1, xs - left + 1
    node[rows, cols] = np.arange(len(ys))
    starts, ends, steps = [], [], []
    for dy, dx, step in NEIGHBOURS:
        end = node[rows + dy, cols + dx]
        found = np.flatnonzero(end >= 0)
        starts.append(found)
        ends.append(end[found])
        steps.append(np.full(len(found), step))
    # Each (start, end) pair occurs once, so building the matrix sums nothing.
    graph = sparse.csr_matrix(
        (np.concatenate(steps), (np.concatenate(starts), np.concatenate(ends))),
        shape=(len(ys), len(ys)),
    )
    return ys, xs, graph


def geodesic_distance(region, sources, *, graph=None, impl="graph"):
    """Shortest path length inside ``region`` from any ``sources`` pixel; inf if unreachable.

    ``impl="graph"`` runs scipy's Dijkstra on ``region_graph(region)``, which
    ``graph`` may supply to reuse it; ``impl="heap"`` is the original pure-Python
    search. Both settle each pixel at the least left-to-right float64 sum of
    1 and sqrt(2) steps over all paths, since adding a positive step never
    lowers a sum or reorders two sums, so the maps are bitwise identical.
    """
    region = np.asarray(region, dtype=bool)
    sources = np.asarray(sources, dtype=bool)
    if sources.shape != region.shape:
        raise ValueError("sources size must match the region")
    distance = np.full(region.shape, np.inf)
    if impl == "heap":
        return _geodesic_heap(region, sources, distance)
    if impl != "graph":
        raise ValueError("impl must be 'graph' or 'heap'")
    ys, xs, graph = region_graph(region) if graph is None else graph
    start = np.flatnonzero(sources[ys, xs])
    if len(start):
        distance[ys, xs] = csgraph.dijkstra(graph, indices=start, min_only=True)
    return distance


def _geodesic_heap(region, sources, distance):
    """The original heap search of ``geodesic_distance``, writing into the all-inf ``distance``."""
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
    """Choose the newest frame's strongest recurring thin piece.

    ``end_distances`` holds that piece's ``end_distances`` (None without a
    piece), for callers that go on to its tip direction or its midpoint.
    """
    newest = stages[-1]
    seed = strongest_piece(newest["recurring"], newest["response"], newest.get("recurring_pixels"))
    if seed is None:
        empty = np.zeros(newest["recurring"].shape, dtype=bool)
        return {"wire": empty, "seed": empty, "tip": None, "tip_kind": "no wire", "motion": [],
                "end_distances": None}
    distances = end_distances(seed)
    ends = distances[0]
    height, width = seed.shape
    inset = [min(x, y, width - 1 - x, height - 1 - y) for x, y in ends]
    index = int(np.argmax(inset))
    return {"wire": seed, "seed": seed, "tip": ends[index], "tip_kind": "border", "motion": [],
            "end_distances": distances}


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


def code_crests(codes, reach=CREST_REACH, *, impl="auto"):
    """Squared ridge distances of threshold codes [N,K,H,W], as uint8 on their device.

    This is the dense half of ``piece_shapes`` for every piece of ``codes > 0``
    at once. A ridge pixel, one with no 8-neighbour farther from the
    background, holds its squared Euclidean distance to the nearest
    background pixel; every other pixel holds 0. The distance is searched in
    a window of ``reach`` pixels each way, which holds the nearest background
    pixel whenever the found one is nearer than ``reach + 1`` pixels. A piece
    pixel that fails this holds ``CREST_UNKNOWN`` and ``_frame_pieces`` then
    measures that frame with scipy's distance transform.

    ``impl="triton"`` runs three fused CUDA kernels, ``impl="torch"`` the
    reference per-offset passes; ``"auto"`` picks Triton when it can. Both are
    integer arithmetic over the same window and agree exactly.
    """
    if impl == "auto":
        impl = "triton" if crest_kernels.available(codes, reach) else "torch"
    if impl == "triton":
        return crest_kernels.code_crests(codes, reach, CREST_UNKNOWN)
    if impl != "torch":
        raise ValueError("impl must be 'auto', 'triton' or 'torch'")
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
    """(mask, pixels) of ``_coded_pieces`` from the ``code_crests`` of ``code``; None if a distance is unknown.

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
    # Match the contiguous raster labels of the retained mask on the device.
    flat, piece = flat[chosen], np.cumsum(keep, dtype=np.int32)[piece[chosen]]
    out.ravel()[flat] = True
    return out, (*np.divmod(flat, code.shape[1]), piece)


def _frame_pieces(code, crest, **shape):
    """(mask, pixels) of ``_coded_pieces(code, **shape)``, as ``_crest_pieces`` returns them.

    Frames with a piece too wide for the crest search use the original
    distance transform and label the selected mask instead.
    """
    result = _crest_pieces(code, crest, **shape)
    if result is None:
        mask = _coded_pieces(code, **shape)
        labels = np.zeros(mask.shape, dtype=np.int32)
        box = _bounds(mask)
        if box is not None:
            labels[box], _ = label_pieces(mask[box])
        ys, xs = np.nonzero(mask)
        result = mask, (ys, xs, labels[ys, xs])
    return result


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


def _near(mask, radius):
    """``dilate(mask, radius).ravel()``, dilating only the mask's bounding box grown by ``radius``.

    Rows and columns outside that box are farther than ``radius`` from the
    mask, so clipping the shifts there drops only False pixels.
    """
    out = np.zeros(mask.shape, dtype=bool)
    box = _bounds(mask, max(radius, 0))
    if box is not None:
        out[box] = _dilated(mask[box], radius)
    return out.ravel()


def _support(pixels, nears, index, width):
    """(sizes, support) per piece of frame ``index``'s ``pixels``.

    ``support`` counts the other frames whose flat dilated mask in ``nears``
    covers at least half of the piece.
    """
    ys, xs, piece = pixels
    flat = ys * width + xs
    sizes = np.bincount(piece)
    support = np.zeros_like(sizes)
    for other, near in enumerate(nears):
        if other != index:
            support += 2 * np.bincount(piece[near[flat]], minlength=len(sizes)) >= sizes
    return sizes, support


def _strongest_piece(shape, pixels, keep, response):
    """Mask of the ``keep`` piece with the largest total ``response``; ties go to the first in raster order.

    Like ``rank_pieces``, each piece's float64 total adds its pixels in
    raster order, so the totals and the choice are the same.
    """
    ys, xs, piece = pixels
    out = np.zeros(shape, dtype=bool)
    if not keep.any():
        return out
    scores = np.bincount(piece, weights=response[ys, xs].astype(np.float64), minlength=len(keep))
    best = int(np.argmax(np.where(keep, scores, -np.inf)))
    out.ravel()[(ys * shape[1] + xs)[piece == best]] = True
    return out


def recurring_pieces(masks, *, radius, min_support, device="cpu", pixels=None, pool=None, kept=None):
    """``keep_recurring`` with the dilation and the overlap lookups batched on ``device``.

    ``pixels`` holds each mask's ``_piece_pixels`` when the caller has them.
    A list given as ``kept`` receives the ``_piece_pixels`` of each returned mask.
    On the CPU the masks are dilated by ``_dilated`` and each frame reads the
    other frames' dilations at its own pixels, frame by frame on the threads
    of the executor ``pool`` if one is given.
    """
    if pixels is None:
        pixels = [_piece_pixels(mask) for mask in masks]
    out = [np.zeros(mask.shape, dtype=bool) for mask in masks]
    if kept is not None:
        kept[:] = [tuple(part[:0] for part in frame) for frame in pixels]
    if not any(len(ys) for ys, _, _ in pixels):
        return out
    device = torch.device(device)
    run = map if pool is None else pool.map
    if device.type == "cpu":
        near = list(run(lambda mask: _dilated(mask, radius).ravel(), masks))
        width = out[0].shape[1]

        def overlaps(index):
            """Per other frame, which of this frame's pixels lie in that frame's dilation."""
            ys, xs, _ = pixels[index]
            flat = ys * width + xs
            return [dilated[flat] for other, dilated in enumerate(near) if other != index]
    else:
        with torch.inference_mode():
            near = torch.from_numpy(np.stack(masks)[:, None]).to(device).float()
            if radius > 0:
                # Padding never wins a max, like scipy's reflected edge (it repeats window pixels).
                size = 2 * radius + 1
                near = F.max_pool2d(near, (1, size), stride=1, padding=(0, radius))
                near = F.max_pool2d(near, (size, 1), stride=1, padding=(radius, 0))
            # One lookup for the pixels of every frame: [frames, pixels].
            ys = torch.from_numpy(np.concatenate([ys for ys, _, _ in pixels])).to(device)
            xs = torch.from_numpy(np.concatenate([xs for _, xs, _ in pixels])).to(device)
            hits = (near[:, 0, ys, xs] > 0).cpu().numpy()
        starts = np.cumsum([0] + [len(ys) for ys, _, _ in pixels])

        def overlaps(index):
            return [row[starts[index]:starts[index + 1]] for other, row in enumerate(hits) if other != index]

    def recur(index):
        ys, xs, piece = pixels[index]
        if not len(ys):
            return
        count = int(piece.max())
        sizes = np.bincount(piece, minlength=count + 1)
        support = np.zeros(count + 1, dtype=np.int64)
        for other in overlaps(index):
            support += 2 * np.bincount(piece[other], minlength=count + 1) >= sizes
        keep = support >= min_support
        keep[0] = False
        chosen = keep[piece]
        ys, xs, piece = ys[chosen], xs[chosen], piece[chosen]
        out[index][ys, xs] = True
        if kept is not None:
            kept[index] = (ys, xs, piece)

    list(run(recur, range(len(masks))))
    return out


def wire_codes(clean, ignore, options=None, *, faint=False):
    """Shared dense response and threshold codes for already refilled history frames."""
    o = merged_options(RELATIVE_WIRE, options)
    kinds = [("thin", o["low"], o["high"], o["min_length"], o["min_elongation"])]
    if faint:
        kinds.append(("faint", o["faint_low"], o["faint_high"], o["faint_length"], o["faint_elongation"]))
    if WIRE_BLUR > 0:
        clean = torch_ops.gaussian(clean, WIRE_BLUR)
    response = torch_ops.black_tophat(clean, WIRE_WINDOW).masked_fill_(ignore, 0.0)
    tops = torch_ops.masked_quantile(response, ~ignore, 0.999)
    # numpy compares a float32 frame with these levels rounded to float32.
    lows = [[max(kind[1] * top, o["min_contrast"] / 2) for kind in kinds] for top in tops]
    highs = [[max(kind[2] * top, o["min_contrast"]) for kind in kinds] for top in tops]
    # Both levels in one upload: [2, N, K, 1, 1].
    levels = torch.from_numpy(np.array([lows, highs], dtype=np.float32)).to(clean.device)[..., None, None]
    codes = (response >= levels[0]).to(torch.uint8) + (response >= levels[1]).to(torch.uint8)
    return response, codes, kinds, o


def _piece_stages(grays, ignores, options=None, *, device="cpu", faint=True):
    """(stages, pixels, recurs): ``batched_stages``, the ``thin`` pixels and which pieces recur.

    Per frame, ``pixels`` is ``(ys, xs, piece)`` of ``_frame_pieces`` and
    ``recurs`` a boolean per piece number. The pieces come from the device's
    ``code_crests``; recurrence counts piece pixels near the other frames'
    windowed dilations, as ``recurring_pieces`` does over relabelled masks.
    Pieces keep one number per connected component of the mask, so the same
    pieces recur and the masks are identical.
    """
    device = torch.device(device)
    with torch.inference_mode(), torch_ops.exact_float32():
        gray = torch.from_numpy(np.stack(grays)[:, None]).to(device)
        ignore = torch.from_numpy(np.stack(ignores)[:, None]).to(device)
        clean = torch_ops.smooth_fill(gray, ignore)
        response, codes, kinds, o = wire_codes(clean, ignore, options, faint=faint)
        # Integer passes; off CUDA the CPU tensors serve every backend alike.
        crests = code_crests(codes if codes.is_cuda else codes.cpu()).cpu().numpy()
        codes = codes.cpu().numpy()
        responses = response[:, 0].cpu().numpy()
    stages, pixels = [], []
    for frame, code, crest in zip(responses, codes, crests):
        stage = {"response": frame}
        for (name, _, _, length, elongation), marks, ridge in zip(kinds, code, crest):
            stage[name], found = _frame_pieces(
                marks, ridge, width_range=o["width_range"], min_length=length, min_elongation=elongation)
            if name == "thin":
                pixels.append(found)
        stages.append(stage)
    width = responses.shape[-1]
    nears = [_near(stage["thin"], o["recur_radius"]) for stage in stages]
    min_support = o["min_support"] if len(stages) > 1 else 0
    recurs = []
    for index, (stage, found) in enumerate(zip(stages, pixels)):
        sizes, support = _support(found, nears, index, width)
        keep = (sizes > 0) & (support >= min_support)
        ys, xs, piece = found
        recurring = np.zeros(stage["thin"].shape, dtype=bool)
        recurring.ravel()[(ys * width + xs)[keep[piece]]] = True
        stage["recurring"] = recurring
        stage["thin_pixels"] = found
        stage["recurring_pixels"] = tuple(values[keep[piece]] for values in found)
        recurs.append(keep)
    return stages, pixels, recurs


def batched_stages(grays, ignores, options=None, *, device="cpu", faint=True, impl="crest"):
    """``relative_stages`` of the cleaned ``grays``, with the dense pixel math batched on ``device``.

    ``grays`` are same-sized raw gray frames and ``ignores`` their ignore
    masks; the frames are cleaned here. ``faint=False`` skips the ``faint``
    pieces, which do not affect ``thin`` or ``recurring``. ``impl="crest"``
    measures pieces from ``code_crests`` (``_piece_stages``); ``impl="scipy"``
    is the original per-piece distance transform and relabelling.
    """
    if impl == "crest" and torch.device(device).type == "cuda":
        # The pieces and their recurrence are found on the GPU; the stages hold the same masks.
        with torch.inference_mode(), torch_ops.exact_float32():
            gray = torch.from_numpy(np.stack(grays)[:, None]).to(device)
            ignore = torch.from_numpy(np.stack(ignores)[:, None]).to(device)
            return clean_stages(torch_ops.smooth_fill(gray, ignore), ignore, options, faint=faint)
    if impl == "crest":
        return _piece_stages(grays, ignores, options, device=device, faint=faint)[0]
    if impl != "scipy":
        raise ValueError("impl must be 'crest' or 'scipy'")
    device = torch.device(device)
    with torch.inference_mode(), torch_ops.exact_float32():
        gray = torch.from_numpy(np.stack(grays)[:, None]).to(device)
        ignore = torch.from_numpy(np.stack(ignores)[:, None]).to(device)
        clean = torch_ops.smooth_fill(gray, ignore)
        response, codes, kinds, o = wire_codes(clean, ignore, options, faint=faint)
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


def _box_midpoint(piece):
    """``piece_midpoint`` of a piece that fills its bounding box, with three geodesics instead of four.

    ``piece_ends`` already measures the geodesic from the first end; with no
    bounding-box offset it is the same array ``end_distances`` recomputes.
    """
    def seeded(x, y):
        seed = np.zeros(piece.shape, dtype=bool)
        seed[y, x] = True
        return geodesic_distance(piece, seed)

    ys, xs = np.nonzero(piece)
    first_end = farthest_point(seeded(int(xs[0]), int(ys[0])), piece)
    first = seeded(*first_end)
    second = seeded(*farthest_point(first, piece))
    worst = np.where(piece, np.maximum(first, second), np.inf)
    y, x = np.unravel_index(int(np.argmin(worst)), worst.shape)
    return int(x), int(y)


def localize_wire_crop(history, depth_relative_mm, *, static_mask=None, crop_size=CROP_SIZE,
                       margin=EDGE_MARGIN, device="cpu", return_fallback=False, lock=None):
    """Locate the strongest recurring wire piece across history and return a clamped crop box.

    Optionally report whether the frame center was used because no piece recurred.
    ``lock`` (e.g. a threading.Lock) guards only the batched device stages, so
    callers can overlap the CPU masks and geodesics of several cases.
    """
    grays, ignores = [], []
    for image in history:
        gray = gray_array(image)
        eff_margin = _effective_margin(gray.shape, margin)
        ignores.append(ignore_mask(gray, static=static_mask, margin=eff_margin, cursor=CURSOR))
        grays.append(gray)
    with lock or contextlib.nullcontext():
        newest = batched_stages(grays, ignores, device=device, faint=False)[-1]
    height, width = grays[-1].shape
    center = (width // 2, height // 2)
    box = _bounds(newest["recurring"])
    if box is not None:
        labels, ranking = rank_pieces(newest["recurring"][box], newest["response"][box])
        # The crop uses the midpoint only. Avoid computing and ordering a tip,
        # and restrict the geodesic maps to the selected component.
        piece = labels == ranking[0]["label"]
        piece_box = _bounds(piece)
        x, y = _box_midpoint(piece[piece_box])
        center = (x + piece_box[1].start + box[1].start,
                  y + piece_box[0].start + box[0].start)
    crop = clamped_crop_box(center, width, height, size=crop_size)
    return (crop, box is None) if return_fallback else crop


# Batched-preparation, device-piece and crop helpers shared with guidewire.data.batch_preparation,
# guidewire.data.device_pieces and the geometry descriptors.


# Each neighbouring pair once: right, down-left, down, down-right.
HALF_NEIGHBOURS = tuple(step for step in NEIGHBOURS if step[:2] > (0, 0))


def _nonzero(mask):
    """``np.nonzero`` of a bool [H, W] mask by way of its flat index, far quicker on a sparse mask."""
    return np.divmod(np.flatnonzero(mask), mask.shape[1])


def mask_pixels(mask):
    """``np.nonzero(mask)`` of a [H, W] mask, searched only inside its bounding box."""
    box = _bounds(mask)
    if box is None:
        return np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp)
    ys, xs = _nonzero(np.asarray(mask[box]) != 0)
    return ys + box[0].start, xs + box[1].start


def _piece_pixels(mask):
    """(ys, xs, piece): the pixels of ``mask`` in raster order and the label of each one's piece."""
    labels, _ = label_pieces(mask)
    ys, xs = _nonzero(np.asarray(mask) != 0)
    return ys, xs, labels[ys, xs]


def _pixel_graph(inside):
    """(graph, node): the 8-neighbour pixel graph of a bool region and each pixel's node number."""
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
    return graph, node


def _graph_distance(inside, pixel_graph, start):
    """``geodesic_distance`` inside a region's bounding box, on its ``_pixel_graph``."""
    graph, node = pixel_graph
    distance = np.full(inside.shape, np.inf)
    distance[inside] = csgraph.dijkstra(graph, directed=False, indices=node[start], min_only=True)
    return distance


def _local_ends(piece, both=False):
    """(ends, box, first, second): ``piece_ends`` with the distances it measured on the way.

    ``first`` is the geodesic distance from the first end inside the piece's
    bounding ``box``; its farthest pixel is the second end. ``second`` is the
    distance from the second end, measured only if ``both``. All searches run
    on one pixel graph of the piece.
    """
    piece = np.asarray(piece, dtype=bool)
    box = _bounds(piece)
    if box is None:
        raise ValueError("piece is empty")
    top, left = box[0].start, box[1].start
    local = piece[box]
    pixel_graph = _pixel_graph(local)

    def from_pixel(y, x):
        seed = np.zeros(local.shape, dtype=bool)
        seed[y, x] = True
        return _graph_distance(local, pixel_graph, seed)

    # Start from the piece's first pixel in raster order.
    ends, maps = [], [from_pixel(0, int(np.argmax(local[0])))]
    for _ in range(2):
        x, y = farthest_point(maps[-1], local)
        ends.append((x + left, y + top))
        if len(ends) == 1 or both:
            maps.append(from_pixel(y, x))
    return tuple(ends), box, maps[1], maps[2] if both else None


def _midpoint(piece, first, second):
    """``piece_midpoint`` from the geodesic distances of the piece's two ends."""
    box = _bounds(piece)
    worst = np.where(piece[box], np.maximum(first[box], second[box]), np.inf)
    y, x = np.unravel_index(int(np.argmin(worst)), worst.shape)
    return int(x) + box[1].start, int(y) + box[0].start


def strongest_piece(mask, response, pixels=None):
    """The piece of ``mask`` with the largest total ``response`` as a bool mask; None without pieces.

    It is ``labels == ranking[0]["label"]`` of ``rank_pieces``, labelled only
    inside the pieces' bounding box. ``pixels`` is the mask's ``_piece_pixels``
    when the caller has them: the same raster order adds up the same totals,
    and the pieces keep their order, so nothing is labelled again.
    """
    mask = np.asarray(mask)
    if pixels is not None:
        ys, xs, piece = pixels
        if not len(ys):
            return None
        totals = np.bincount(piece, weights=np.asarray(response)[ys, xs].astype(np.float64))
        # The first of equal totals wins, as in the ranking.
        best = np.argmax(np.where(np.bincount(piece) > 0, totals, -np.inf))
        chosen = piece == best
        out = np.zeros(mask.shape, dtype=bool)
        out[ys[chosen], xs[chosen]] = True
        return out
    box = _bounds(mask)
    if box is None:
        return None
    labels, ranking = rank_pieces(mask[box], np.asarray(response)[box])
    piece = np.zeros(mask.shape, dtype=bool)
    piece[box] = labels == ranking[0]["label"]
    return piece


def chosen_crop_box(chosen, *, crop_size=CROP_SIZE):
    """``wire_crop_box`` of the stages a ``select_wire`` result ``chosen`` came from.

    The crop centers on the same piece ``select_wire`` picks, so its end
    distances place the midpoint without measuring the piece again.
    """
    piece = chosen["seed"]
    height, width = piece.shape
    center = (width // 2, height // 2)
    if chosen["end_distances"] is not None:
        center = _midpoint(piece, *chosen["end_distances"][1:])
    return clamped_crop_box(center, width, height, size=crop_size)


def _piece_kinds(o, faint):
    """(name, low, high, min_length, min_elongation) of the piece kinds to extract."""
    kinds = [("thin", o["low"], o["high"], o["min_length"], o["min_elongation"])]
    if faint:
        kinds.append(("faint", o["faint_low"], o["faint_high"], o["faint_length"], o["faint_elongation"]))
    return kinds


def _coded_pixels(code, crest=None, **shape):
    """(mask, pixels): ``_coded_pieces`` with the mask's ``_piece_pixels``, which the crests give for free."""
    found = None if crest is None else _crest_pieces(code, crest, **shape)
    if found is None:
        mask = _coded_pieces(code, **shape)
        found = mask, _piece_pixels(mask)
    return found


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


def thin_pieces(code, crest=None):
    """The ``thin`` pieces of one frame, from its default-option threshold code [H,W].

    ``crest`` is that frame's ``code_crests``, when the caller computed them on the device.
    """
    o = RELATIVE_WIRE
    shape = dict(width_range=o["width_range"], min_length=o["min_length"], min_elongation=o["min_elongation"])
    return _coded_pieces(code, **shape) if crest is None else _frame_pieces(code, crest, **shape)[0]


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


def clean_stages(clean, ignore, options=None, *, faint=True, pool=None):
    """``batched_stages`` of frames refilled already: ``clean`` [N,1,H,W] and bool ``ignore``, on their device.

    A caller that refilled the frames for other filters too passes them here.
    ``pool`` is an executor whose threads extract the frames' pieces side by
    side (scipy releases the interpreter lock); without one they run in turn.
    """
    return piece_stages(dense_stages(clean, ignore, options, faint=faint), options,
                        faint=faint, device=clean.device, pool=pool)


def dense_stages(clean, ignore, options=None, *, faint=True):
    """Device half of ``clean_stages``: (responses [N,H,W], codes [N,K,H,W], crests [N,K,H,W]).

    ``piece_stages`` turns them into the stages. A caller with other device
    work for the same frames can run that while the pieces are extracted.
    The responses are numpy; on a GPU the codes and crests stay there as
    tensors, for ``coded_stages`` to find the pieces on it, and are numpy otherwise.
    """
    o = merged_options(RELATIVE_WIRE, options)
    with torch.inference_mode(), torch_ops.exact_float32():
        response, codes, _kinds, _options = wire_codes(clean, ignore, o, faint=faint)
        crests = code_crests(codes)
        if codes.device.type == "cpu":
            crests, codes = crests.numpy(), codes.numpy()
        responses = response[:, 0].cpu().numpy()
    return responses, codes, crests


def piece_stages(dense, options=None, *, faint=True, device="cpu", pool=None):
    """Host half of ``clean_stages``, from the ``dense_stages`` of the same options.

    The recurrence lookups run on ``device``; see ``clean_stages`` for ``pool``.
    """
    responses, codes, crests = dense
    return response_stages(coded_stages(codes, crests, options, faint=faint, device=device, pool=pool), responses)


def response_stages(stages, responses):
    """The ``coded_stages`` with each frame's top-hat ``response`` added: the stages of ``clean_stages``."""
    for stage, frame in zip(stages, responses):
        stage["response"] = frame
    return stages


def coded_stages(codes, crests, options=None, *, faint=True, device="cpu", pool=None, lap=None):
    """The pieces of ``piece_stages``, which need the codes and crests but no response.

    A caller can extract them while the responses are still on their way from the device.
    ``lap`` is called once the pieces are extracted, before their recurrence is counted.
    Codes and crests given as GPU tensors are worked on there (``device_pieces``).
    """
    o = merged_options(RELATIVE_WIRE, options)
    kinds = _piece_kinds(o, faint)
    if torch.is_tensor(codes):
        if codes.device.type != "cpu":
            return _device_stages(codes, crests, o, kinds, lap)
        codes, crests = codes.numpy(), crests.numpy()

    def pieces(job):
        marks, crest, (_, _, _, length, elongation) = job
        return _coded_pixels(marks, crest, width_range=o["width_range"], min_length=length,
                             min_elongation=elongation)

    jobs = [job for frame in zip(codes, crests) for job in zip(*frame, kinds)]
    found = iter(list(map(pieces, jobs) if pool is None else pool.map(pieces, jobs)))
    stages, thin_pixels = [], []
    for _ in codes:
        stage = {}
        for name, *_ in kinds:
            stage[name], pixels = next(found)
            if name == "thin":
                thin_pixels.append(pixels)
        stages.append(stage)
    if lap is not None:
        lap()
    kept = []
    recurring = recurring_pieces(
        [stage["thin"] for stage in stages],
        radius=o["recur_radius"],
        min_support=o["min_support"] if len(stages) > 1 else 0,
        device=device,
        pixels=thin_pixels,
        pool=pool,
        kept=kept,
    )
    # The pixels of both masks go with them, so ``strongest_piece`` labels neither again.
    for stage, mask, thin, pixels in zip(stages, recurring, thin_pixels, kept):
        stage["recurring"], stage["thin_pixels"], stage["recurring_pixels"] = mask, thin, pixels
    return stages


def _device_stages(codes, crests, o, kinds, lap):
    """``coded_stages`` of GPU codes and crests [N,K,H,W]: the pieces are found on the device.

    The stages hold the same numpy masks and piece pixels as on the host.
    """
    from guidewire.data import device_pieces

    stages = [{} for _ in range(len(codes))]
    with torch.inference_mode():
        for channel, (name, _, _, length, elongation) in enumerate(kinds):
            kept = device_pieces.coded_pieces(codes[:, channel], crests[:, channel], width_range=o["width_range"],
                                              min_length=length, min_elongation=elongation)
            if name == "thin":
                thin = kept
            for stage, mask in zip(stages, kept.cpu().numpy()):
                stage[name] = mask
        if lap is not None:
            lap()
        recurring, labels, offsets = device_pieces.recurring(
            thin, radius=o["recur_radius"], min_support=o["min_support"] if len(codes) > 1 else 0)
        thin_pixels = device_pieces.piece_pixels(thin, labels, offsets)
        recurring_pixels = device_pieces.piece_pixels(recurring, labels, offsets)
        for stage, mask, pixels, kept_pixels in zip(stages, recurring.cpu().numpy(), thin_pixels, recurring_pixels):
            stage["recurring"], stage["thin_pixels"], stage["recurring_pixels"] = mask, pixels, kept_pixels
    return stages


def device_crop_box(thin, response, *, crop_size=CROP_SIZE):
    """``wire_crop_box`` of one case from GPU tensors: its frames' ``thin`` pieces [T,H,W] and newest response [H,W].

    The recurrence and the strongest recurring piece of the newest frame are
    found on the device; only that piece's bounding box comes to the host
    for its geodesic midpoint.
    """
    from guidewire.data import device_pieces

    o = RELATIVE_WIRE
    height, width = thin.shape[-2:]
    center = (width // 2, height // 2)
    with torch.inference_mode():
        recurring, labels, offsets = device_pieces.recurring(
            thin, radius=o["recur_radius"], min_support=o["min_support"] if len(thin) > 1 else 0)
        responses = torch.zeros(thin.shape, dtype=response.dtype, device=response.device)
        responses[-1] = response
        piece = device_pieces.strongest(recurring, responses, labels, offsets)[-1]
        rows, cols = piece.any(1).nonzero().flatten(), piece.any(0).nonzero().flatten()
        if len(rows):
            top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
            x, y = piece_midpoint(piece[top:bottom, left:right].cpu().numpy())
            center = (x + left, y + top)
    return clamped_crop_box(center, width, height, size=crop_size)


def crop_box_from_wire_mask(mask, *, crop_size=CROP_SIZE):
    """Clamp a crop on the largest wire-mask component, or the frame center.

    The center is the geodesic midpoint of that component, matching the
    heuristic crop rule. An empty mask falls back to the frame center.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("wire mask must be a 2D array")
    height, width = mask.shape
    center = (width // 2, height // 2)
    if mask.any():
        labels, count = label_pieces(mask)
        if count > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = labels == int(np.argmax(sizes))
        box = _bounds(mask)
        x, y = piece_midpoint(mask[box])
        center = (x + box[1].start, y + box[0].start)
    return clamped_crop_box(center, width, height, size=crop_size)


def wire_crop_stages(history, *, static_mask=None, margin=EDGE_MARGIN, device="cpu"):
    """Prepare the recurring wire masks used for localization across history."""
    grays, ignores = [], []
    for image in history:
        gray = gray_array(image)
        eff_margin = _effective_margin(gray.shape, margin)
        ignores.append(ignore_mask(gray, static=static_mask, margin=eff_margin, cursor=CURSOR))
        grays.append(gray)
    return batched_stages(grays, ignores, device=device, faint=False)


def crop_box_from_stage(newest, depth_relative_mm, *, crop_size=CROP_SIZE):
    """Return the clamped crop about the strongest recurring wire piece."""
    height, width = newest["recurring"].shape
    center = (width // 2, height // 2)
    box = _bounds(newest["recurring"])
    if box is not None:
        labels, ranking = rank_pieces(newest["recurring"][box], newest["response"][box])
        # The crop uses the midpoint only. Avoid computing and ordering a tip,
        # and restrict the geodesic maps to the selected component.
        piece = labels == ranking[0]["label"]
        piece_box = _bounds(piece)
        x, y = piece_midpoint(piece[piece_box])
        center = (x + piece_box[1].start + box[1].start,
                  y + piece_box[0].start + box[0].start)
    return clamped_crop_box(center, width, height, size=crop_size)

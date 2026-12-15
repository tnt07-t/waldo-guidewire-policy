"""Windowed inference filters. Window grouping and upper-tail Frangi
selection adapted from Andrew's fbc5c90. No case outputs are cached.
"""

from contextlib import nullcontext
from functools import lru_cache

import numpy as np
from scipy import ndimage
import torch

from guidewire.data import wire_localization as wire
from guidewire.data.image_filters import torch_ops as ops, vessel_enhancement as vessels


MIN_WINDOW_CELL = 32


def todo_windows(todo, radius):
    """Disjoint (top, bottom, left, right) windows that together hold every True pixel of ``todo`` [H,W].

    The ignored pixels are a thin frame edge, a few overlay boxes and a cursor,
    so their one bounding box is nearly the whole frame. Here the frame is cut
    into square cells; occupied cells join into runs along each cell row, equal
    runs of consecutive rows stack into one rectangle, and every rectangle is
    trimmed to its pixels. Cells are at least ``radius`` wide (the blur's reach),
    so the rows and columns a window reads beyond itself stay in proportion.
    """
    height, width = todo.shape
    cell = max(MIN_WINDOW_CELL, radius)
    occupied = np.logical_or.reduceat(
        np.logical_or.reduceat(todo, np.arange(0, height, cell), axis=0), np.arange(0, width, cell), axis=1)
    windows, growing = [], {}
    for row, cells in enumerate([*occupied, np.zeros(occupied.shape[1], dtype=bool)]):
        edges = np.flatnonzero(np.diff(np.concatenate(([False], cells, [False])).astype(np.int8)))
        runs = set(zip(edges[::2].tolist(), edges[1::2].tolist()))
        for run in [run for run in growing if run not in runs]:
            windows.append((growing.pop(run) * cell, row * cell, run[0] * cell, run[1] * cell))
        for run in runs:
            growing.setdefault(run, row)
    trimmed = []
    for top, bottom, left, right in sorted(windows):
        inside = todo[top:bottom, left:right]
        rows, cols = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
        trimmed.append((top + int(rows[0]), top + int(rows[-1]) + 1, left + int(cols[0]), left + int(cols[-1]) + 1))
    return trimmed


def _quantile_c(eigenvalues, valid, quantile=vessels.C_QUANTILE):
    """Same two float64 order statistics as quantile_c, via one upper-tail selection."""
    norm = torch.stack([torch.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues]).amax(0)
    count = len(norm)
    flat, inside = norm.reshape(count, -1), valid.reshape(count, -1)
    totals = inside.sum(1)
    ranks = quantile * (totals.double() - 1)
    below = ranks.floor()
    # Ranks are measured from each frame's largest valid value.
    from_top = (totals - 1)[:, None] - torch.stack((below, ranks.ceil()), 1).long()
    # A full frame bounds the rank, avoiding a CUDA scalar read per filter.
    tail = min(flat.shape[1], int(np.ceil((1 - quantile) * (flat.shape[1] - 1))) + 1)
    ordered = flat.masked_fill(~inside, -torch.inf).topk(tail, dim=1).values
    pair = ordered.gather(1, from_top.clamp(0, tail - 1)).double()
    value = torch.lerp(pair[:, 0], pair[:, 1], ranks - below)
    # A NaN sorts above every number, and one among the values makes their quantile NaN.
    value = torch.where(ordered[:, 0].isnan(), torch.full_like(value, torch.nan), value)
    c = torch.where(totals > 0, 0.5 * value.float(), torch.zeros_like(value, dtype=torch.float32))
    return c.view(count, 1, 1, 1)


@lru_cache(maxsize=32)
def _weights(sigma, device, hessian=False):
    """Only constant kernels are shared across decisions. Avoid a copy per axis and tile."""
    if hessian:
        groups = vessels.hessian_kernels(sigma)
    else:
        groups = ([ops.gaussian_kernel(sigma, 0)] * 2,)
    return tuple(torch.as_tensor(np.stack(group), dtype=torch.float32, device=device) for group in groups)


def vesselness(clean, ignore):
    eigenvalues = [
        vessels.hessian_eigenvalues(clean, sigma, kernels=_weights(sigma, clean.device, True))
        for sigma in vessels.VESSEL_SIGMAS
    ]
    response = vessels.vesselness(eigenvalues, c=_quantile_c(eigenvalues, ~ignore))
    return torch.where(ignore, torch.zeros_like(response), response)


@lru_cache(maxsize=4)
def _fixed(size):
    shape = size[::-1]
    boxes = wire.MANUAL_BOXES.values() if size == wire.NATIVE_SIZE else ()
    return wire.dilate(wire.box_mask(shape, boxes), wire.SHIFT_PAD)


@lru_cache(maxsize=1)
def _cursor_level():
    """Smallest 8-bit level whose 0-1 value reaches the cursor threshold."""
    return int(np.flatnonzero(np.arange(256, dtype=np.float32) / 255 >= wire.CURSOR["level"])[0])


_BASES = {}


def _base(shape, static):
    """Read-only edge-and-static mask and its complement, kept while ``static`` is the same object.

    Fitted and manual static masks are built once and never modified.
    """
    key = (shape, id(static))
    entry = _BASES.get(key)
    if entry is None or entry[0] is not static:
        ignore = wire.edge_mask(shape, wire._effective_margin(shape))
        if static is not None:
            if static.shape != shape:
                raise ValueError("Static mask size must match frame size")
            ignore |= static
        keep = ~ignore
        ignore.flags.writeable = keep.flags.writeable = False
        if len(_BASES) >= 8:
            _BASES.clear()
        entry = _BASES[key] = (static, ignore, keep)
    return entry[1], entry[2]


def scan(image, static):
    """Label the cursor only where white pixels occur, including the growth halo."""
    levels = np.asarray(image if image.mode == "L" else image.convert("L"))
    base, keep = _base(levels.shape, static)
    level = _cursor_level()
    bright = levels >= level
    bright &= keep
    ignore = base.copy()
    box = wire._bounds(bright, wire.CURSOR["grow"])
    if box is not None:
        ignore[box] |= wire.cursor_mask(levels[box], exclude=ignore[box],
                                       **{**wire.CURSOR, "level": level})
    return levels, ignore


@lru_cache(maxsize=4)
def _gray_levels(device):
    """The 0-1 float32 value of each 8-bit level, divided as NumPy divides."""
    with torch.inference_mode(False):
        return torch.from_numpy(np.arange(256, dtype=np.float32) / 255).to(device)


@lru_cache(maxsize=4)
def _route_stream(device):
    return torch.cuda.Stream(device)


def route_frame(image, pool, device=None):
    """Keep f6's manual mask and SciPy float32 passes separate from Torch cleanup.

    On a CUDA ``device`` where ``ops.fill_impl`` selects "exact", the passes
    run there (``route_fill``) with SciPy's float64 sums; the result is equal.
    """
    levels, mask = scan(image, _fixed(image.size))
    if mask.all():
        raise ValueError("nothing outside the mask to fill from")
    if device is not None and torch.device(device).type == "cuda" and ops.fill_impl(device) == "exact":
        return route_fill(levels, mask, device), mask
    return scipy_fill(levels.astype(np.float32) / 255, mask, pool), mask


def route_fill(levels, mask, device):
    """``scipy_fill`` of an 8-bit [H,W] frame through ``ops.fill_pending`` on ``device``."""
    device = torch.device(device)
    # A side stream, so the pass syncs do not wait for the main thread's queued work.
    stream = torch.cuda.stream(_route_stream(device)) if device.type == "cuda" else nullcontext()
    with stream, torch.inference_mode():
        gray = _gray_levels(device)[torch.from_numpy(np.array(levels)).to(device).long()]
        ignore = torch.from_numpy(np.array(mask)).to(device)
        out, todo = ops.fill_pending(gray[None, None], ignore[None, None])
        out = out[0, 0].cpu().numpy()
        todo = None if todo is None else todo[0].cpu().numpy()
    if todo is not None and todo.any():
        out[todo] = float((levels.astype(np.float32) / 255)[~mask].mean())
    return out


def scipy_fill(gray, mask, pool):
    """``wire.smooth_fill`` of a float32 [H,W] frame with SciPy passes on disjoint pending windows.

    Each output pixel is SciPy's sum over the same inputs, so it equals the
    full-frame reference bit for bit.
    """
    out, todo = gray.copy(), mask.copy()
    valid = (~mask).astype(np.float32)
    source = (valid, valid * gray)
    sigma, limit = ops.FILL_SIGMA, max(gray.shape)

    def blur(task):
        array, (top, bottom, left, right) = task
        y, x = max(top - radius, 0), max(left - radius, 0)
        # A Gaussian has finite support. Trim the first pass before blurring columns.
        patch = array[y:bottom + radius, x:right + radius]
        vertical = ndimage.gaussian_filter1d(patch, sigma, axis=0, mode="nearest")
        horizontal = ndimage.gaussian_filter1d(vertical[top-y:bottom-y], sigma, axis=1, mode="nearest")
        return horizontal[:, left-x:right-x]

    while todo.any():
        radius = int(ops.TRUNCATE * sigma + 0.5)
        windows = todo_windows(todo, radius)
        results = pool.map(blur, ((array, box) for box in windows for array in source))
        for top, bottom, left, right in windows:
            weight, value = next(results), next(results)
            region = np.s_[top:bottom, left:right]
            ready = todo[region] & (weight > 0 if sigma >= limit else weight >= ops.FILL_MIN_WEIGHT)
            out[region][ready] = value[ready] / weight[ready]
            todo[region][ready] = False
        if sigma >= limit:
            out[todo] = float(gray[~mask].mean())
            break
        sigma = min(2 * sigma, limit)
    return out


def refill(gray, mask, impl=None):
    """Use the same doubling schedule and kernels on disjoint pending windows.

    Where ``ops.fill_impl(device, impl)`` is "exact" this is that fill, whose
    values never depend on windows or batching.
    """
    if ops.fill_impl(gray.device, impl) == "exact":
        return ops.smooth_fill(gray, mask, impl="exact")
    if mask.flatten(1).all(1).any():
        raise ValueError("nothing outside the mask to fill from")
    out, todo = gray.clone(), mask.clone()
    valid = (~mask).float()
    source = torch.cat([valid, gray * valid], dim=1)
    sigma, limit = ops.FILL_SIGMA, max(gray.shape[-2:])
    while True:
        pending = todo.any(0)[0].cpu().numpy()
        if not pending.any():
            return out
        kernels, = _weights(sigma, source.device)
        for box in todo_windows(pending, int(ops.TRUNCATE * sigma + 0.5)):
            top, bottom, left, right = box
            region = np.s_[:, :, top:bottom, left:right]
            weight, value = ops.gaussian(source, sigma, box, kernels=kernels).split(1, dim=1)
            ready = todo[region] & (weight > 0 if sigma >= limit else weight >= ops.FILL_MIN_WEIGHT)
            out[region] = torch.where(ready, value / weight, out[region])
            todo[region] &= ~ready
        if sigma >= limit:
            for i in todo.flatten(1).any(1).nonzero().flatten().tolist():
                out[i][todo[i]] = gray[i][~mask[i]].mean()
            return out
        sigma = min(2 * sigma, limit)

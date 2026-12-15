"""Batched PyTorch versions of the scipy.ndimage steps the image filters share.

Each function mirrors the arithmetic of its ``guidewire.data.wire_localization``
counterpart (same truncated Gaussian kernels, edge replication, float32
intermediates) on [N,1,H,W] tensors, so whole batches of frames run on one
device. This module does not import ``wire_localization``, so that module may
use it too.
"""

from contextlib import contextmanager
from functools import lru_cache
import threading
import warnings

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except Exception:  # Optional: the Torch loop below computes the same sums.
    triton = None


FILL_SIGMA = 3.0
FILL_MIN_WEIGHT = 0.05
# scipy.ndimage.gaussian_filter's default kernel half-width, in sigmas.
TRUNCATE = 4.0
# smooth_fill backend. "exact" evaluates SciPy's float64 sums only at pending
# pixels, "conv" is the original windowed convolution, and "auto" picks
# "exact" where the Triton kernel runs (CUDA) and "conv" elsewhere.
FILL_IMPL = "auto"
LINE_BLOCK = 128
# Smallest cell side, in pixels, when the unfilled pixels are grouped into windows.
MIN_WINDOW_CELL = 32


def gaussian_kernel(sigma, order):
    """scipy.ndimage's 1-D Gaussian (derivative) kernel, as float64 numpy.

    ``gaussian_filter1d`` correlates with this kernel reversed, so it is
    returned reversed here, ready for ``F.conv2d`` (a correlation).
    """
    radius = int(TRUNCATE * float(sigma) + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    variance = float(sigma) ** 2
    phi = np.exp(-0.5 / variance * x ** 2)
    phi /= phi.sum()
    if order == 1:
        phi = -x / variance * phi
    elif order == 2:
        phi = (x ** 2 / variance - 1.0) / variance * phi
    elif order != 0:
        raise ValueError("order must be 0, 1 or 2")
    return phi[::-1].copy()


# exact_float32 changes only cudnn.allow_tf32. Overlapping calls share this state.
_TF32_LOCK = threading.Lock()
_TF32_DEPTH = 0
_TF32_PREVIOUS = None


@contextmanager
def exact_float32():
    """Keep cuDNN from using reduced-precision TF32 for float32 convolutions.

    The first active call saves the caller's cudnn TF32 setting and disables
    it. Overlapping calls leave TF32 disabled. The last active call restores
    the saved setting.
    """
    global _TF32_DEPTH, _TF32_PREVIOUS
    with _TF32_LOCK:
        if _TF32_DEPTH == 0:
            _TF32_PREVIOUS = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = False
        _TF32_DEPTH += 1
    try:
        yield
    finally:
        with _TF32_LOCK:
            _TF32_DEPTH -= 1
            if _TF32_DEPTH == 0:
                torch.backends.cudnn.allow_tf32 = _TF32_PREVIOUS
                _TF32_PREVIOUS = None


def correlate(x, kernels, axis, pad=None):
    """Correlate [N,C,H,W] along H (``axis=2``) or W (``axis=3``) with edge replication.

    ``kernels`` holds one 1-D kernel per output channel, as numpy arrays or
    as one float32 [K,S] tensor on the device of ``x``. With one input
    channel every kernel reads it; otherwise kernel ``k`` reads channel ``k``.
    ``pad`` is the (before, after) replication along ``axis``; the default
    keeps the size. Like scipy's per-axis passes, the result is float32.
    """
    # Inference can pass immutable [channels, taps] weights already on the device.
    weights = kernels if torch.is_tensor(kernels) else torch.as_tensor(
        np.stack(kernels), dtype=torch.float32, device=x.device)
    count, size = weights.shape
    before, after = (size // 2, size // 2) if pad is None else pad
    if axis == 2:
        padded = F.pad(x, (0, 0, before, after), mode="replicate")
        weights = weights.view(count, 1, size, 1)
    elif axis == 3:
        padded = F.pad(x, (before, after, 0, 0), mode="replicate")
        weights = weights.view(count, 1, 1, size)
    else:
        raise ValueError("axis must be 2 (H) or 3 (W)")
    if x.device.type in ("cpu", "mps") and len(x) > 1:
        # The CPU convolution is far slower on a batch of wide kernels than frame by frame.
        # On MPS (PyTorch 2.15), batches of 3, 6 or 7 frames return wrong values for a
        # 193-tap kernel along H with few output rows; single frames are correct.
        return torch.cat([F.conv2d(frame[None], weights, groups=x.shape[1]) for frame in padded])
    return F.conv2d(padded, weights, groups=x.shape[1])


def gaussian(x, sigma, box=None, *, kernels=None):
    """``scipy.ndimage.gaussian_filter(x, sigma, mode="nearest")`` per [N,C,H,W] frame.

    ``box`` (top, bottom, left, right) returns only that window of the
    result, reading no more of ``x`` than the window needs.
    """
    if kernels is None:
        kernels = _gaussian_weights(float(sigma), x.shape[1], x.device)
    if box is None:
        return correlate(correlate(x, kernels, 2), kernels, 3)
    radius = len(kernels[0]) // 2
    height, width = x.shape[-2:]
    top, bottom, left, right = box
    # Rows and columns the window reads; what falls outside the frame is replicated.
    first, last = max(top - radius, 0), min(bottom + radius, height)
    start, stop = max(left - radius, 0), min(right + radius, width)
    x = correlate(x[:, :, first:last, start:stop], kernels, 2,
                  (radius - (top - first), radius - (last - bottom)))
    return correlate(x, kernels, 3, (radius - (left - start), radius - (stop - right)))


@lru_cache(maxsize=64)
def _gaussian_weights(sigma, channels, device):
    """Constant [channels, taps] float32 kernels, uploaded once per device."""
    with torch.inference_mode(False):
        return torch.as_tensor(np.stack([gaussian_kernel(sigma, 0)] * channels),
                               dtype=torch.float32, device=device)


def fill_impl(device, impl=None):
    """The smooth_fill backend that ``impl`` (default ``FILL_IMPL``) selects on ``device``."""
    impl = FILL_IMPL if impl is None else impl
    if impl == "auto":
        return "exact" if torch.device(device).type == "cuda" and triton is not None else "conv"
    if impl not in ("exact", "conv"):
        raise ValueError("impl must be 'auto', 'exact' or 'conv'")
    return impl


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


def smooth_fill(gray, mask, *, sigma=FILL_SIGMA, min_weight=FILL_MIN_WEIGHT, impl=None):
    """Batched ``wire_localization.smooth_fill`` on [N,1,H,W] float32 frames.

    Masked pixels take a Gaussian-weighted mean of unmasked neighbours; the
    width doubles for pixels still lacking ``min_weight`` support. Each frame
    follows the same width schedule as when filled on its own. ``impl`` is
    described at ``FILL_IMPL``: "exact" (``fill_pending``) reproduces the SciPy
    reference bit for bit, independent of batching; "conv" differs from it at
    float32 rounding level inside the mask.
    """
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    if mask.flatten(1).all(1).any():
        raise ValueError("nothing outside the mask to fill from")
    if fill_impl(gray.device, impl) == "conv":
        return _conv_fill(gray, mask, sigma, min_weight)
    out, todo = fill_pending(gray, mask, sigma=sigma, min_weight=min_weight)
    if todo is not None:
        # Only a frame wider than the Gaussian reaches this; it keeps the Torch mean.
        for index in todo.flatten(1).any(1).nonzero().flatten().tolist():
            out[index, 0][todo[index]] = gray[index, 0][~mask[index, 0]].mean()
    return out


def fill_pending(gray, mask, *, sigma=FILL_SIGMA, min_weight=FILL_MIN_WEIGHT):
    """SciPy's smooth_fill passes on [N,1,H,W] frames, evaluated only where they are read.

    A pass needs its vertical blur only within the kernel radius of a pending
    pixel in the same row, and its horizontal blur only at pending pixels, so
    late wide passes touch a few rows instead of the frame. Both blurs are
    SciPy's symmetric correlate1d sums in float64 in SciPy's order, rounded to
    float32 after each axis as gaussian_filter does; every value equals the
    reference value and no value depends on the batch. Returns the filled
    frames and, if the widest pass left pixels without support, the [N,H,W]
    pending mask (else None).
    """
    count, _, height, width = gray.shape
    plane = height * width
    out = gray.clone(memory_format=torch.contiguous_format)
    valid = (~mask).float()
    # Channels: unmasked weight, then unmasked values.
    source = torch.cat([valid, gray * valid], dim=1).contiguous()
    # Read only where written: within each pass's reach of a pending pixel.
    vertical = torch.empty_like(source)
    todo = mask[:, 0].clone(memory_format=torch.contiguous_format)
    limit = float(max(height, width))
    sigma = float(sigma)
    while True:
        # Contiguous coordinate rows, as the kernel reads them.
        frame, row, col = todo.nonzero().T.contiguous()
        if not len(frame):
            return out, None
        taps = _half_kernel(sigma, gray.device)
        near_frame, near_row, near_col = _row_reach(todo, len(taps[0]) - 1).nonzero().T.contiguous()
        line = near_frame * (2 * plane) + near_col
        sums = _line_sums(source, line, near_row, taps, height, width, plane)
        near = line + near_row * width
        written = vertical.view(-1)
        written[near] = sums[0]
        written[near + plane] = sums[1]
        weight, value = _line_sums(vertical, frame * (2 * plane) + row * width, col, taps, width, 1, plane)
        last = sigma >= limit
        ready = weight > 0 if last else weight >= min_weight
        spot = frame * plane + row * width + col
        filled = out.view(-1)
        filled[spot] = torch.where(ready, value / weight, filled[spot])
        todo.view(-1)[spot] = ~ready
        if last:
            return out, todo
        sigma = min(2.0 * sigma, limit)


def _row_reach(todo, radius):
    """[N,H,W] pixels within ``radius`` columns of a True pixel of ``todo`` in the same row."""
    width = todo.shape[-1]
    totals = F.pad(todo.to(torch.int32).cumsum(-1, dtype=torch.int32), (1, 0))
    columns = torch.arange(width, device=todo.device)
    return totals[..., (columns + radius + 1).clamp_max(width)] > totals[..., (columns - radius).clamp_min(0)]


@lru_cache(maxsize=64)
def _half_kernel(sigma, device):
    """gaussian_kernel(sigma, 0) by distance from its centre: Python floats and a float64 tensor."""
    kernel = gaussian_kernel(sigma, 0)
    half = kernel[len(kernel) // 2::-1].copy()
    with torch.inference_mode(False):
        return tuple(half.tolist()), torch.as_tensor(half, dtype=torch.float64, device=device)


if triton is not None:
    # Sizes vary per pass; specializing on them would only add compiled variants.
    @triton.jit(do_not_specialize=["count", "radius", "length", "channel"])
    def _line_kernel(source, out, starts, positions, taps, count, radius, length, stride, channel,
                     BLOCK: tl.constexpr):
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = index < count
        start = tl.load(starts + index, mask=live, other=0)
        position = tl.load(positions + index, mask=live, other=0)
        centre = start + position * stride
        middle = tl.load(taps)
        first = tl.load(source + centre, mask=live, other=0.0).to(tl.float64) * middle
        second = tl.load(source + centre + channel, mask=live, other=0.0).to(tl.float64) * middle
        # scipy's NI_Correlate1D symmetric loop: farthest pair first, edges replicated.
        for step in range(0, radius):
            distance = radius - step
            weight = tl.load(taps + distance)
            below = start + tl.maximum(position - distance, 0) * stride
            above = start + tl.minimum(position + distance, length - 1) * stride
            first += (tl.load(source + below, mask=live, other=0.0).to(tl.float64)
                      + tl.load(source + above, mask=live, other=0.0).to(tl.float64)) * weight
            second += (tl.load(source + below + channel, mask=live, other=0.0).to(tl.float64)
                       + tl.load(source + above + channel, mask=live, other=0.0).to(tl.float64)) * weight
        tl.store(out + index, first.to(tl.float32), mask=live)
        tl.store(out + count + index, second.to(tl.float32), mask=live)


_TRITON_FAILED = False


def _line_sums(source, starts, positions, taps, length, stride, channel):
    """[2, points] float32 ``scipy.ndimage.correlate1d(mode="nearest")`` of two channels.

    Point ``i`` sits at index ``positions[i]`` of the line ``starts[i] + k * stride``
    (``k < length``) through channel 0 of the flat ``source``; channel 1 starts
    ``channel`` elements later. ``taps`` comes from ``_half_kernel``.
    """
    global _TRITON_FAILED
    values, table = taps
    count = len(starts)
    if source.is_cuda and triton is not None and not _TRITON_FAILED:
        out = torch.empty((2, count), dtype=torch.float32, device=source.device)
        if not count:
            return out
        try:
            # Without fused multiply-adds each product and sum rounds as in SciPy's C loop.
            _line_kernel[(triton.cdiv(count, LINE_BLOCK),)](
                source, out, starts, positions, table, count, len(values) - 1, length, stride, channel,
                BLOCK=LINE_BLOCK, enable_fp_fusion=False)
            return out
        except Exception as error:  # noqa: BLE001 - the Torch loop gives the same values.
            _TRITON_FAILED = True
            warnings.warn(f"Triton line sums unavailable ({error!r}); using the Torch loop")
    return _torch_line_sums(source, starts, positions, values, length, stride, channel)


def _torch_line_sums(source, starts, positions, values, length, stride, channel):
    """``_line_sums`` as one Torch op per tap: separate float64 products and sums, as in SciPy."""
    flat = source.reshape(-1)

    def both(where):
        index = starts + where * stride
        return torch.stack((flat[index], flat[index + channel])).double()

    total = both(positions) * values[0]
    for distance in range(len(values) - 1, 0, -1):
        pair = both((positions - distance).clamp_min(0)) + both((positions + distance).clamp_max(length - 1))
        total = total + pair * values[distance]
    return total.float()


def _conv_fill(gray, mask, sigma, min_weight):
    """The original fill: direct convolutions over the window of all pending pixels."""
    out = gray.clone()
    valid = (~mask).float()
    # Channels: unmasked weight, then unmasked values.
    source = torch.cat([valid, gray * valid], dim=1)
    todo = mask.clone()
    limit = float(max(gray.shape[-2:]))
    sigma = float(sigma)
    while True:
        # Frames already filled are skipped, so wide kernels run only where needed.
        active = todo.flatten(1).any(1).nonzero().flatten()
        if not len(active):
            return out
        last = sigma >= limit
        # With every frame active the batch itself is worked on; nothing is copied out and back.
        whole = len(active) == len(todo)
        support, remaining, filled = (source, todo, out) if whole else (source[active], todo[active], out[active])
        # Likewise only the windows still holding unfilled pixels are blurred.
        for top, bottom, left, right in todo_windows(remaining.any(0)[0].cpu().numpy(),
                                                     int(TRUNCATE * sigma + 0.5)):
            window = (slice(None), slice(None), slice(top, bottom), slice(left, right))
            weight, smoothed = gaussian(support, sigma, (top, bottom, left, right)).split(1, dim=1)
            pending = remaining[window]
            ready = pending & (weight > 0 if last else weight >= min_weight)
            filled[window] = torch.where(ready, smoothed / weight, filled[window])
            pending &= ~ready
        if not whole:
            out[active] = filled
            todo[active] = remaining
        if last:
            for index in todo.flatten(1).any(1).nonzero().flatten().tolist():
                out[index][todo[index]] = gray[index][~mask[index]].mean()
            return out
        sigma = min(2.0 * sigma, limit)


def _max_filter(x, size):
    """Square max filter on [N,1,H,W] as two 1-D passes; edges replicate."""
    radius = size // 2
    x = F.max_pool2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), (1, size), stride=1)
    return F.max_pool2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), (size, 1), stride=1)


def black_tophat(gray, window):
    """Batched ``wire_localization.black_tophat``: grey closing minus the frame, [N,1,H,W]."""
    if type(window) is not int or window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer of at least 3")
    # Closing is erosion of the dilation; erosion is a max filter on -x.
    closing = -_max_filter(-_max_filter(gray, window), window)
    return (closing - gray).clamp_min(0.0)


def masked_quantile(values, valid, quantile):
    """``float(np.quantile(frame[valid], quantile))`` per [N,1,H,W] frame; 0.0 with nothing valid.

    The two neighbouring order statistics are found on the device and
    interpolated with NumPy using the fraction between those ranks.
    """
    count = len(values)
    flat = values.reshape(count, -1)
    valid = valid.reshape(count, -1)
    totals = valid.sum(1).tolist()
    lower = [min(max(int(np.floor(quantile * (total - 1))), 0), flat.shape[1] - 1) for total in totals]
    upper = [min(low + 1, max(total - 1, 0)) for low, total in zip(lower, totals)]
    rows = torch.arange(count, device=values.device)
    if 0.99 <= quantile <= 1:
        # Near the maximum, select only enough of the upper tail to reach both
        # order statistics. Ranks are measured from each frame's last valid value.
        last = [max(total - 1, 0) for total in totals]
        from_top = [[end - rank for end, rank in zip(last, ranks)] for ranks in (lower, upper)]
        tail_size = max(from_top[0]) + 1
        ordered = flat.masked_fill(~valid, -torch.inf).topk(tail_size, dim=1).values
        index = torch.tensor(from_top, device=values.device)
    else:
        ordered = flat.masked_fill(~valid, torch.inf).sort(dim=1).values
        index = torch.tensor([lower, upper], device=values.device)
    pairs = ordered[rows, index].T.cpu().numpy()
    out = []
    for pair, low, total in zip(pairs, lower, totals):
        if total == 0:
            out.append(0.0)
        elif total == 1:
            out.append(float(pair[0]))
        else:
            # On two samples numpy's virtual index is the quantile itself.
            out.append(float(np.quantile(pair, quantile * (total - 1) - low)))
    return out


def frame_batches(images, static_mask, *, device, chunk_size):
    """Yield ``(indices, gray, ignore)`` for same-sized groups of at most ``chunk_size`` frames.

    ``gray`` is float32 [N,1,H,W] in 0-1 and ``ignore`` the bool edge, static
    overlay and cursor mask, both on ``device``; ``indices`` are the frames'
    positions in ``images``. The ignore mask (connected cursor pieces) equals
    the per-frame filters' one. On a GPU both are worked out there
    (``batch_preparation.scan_frames``), on the CPU with numpy and scipy.
    """
    from guidewire.data.wire_localization import (
        CURSOR, EDGE_MARGIN, _effective_margin, gray_array, ignore_mask,
    )
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    device = torch.device(device)
    if device.type != "cpu":
        yield from _device_frame_batches(images, static_mask, device, chunk_size)
        return
    grays = [gray_array(image) for image in images]
    sizes = {}
    for index, gray in enumerate(grays):
        sizes.setdefault(gray.shape, []).append(index)
    for shape, indices in sizes.items():
        margin = _effective_margin(shape, EDGE_MARGIN)
        for start in range(0, len(indices), chunk_size):
            group = indices[start:start + chunk_size]
            ignores = [ignore_mask(grays[i], static=static_mask, margin=margin, cursor=CURSOR)
                       for i in group]
            gray = torch.from_numpy(np.stack([grays[i] for i in group])[:, None]).to(device)
            ignore = torch.from_numpy(np.stack(ignores)[:, None]).to(device)
            yield group, gray, ignore


def _device_frame_batches(images, static_mask, device, chunk_size):
    """``frame_batches`` with the gray levels and ignore masks computed on ``device``."""
    from guidewire.data.batch_preparation import scan_frames, worker_pool

    table = torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0).to(device)
    sizes = {}
    for index, image in enumerate(images):
        sizes.setdefault(image.size, []).append(index)
    for indices in sizes.values():
        for start in range(0, len(indices), chunk_size):
            group = indices[start:start + chunk_size]
            levels, ignore, _ = scan_frames([images[i] for i in group], [static_mask],
                                            [(row, 0) for row in range(len(group))], device, worker_pool())
            # The 8-bit levels become floats through a numpy table, so they equal ``gray_array``.
            yield group, table[levels.long()][:, None], ignore

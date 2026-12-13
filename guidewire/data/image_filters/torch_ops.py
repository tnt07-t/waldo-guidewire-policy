"""Batched PyTorch versions of the scipy.ndimage steps the image filters share.

Each function mirrors the arithmetic of its ``guidewire.data.wire_localization``
counterpart (same truncated Gaussian kernels, edge replication, float32
intermediates) on [N,1,H,W] tensors, so whole batches of frames run on one
device. This module does not import ``wire_localization``, so that module may
use it too.
"""

from contextlib import contextmanager
import threading

import numpy as np
import torch
import torch.nn.functional as F


FILL_SIGMA = 3.0
FILL_MIN_WEIGHT = 0.05
# scipy.ndimage.gaussian_filter's default kernel half-width, in sigmas.
TRUNCATE = 4.0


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

    ``kernels`` holds one 1-D kernel per output channel. With one input
    channel every kernel reads it; otherwise kernel ``k`` reads channel ``k``.
    ``pad`` is the (before, after) replication along ``axis``; the default
    keeps the size. Like scipy's per-axis passes, the result is float32.
    """
    weights = torch.as_tensor(np.stack(kernels), dtype=torch.float32, device=x.device)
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
    if x.device.type == "cpu" and len(x) > 1:
        # The CPU convolution is far slower on a batch of wide kernels than frame by frame.
        return torch.cat([F.conv2d(frame[None], weights, groups=x.shape[1]) for frame in padded])
    return F.conv2d(padded, weights, groups=x.shape[1])


def gaussian(x, sigma, box=None):
    """``scipy.ndimage.gaussian_filter(x, sigma, mode="nearest")`` per [N,C,H,W] frame.

    ``box`` (top, bottom, left, right) returns only that window of the
    result, reading no more of ``x`` than the window needs.
    """
    kernel = gaussian_kernel(sigma, 0)
    kernels = [kernel] * x.shape[1]
    if box is None:
        return correlate(correlate(x, kernels, 2), kernels, 3)
    radius = len(kernel) // 2
    height, width = x.shape[-2:]
    top, bottom, left, right = box
    # Rows and columns the window reads; what falls outside the frame is replicated.
    first, last = max(top - radius, 0), min(bottom + radius, height)
    start, stop = max(left - radius, 0), min(right + radius, width)
    x = correlate(x[:, :, first:last, start:stop], kernels, 2,
                  (radius - (top - first), radius - (last - bottom)))
    return correlate(x, kernels, 3, (radius - (left - start), radius - (stop - right)))


def smooth_fill(gray, mask, *, sigma=FILL_SIGMA, min_weight=FILL_MIN_WEIGHT):
    """Batched ``wire_localization.smooth_fill`` on [N,1,H,W] float32 frames.

    Masked pixels take a Gaussian-weighted mean of unmasked neighbours; the
    width doubles for pixels still lacking ``min_weight`` support. Each frame
    follows the same width schedule as when filled on its own.
    """
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    if mask.flatten(1).all(1).any():
        raise ValueError("nothing outside the mask to fill from")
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
        # Likewise only the window still holding unfilled pixels is blurred.
        rows = todo[active].any(3).any(0).flatten().nonzero().flatten()
        cols = todo[active].any(2).any(0).flatten().nonzero().flatten()
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        left, right = int(cols[0]), int(cols[-1]) + 1
        window = (slice(None), slice(None), slice(top, bottom), slice(left, right))
        weight, smoothed = gaussian(source[active], sigma, (top, bottom, left, right)).split(1, dim=1)
        last = sigma >= limit
        pending = todo[active][window]
        ready = pending & (weight > 0 if last else weight >= min_weight)
        filled = out[active]
        filled[window] = torch.where(ready, smoothed / weight, filled[window])
        out[active] = filled
        pending &= ~ready
        remaining = todo[active]
        remaining[window] = pending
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
    positions in ``images``. The ignore mask (connected cursor pieces) is
    computed on the CPU exactly as the per-frame filters do.
    """
    from guidewire.data.wire_localization import (
        CURSOR, EDGE_MARGIN, _effective_margin, gray_array, ignore_mask,
    )
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    device = torch.device(device)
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

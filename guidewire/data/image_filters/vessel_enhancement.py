"""Vessel enhancement from notebooks/results/09_vessel_enhancement.ipynb.

Port of Technique 9 (``frangi_comparison``, finalized ``resp_995``):
build the edge/static-overlay/cursor ignore mask, refill ignored pixels
(``clean_frame``), then apply a multiscale Frangi filter for dark tubes
(sigmas 3, 4.5, 6, 8; beta 0.5) whose sensitivity ``c`` is half the 99.5th
percentile of the per-pixel max-over-scales Hessian norm on usable pixels.
Ignored pixels are zeroed and the continuous 0-1 response is returned as an
8-bit gray RGB image (``rint(response * 255)``): vessels bright, background dark.
The notebook runs this per frame (goal and f6 alike), so no other frame is used.

The filtering runs in PyTorch on batches of frames, so it can use the GPU.
It mirrors the notebook's scipy.ndimage arithmetic: the same truncated
Gaussian (derivative) kernels, edge replication ("nearest"), axis order, and
float32 intermediates; tests/test_image_filter_vessel_enhancement.py keeps
the scipy version as the reference. Only the ignore mask (connected cursor
pieces) is computed on the CPU.
"""

from contextlib import contextmanager

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from guidewire.data.wire_localization import (
    CURSOR,
    EDGE_MARGIN,
    _effective_margin,
    gray_array,
    ignore_mask,
)


VESSEL_SIGMAS = (3.0, 4.5, 6.0, 8.0)
BETA = 0.5
C_QUANTILE = 0.995
FILL_SIGMA = 3.0
FILL_MIN_WEIGHT = 0.05
# scipy.ndimage.gaussian_filter's default kernel half-width, in sigmas.
TRUNCATE = 4.0
# Frames filtered together; bounds GPU memory near 2 GB at the native frame size.
CHUNK_SIZE = 16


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


@contextmanager
def exact_float32():
    """Keep cuDNN from using reduced-precision TF32 for float32 convolutions."""
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous


def correlate(x, kernels, axis):
    """Correlate [N,C,H,W] along H (``axis=2``) or W (``axis=3``) with edge replication.

    ``kernels`` holds one 1-D kernel per output channel. With one input
    channel every kernel reads it; otherwise kernel ``k`` reads channel ``k``.
    Like scipy's per-axis passes, the result is float32.
    """
    weights = torch.as_tensor(np.stack(kernels), dtype=torch.float32, device=x.device)
    count, size = weights.shape
    radius = size // 2
    if axis == 2:
        padded = F.pad(x, (0, 0, radius, radius), mode="replicate")
        weights = weights.view(count, 1, size, 1)
    elif axis == 3:
        padded = F.pad(x, (radius, radius, 0, 0), mode="replicate")
        weights = weights.view(count, 1, 1, size)
    else:
        raise ValueError("axis must be 2 (H) or 3 (W)")
    return F.conv2d(padded, weights, groups=x.shape[1])


def gaussian(x, sigma):
    """``scipy.ndimage.gaussian_filter(x, sigma, mode="nearest")`` per [N,1,H,W] frame."""
    kernel = gaussian_kernel(sigma, 0)
    return correlate(correlate(x, [kernel], 2), [kernel], 3)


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
    values = gray * valid
    todo = mask.clone()
    limit = float(max(gray.shape[-2:]))
    sigma = float(sigma)
    while True:
        # Frames already filled are skipped, so wide kernels run only where needed.
        active = todo.flatten(1).any(1).nonzero().flatten()
        if not len(active):
            return out
        weight = gaussian(valid[active], sigma)
        smoothed = gaussian(values[active], sigma)
        last = sigma >= limit
        ready = todo[active] & (weight > 0 if last else weight >= min_weight)
        out[active] = torch.where(ready, smoothed / weight, out[active])
        todo[active] &= ~ready
        if last:
            for index in todo.flatten(1).any(1).nonzero().flatten().tolist():
                out[index][todo[index]] = gray[index][~mask[index]].mean()
            return out
        sigma = min(2.0 * sigma, limit)


def hessian_eigenvalues(gray, sigma):
    """Scale-normalized Hessian eigenvalues (l1, l2) with |l1| <= |l2|, [N,1,H,W] each."""
    scale = sigma * sigma
    smooth, first, second = (gaussian_kernel(sigma, order) for order in (0, 1, 2))
    # Channels are hyy, hxx, hxy: scipy orders (2,0), (0,2), (1,1); rows (H) first.
    rows = correlate(gray, [second, smooth, first], 2)
    hyy, hxx, hxy = (correlate(rows, [smooth, second, first], 3) * scale).split(1, dim=1)
    half_trace = (hxx + hyy) / 2
    root = torch.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    first, second = half_trace + root, half_trace - root
    swap = first.abs() < second.abs()
    return torch.where(swap, first, second), torch.where(swap, second, first)


def quantile_c(eigenvalues, valid, quantile=C_QUANTILE):
    """Frangi ``c`` per frame: half the ``quantile`` of the max-over-scales Hessian norm on ``valid``."""
    norm = torch.stack([torch.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues]).amax(0)
    c = torch.zeros(len(norm), 1, 1, 1, dtype=torch.float32, device=norm.device)
    for index in range(len(norm)):
        values = norm[index][valid[index]]
        if values.numel():
            c[index] = 0.5 * torch.quantile(values.double(), quantile).float()
    return c


def vesselness(eigenvalues, *, c, beta=BETA):
    """Frangi vesselness for dark tubes (l2 > 0), maximum over scales, 0-1."""
    out = torch.zeros_like(eigenvalues[0][0])
    for l1, l2 in eigenvalues:
        safe = torch.where(l2 == 0, torch.full_like(l2, 1e-12), l2)
        blobness = (l1 / safe) ** 2
        strength = l1 * l1 + l2 * l2
        value = (torch.exp(-blobness / (2 * beta * beta))
                 * (1 - torch.exp(-strength / (2 * c * c))))
        out = torch.maximum(out, torch.where(l2 > 0, value, torch.zeros_like(value)))
    # A frame without positive c has no usable contrast scale.
    return torch.where(c > 0, out, torch.zeros_like(out))


def _respond(gray, ignore):
    """[N,1,H,W] float32 gray and bool ignore -> [N,H,W] uint8 vessel response."""
    clean = smooth_fill(gray, ignore)
    eigenvalues = [hessian_eigenvalues(clean, sigma) for sigma in VESSEL_SIGMAS]
    response = vesselness(eigenvalues, c=quantile_c(eigenvalues, ~ignore))
    response = torch.where(ignore, torch.zeros_like(response), response)
    return torch.round(response * 255.0).clamp(0, 255).to(torch.uint8)[:, 0]


def apply_batch(images, static_mask, *, device="cpu", chunk_size=CHUNK_SIZE):
    """Return the vessel response of each image as gray RGB, in input order.

    Frames of one size are filtered together on ``device`` in groups of
    ``chunk_size``; results do not depend on the grouping.
    """
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    device = torch.device(device)
    grays = [gray_array(image) for image in images]
    sizes = {}
    for index, gray in enumerate(grays):
        sizes.setdefault(gray.shape, []).append(index)
    outputs = [None] * len(grays)
    with torch.inference_mode(), exact_float32():
        for shape, indices in sizes.items():
            margin = _effective_margin(shape, EDGE_MARGIN)
            for start in range(0, len(indices), chunk_size):
                group = indices[start:start + chunk_size]
                ignores = [ignore_mask(grays[i], static=static_mask, margin=margin, cursor=CURSOR)
                           for i in group]
                gray = torch.from_numpy(np.stack([grays[i] for i in group])[:, None]).to(device)
                ignore = torch.from_numpy(np.stack(ignores)[:, None]).to(device)
                pixels = _respond(gray, ignore).cpu().numpy()
                for index, frame in zip(group, pixels):
                    outputs[index] = Image.fromarray(frame).convert("RGB")
    return outputs


def apply(image, static_mask, *, device="cpu"):
    """Return the 99.5th-percentile-``c`` Frangi dark-vessel response of ``image`` as gray RGB."""
    return apply_batch([image], static_mask, device=device)[0]

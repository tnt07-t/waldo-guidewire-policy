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
pieces) is computed on the CPU. On CUDA the elementwise steps and the W pass
run as Triton kernels (``vessel_kernels``) that repeat the same arithmetic.
"""

from functools import lru_cache

import numpy as np
from PIL import Image
import torch

from guidewire.data.image_filters.torch_ops import (
    correlate,
    exact_float32,
    frame_batches,
    gaussian_kernel,
    smooth_fill,
)

try:
    from guidewire.data.image_filters import vessel_kernels
except Exception:  # Triton is optional; CUDA then keeps the eager ops.
    vessel_kernels = None


VESSEL_SIGMAS = (3.0, 4.5, 6.0, 8.0)
BETA = 0.5
C_QUANTILE = 0.995
# Frames filtered together; bounds GPU memory near 2 GB at the native frame size.
CHUNK_SIZE = 16
# cleaned_vesselness implementations. "reference" is the original port,
# "eager" the same PyTorch ops with cached kernels and a sync-free ``c``.
# On CUDA, "elementwise" fuses everything after the convolutions into Triton,
# "fused" also the W pass; both are meant to match "eager" bit for bit.
# "fast" also moves cuDNN's H pass to Triton and matches to float32 rounding.
# "auto" is "fused" on CUDA with Triton and "eager" otherwise.
IMPLEMENTATIONS = ("reference", "eager", "elementwise", "fused", "fast")
IMPL = "auto"
_BITS = 16
_BINS = 1 << _BITS


def hessian_kernels(sigma):
    smooth, first, second = (gaussian_kernel(sigma, order) for order in (0, 1, 2))
    # Channels are hyy, hxx, hxy: scipy orders (2,0), (0,2), (1,1); rows (H) first.
    return [second, smooth, first], [smooth, second, first]


@lru_cache(maxsize=32)
def hessian_weights(sigma, device):
    """hessian_kernels as constant (vertical, horizontal) [3,taps] float32 tensors on ``device``."""
    return tuple(torch.as_tensor(np.stack(group), dtype=torch.float32, device=device)
                 for group in hessian_kernels(sigma))


def hessian_eigenvalues(gray, sigma, *, kernels=None):
    """Scale-normalized Hessian eigenvalues (l1, l2) with |l1| <= |l2|, [N,1,H,W] each."""
    scale = sigma * sigma
    vertical, horizontal = hessian_kernels(sigma) if kernels is None else kernels
    rows = correlate(gray, vertical, 2)
    hyy, hxx, hxy = (correlate(rows, horizontal, 3) * scale).split(1, dim=1)
    half_trace = (hxx + hyy) / 2
    root = torch.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    first, second = half_trace + root, half_trace - root
    swap = first.abs() < second.abs()
    return torch.where(swap, first, second), torch.where(swap, second, first)


def hessian_norm(eigenvalues):
    """Per-pixel maximum over scales of sqrt(l1^2 + l2^2)."""
    norm = None
    for l1, l2 in eigenvalues:
        value = torch.sqrt(l1 * l1 + l2 * l2)
        norm = value if norm is None else torch.maximum(norm, value)
    return norm


def quantile_c(eigenvalues, valid, quantile=C_QUANTILE):
    """Frangi ``c`` per frame: half the ``quantile`` of the max-over-scales Hessian norm on ``valid``."""
    norm = torch.stack([torch.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues]).amax(0)
    c = torch.zeros(len(norm), 1, 1, 1, dtype=torch.float32, device=norm.device)
    for index in range(len(norm)):
        values = norm[index][valid[index]]
        if values.numel():
            c[index] = 0.5 * torch.quantile(values.double(), quantile).float()
    return c


def frangi_c(norm, valid, quantile=C_QUANTILE, *, method=None):
    """quantile_c from the max-over-scales norm, bit for bit, without a host sync.

    Both methods pick the same two order statistics as torch.quantile and
    interpolate them in float64: "topk" sorts the upper tail, "radix" (the
    CUDA default) counts float32 bit patterns.
    """
    count = len(norm)
    flat, inside = norm.reshape(count, -1), valid.reshape(count, -1)
    nan = flat.isnan()
    totals = inside.sum(1)
    ranks = quantile * (totals.double() - 1)
    below = ranks.floor()
    positions = torch.stack((below, ranks.ceil()), 1).long()
    method = method or ("radix" if flat.is_cuda else "topk")
    if method == "topk":
        pair = _upper_tail(flat, inside, totals, positions, quantile)
    elif method == "radix":
        pair = _radix_select(flat, inside & ~nan, positions.clamp(min=0))
    else:
        raise ValueError(f"unknown selection {method!r}")
    value = torch.lerp(pair[:, 0].double(), pair[:, 1].double(), ranks - below)
    # One NaN among the values makes their quantile NaN.
    value = torch.where((nan & inside).any(1), torch.full_like(value, torch.nan), value)
    c = torch.where(totals > 0, 0.5 * value.float(), torch.zeros_like(value, dtype=torch.float32))
    return c.view(count, 1, 1, 1)


def _upper_tail(flat, inside, totals, positions, quantile):
    from_top = (totals - 1)[:, None] - positions
    # A full frame bounds the rank, avoiding a CUDA scalar read per filter.
    # The extra entry absorbs float64 rounding of the rank.
    tail = min(flat.shape[1], int(np.ceil((1 - quantile) * (flat.shape[1] - 1))) + 2)
    ordered = flat.masked_fill(~inside, -torch.inf).topk(tail, dim=1).values
    return ordered.gather(1, from_top.clamp(0, tail - 1))


def _radix_select(flat, keep, positions):
    """Ascending order statistics [N,2] at ``positions`` among ``keep`` of nonnegative ``flat``.

    Nonnegative float32 values order like their bit patterns. A histogram of
    the high 16 bits finds the lower statistic's bucket and one of the low 16
    bits inside that bucket its exact bits. The upper statistic repeats it
    unless every copy lies below its rank, then it is the next larger value.
    """
    count, device = len(flat), flat.device
    # Norms are never negative; clearing the sign only turns -0 into the equal +0.
    bits = flat.contiguous().view(torch.int32) & 0x7FFFFFFF
    high, low = bits >> _BITS, bits & (_BINS - 1)
    offsets = torch.arange(count, dtype=torch.int32, device=device)[:, None] * _BINS
    ones = torch.ones(bits.numel(), dtype=torch.int32, device=device)
    rank = positions[:, :1]
    # Skipped pixels land in buckets no value reaches (sign bit set), spread
    # over their low bits so their atomic adds do not contend.
    index = torch.where(keep, high, (low & 0x7FFF) | 0x8000) + offsets
    counts = torch.zeros(count * _BINS, dtype=torch.int32, device=device)
    cumulative = counts.index_add_(0, index.flatten(), ones).view(count, _BINS)[:, :0x8000].cumsum(1)
    bucket = torch.searchsorted(cumulative, rank, right=True).clamp(max=0x7FFF)
    before = torch.where(bucket > 0, cumulative.gather(1, (bucket - 1).clamp(min=0)), 0)
    index = torch.where(keep & (high == bucket), low + offsets, low + count * _BINS)
    counts = torch.zeros((count + 1) * _BINS, dtype=torch.int32, device=device)
    within = counts.index_add_(0, index.flatten(), ones)[:count * _BINS].view(count, _BINS).cumsum(1)
    digit = torch.searchsorted(within, rank - before, right=True).clamp(max=_BINS - 1)
    lower = bucket << _BITS | digit
    through = before + within.gather(1, digit)
    larger = torch.where(keep & (bits > lower), bits, 0x7FFFFFFF).amin(1, keepdim=True)
    upper = torch.where(through > positions[:, 1:], lower, larger)
    return torch.cat((lower, upper), 1).to(torch.int32).view(torch.float32)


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


def resolve_impl(impl, clean):
    """The implementation ``cleaned_vesselness`` runs for ``impl`` (default IMPL) on ``clean``."""
    impl = IMPL if impl is None else impl
    triton = vessel_kernels is not None and clean.is_cuda
    if impl == "auto":
        return "fused" if triton else "eager"
    if impl not in IMPLEMENTATIONS:
        raise ValueError(f"unknown implementation {impl!r}")
    if impl in ("elementwise", "fused", "fast") and not triton:
        raise ValueError(f"{impl!r} needs Triton and CUDA tensors")
    return impl


def cleaned_vesselness(clean, ignore, *, impl=None):
    """Continuous [N,1,H,W] vessel response from cleaned grayscale and an ignore mask."""
    impl = resolve_impl(impl, clean)
    if impl == "reference":
        eigenvalues = [hessian_eigenvalues(clean, sigma) for sigma in VESSEL_SIGMAS]
        response = vesselness(eigenvalues, c=quantile_c(eigenvalues, ~ignore))
    elif impl == "eager":
        eigenvalues = [hessian_eigenvalues(clean, sigma, kernels=hessian_weights(sigma, clean.device))
                       for sigma in VESSEL_SIGMAS]
        response = vesselness(eigenvalues, c=frangi_c(hessian_norm(eigenvalues), ~ignore))
    else:
        return _fused_vesselness(clean, ignore, impl)
    return torch.where(ignore, torch.zeros_like(response), response)


def _fused_vesselness(clean, ignore, impl):
    """One Hessian pass per scale into a shared eigenvalue buffer, ``c``, then one response pass."""
    clean = clean.contiguous()
    count, _, height, width = clean.shape
    eigenvalues = clean.new_empty((len(VESSEL_SIGMAS), 2, count, height, width))
    norm = clean.new_empty((count, 1, height, width))
    for index, sigma in enumerate(VESSEL_SIGMAS):
        vertical, horizontal = hessian_weights(sigma, clean.device)
        rows = vessel_kernels.rows(clean, vertical) if impl == "fast" else correlate(clean, vertical, 2)
        if impl == "elementwise":
            rows, horizontal = correlate(rows, horizontal, 3), None
        vessel_kernels.hessian(rows, horizontal, sigma * sigma, eigenvalues[index], norm,
                               first=index == 0)
    return vessel_kernels.frangi(eigenvalues, frangi_c(norm, ~ignore), ignore, BETA)


def _respond(gray, ignore):
    """[N,1,H,W] float32 gray and bool ignore -> [N,H,W] uint8 vessel response."""
    response = cleaned_vesselness(smooth_fill(gray, ignore), ignore)
    return torch.round(response * 255.0).clamp(0, 255).to(torch.uint8)[:, 0]


def apply_batch(images, static_mask, *, device="cpu", chunk_size=CHUNK_SIZE):
    """Return the vessel response of each image as gray RGB, in input order.

    Frames of one size are filtered together on ``device`` in groups of
    ``chunk_size``; results do not depend on the grouping.
    """
    images = list(images)
    outputs = [None] * len(images)
    with torch.inference_mode(), exact_float32():
        for group, gray, ignore in frame_batches(images, static_mask, device=device,
                                                 chunk_size=chunk_size):
            for index, frame in zip(group, _respond(gray, ignore).cpu().numpy()):
                outputs[index] = Image.fromarray(frame).convert("RGB")
    return outputs


def apply(image, static_mask, *, device="cpu"):
    """Return the 99.5th-percentile-``c`` Frangi dark-vessel response of ``image`` as gray RGB."""
    return apply_batch([image], static_mask, device=device)[0]

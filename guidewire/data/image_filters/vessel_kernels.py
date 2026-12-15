"""Triton kernels for the fused CUDA path of ``vessel_enhancement``.

Each kernel repeats the PyTorch reference arithmetic op for op in float32:
products and sums rounded separately (FMA contraction off), IEEE division and
square root, libdevice ``expf`` (what ``torch.exp`` calls), ``x / 2`` as
``x * 0.5`` like PyTorch's CPU-scalar division, NaN-propagating maxima.
The W pass accumulates taps in order with one FMA each, exactly like
PyTorch's native depthwise convolution that ``correlate`` reaches for that
pass. Triton runs libdevice with denormals flushed, so only results below
1.2e-38 can differ from the eager ops; they round to the same 8-bit levels
and vanish next to any cost floor.
"""

import numpy as np
import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:
    from triton.language.extra.cuda import libdevice


ROW_BLOCK = 128
PIXEL_BLOCK = 1024


@triton.jit
def _nan_max(a, b):
    # torch.maximum and amax propagate NaN.
    return tl.where((a > b) | (a != a), a, b)


@triton.jit
def rows_kernel(x_ptr, w_ptr, out_ptr, height, width, TAPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    frame = row // height
    y = row - frame * height
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = cols < width
    first = tl.zeros([BLOCK], tl.float32)
    second = tl.zeros([BLOCK], tl.float32)
    third = tl.zeros([BLOCK], tl.float32)
    for tap in tl.static_range(TAPS):
        # Clamped rows replicate the edge like F.pad(mode="replicate").
        source = tl.minimum(tl.maximum(y + (tap - TAPS // 2), 0), height - 1)
        x = tl.load(x_ptr + (frame * height + source) * width + cols, mask=inside, other=0.0)
        first = tl.fma(tl.load(w_ptr + tap), x, first)
        second = tl.fma(tl.load(w_ptr + TAPS + tap), x, second)
        third = tl.fma(tl.load(w_ptr + 2 * TAPS + tap), x, third)
    plane = height * width
    out = out_ptr + (frame * 3 * height + y) * width + cols
    tl.store(out, first, mask=inside)
    tl.store(out + plane, second, mask=inside)
    tl.store(out + 2 * plane, third, mask=inside)


@triton.jit
def hessian_kernel(rows_ptr, w_ptr, l1_ptr, l2_ptr, norm_ptr, height, width, scale,
                   TAPS: tl.constexpr, CONVOLVE: tl.constexpr, FIRST: tl.constexpr,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    frame = row // height
    y = row - frame * height
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = cols < width
    plane = height * width
    source = rows_ptr + (frame * 3 * height + y) * width
    if CONVOLVE:
        hyy = tl.zeros([BLOCK], tl.float32)
        hxx = tl.zeros([BLOCK], tl.float32)
        hxy = tl.zeros([BLOCK], tl.float32)
        for tap in tl.static_range(TAPS):
            col = tl.minimum(tl.maximum(cols + (tap - TAPS // 2), 0), width - 1)
            hyy = tl.fma(tl.load(w_ptr + tap), tl.load(source + col), hyy)
            hxx = tl.fma(tl.load(w_ptr + TAPS + tap), tl.load(source + plane + col), hxx)
            hxy = tl.fma(tl.load(w_ptr + 2 * TAPS + tap), tl.load(source + 2 * plane + col), hxy)
    else:
        hyy = tl.load(source + cols, mask=inside, other=0.0)
        hxx = tl.load(source + plane + cols, mask=inside, other=0.0)
        hxy = tl.load(source + 2 * plane + cols, mask=inside, other=0.0)
    hyy = hyy * scale
    hxx = hxx * scale
    hxy = hxy * scale
    half_trace = (hxx + hyy) * 0.5
    gap = (hxx - hyy) * 0.5
    root = libdevice.sqrt_rn(gap * gap + hxy * hxy)
    first = half_trace + root
    second = half_trace - root
    swap = tl.abs(first) < tl.abs(second)
    l1 = tl.where(swap, first, second)
    l2 = tl.where(swap, second, first)
    pixel = frame * plane + y * width + cols
    tl.store(l1_ptr + pixel, l1, mask=inside)
    tl.store(l2_ptr + pixel, l2, mask=inside)
    norm = libdevice.sqrt_rn(l1 * l1 + l2 * l2)
    if not FIRST:
        norm = _nan_max(tl.load(norm_ptr + pixel, mask=inside, other=0.0), norm)
    tl.store(norm_ptr + pixel, norm, mask=inside)


@triton.jit
def frangi_kernel(eig_ptr, c_ptr, ignore_ptr, out_ptr, stride, plane, inverse,
                  SCALES: tl.constexpr, BLOCK: tl.constexpr):
    frame = tl.program_id(1).to(tl.int64)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = offsets < plane
    pixel = frame * plane + offsets
    c = tl.load(c_ptr + frame)
    spread = (c * 2.0) * c
    out = tl.zeros([BLOCK], tl.float32)
    for scale in tl.static_range(SCALES):
        l1 = tl.load(eig_ptr + 2 * scale * stride + pixel, mask=inside, other=0.0)
        l2 = tl.load(eig_ptr + (2 * scale + 1) * stride + pixel, mask=inside, other=0.0)
        ratio = libdevice.div_rn(l1, tl.where(l2 == 0, 1e-12, l2))
        blob = libdevice.exp(-(ratio * ratio) * inverse)
        strength = l1 * l1 + l2 * l2
        contrast = 1.0 - libdevice.exp(libdevice.div_rn(-strength, spread))
        out = _nan_max(out, tl.where(l2 > 0, blob * contrast, 0.0))
    out = tl.where(c > 0, out, 0.0)
    ignored = tl.load(ignore_ptr + pixel, mask=inside, other=1) != 0
    tl.store(out_ptr + pixel, tl.where(ignored, 0.0, out), mask=inside)


def rows(gray, weights):
    """``correlate(gray, weights, 2)`` for [N,1,H,W] and three [3,taps] kernels, tap by tap."""
    count, _, height, width = gray.shape
    out = gray.new_empty((count, 3, height, width))
    rows_kernel[(count * height, triton.cdiv(width, ROW_BLOCK))](
        gray, weights, out, height, width, TAPS=weights.shape[1], BLOCK=ROW_BLOCK,
        enable_fp_fusion=False)
    return out


def hessian(rows, weights, scale, eigenvalues, norm, *, first):
    """Scaled Hessian eigenvalues into ``eigenvalues`` [2,N,H,W]; running max norm into ``norm``.

    ``rows`` is the H pass [N,3,H,W]. With ``weights`` [3,taps] the kernel
    also runs the W pass; with None, ``rows`` already holds both passes.
    """
    count, _, height, width = rows.shape
    hessian_kernel[(count * height, triton.cdiv(width, ROW_BLOCK))](
        rows, rows if weights is None else weights, eigenvalues[0], eigenvalues[1], norm,
        height, width, float(scale), TAPS=1 if weights is None else weights.shape[1],
        CONVOLVE=weights is not None, FIRST=first, BLOCK=ROW_BLOCK, enable_fp_fusion=False)


def frangi(eigenvalues, c, ignore, beta):
    """Masked max-over-scales response [N,1,H,W] from [S,2,N,H,W] eigenvalues and c [N,1,1,1]."""
    scales, _, count, height, width = eigenvalues.shape
    plane = height * width
    out = eigenvalues.new_empty((count, 1, height, width))
    # PyTorch divides by a Python scalar as a product with its float32 reciprocal.
    inverse = float(np.float32(1) / np.float32(2 * beta * beta))
    frangi_kernel[(triton.cdiv(plane, PIXEL_BLOCK), count)](
        eigenvalues, c.contiguous(), ignore.contiguous().view(torch.uint8), out, count * plane, plane, inverse,
        SCALES=scales, BLOCK=PIXEL_BLOCK, enable_fp_fusion=False)
    return out

"""Pillow's 8-bit bicubic resize on tensors, bit for bit.

``DINOv2Preprocessor`` resizes with Pillow on the CPU. This mirrors Pillow's
``Resample.c`` for 8-bit channels (double-precision coefficients, their 22-bit
fixed-point rounding, the horizontal pass before the vertical one, and the
8-bit intermediate), so frames already on the GPU are resized there and still
equal ``Image.resize(size, Image.Resampling.BICUBIC)``.
tests/test_pillow_resize.py keeps Pillow as the reference.
"""

from functools import lru_cache

import numpy as np
import PIL
import torch


PILLOW_MAJOR = int(PIL.__version__.split(".")[0])
PRECISION_BITS = 32 - 8 - 2
# Pillow's bicubic kernel reaches two source pixels to each side.
SUPPORT = 2.0


def _bicubic(x):
    """Pillow's ``bicubic_filter`` (a = -0.5), same operation order."""
    x = np.abs(x)
    near = ((1.5 * x - 2.5) * x) * x + 1.0
    far = (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
    return np.where(x < 1.0, near, np.where(x < 2.0, far, 0.0))


@lru_cache(maxsize=64)
def _coefficients(in_size, out_size):
    """Pillow's ``precompute_coeffs`` and ``normalize_coeffs_8bpc`` for one axis.

    Returns the first source index of every output pixel [out] and its
    fixed-point weights [out, taps]; unused taps weigh zero.
    """
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = SUPPORT * filterscale
    taps = int(np.ceil(support)) * 2 + 1
    center = (np.arange(out_size) + 0.5) * scale
    # C's (int) cast and astype both truncate toward zero.
    first = np.maximum((center - support + 0.5).astype(np.int64), 0)
    last = np.minimum((center + support + 0.5).astype(np.int64), in_size)
    offsets = np.arange(taps)[None]
    weights = _bicubic((offsets + first[:, None] - center[:, None] + 0.5) * (1.0 / filterscale))
    weights[offsets >= (last - first)[:, None]] = 0.0
    # Pillow sums the taps in order; numpy's own sum would pair them up.
    total = np.zeros(out_size)
    for tap in range(taps):
        total += weights[:, tap]
    total = total[:, None]
    weights = np.divide(weights, total, out=weights.copy(), where=total != 0.0)
    fixed = np.trunc(np.where(weights < 0, -0.5, 0.5) + weights * (1 << PRECISION_BITS))
    return first, fixed.astype(np.int32)


def _resample(pixels, axis, out_size):
    """One pass of Pillow's 8-bit resampling along ``axis``."""
    in_size = pixels.shape[axis]
    first, fixed = _coefficients(in_size, out_size)
    first = torch.from_numpy(first).to(pixels.device)
    fixed = torch.from_numpy(fixed).to(pixels.device)
    shape = [1] * pixels.ndim
    shape[axis] = out_size
    # Pillow accumulates in 32-bit integers from half a unit, then shifts and clips.
    total = torch.full((1,), 1 << (PRECISION_BITS - 1), dtype=torch.int32, device=pixels.device)
    for tap in range(fixed.shape[1]):
        index = (first + tap).clamp_max(in_size - 1)
        total = total + pixels.index_select(axis, index).to(torch.int32) * fixed[:, tap].view(shape)
    return (total >> PRECISION_BITS).clamp_(0, 255).to(torch.uint8)


def resize_bicubic(pixels, size_wh):
    """``Image.resize(size_wh, Image.Resampling.BICUBIC)`` of uint8 [..., H, W] channels.

    Every leading dimension (batch, channel) is resized independently, on the
    device of ``pixels``. The result is uint8 [..., height, width].
    """
    if pixels.dtype != torch.uint8 or pixels.ndim < 2:
        raise ValueError("Expected uint8 pixels [..., H, W]")
    width, height = size_wh
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("size_wh must hold two positive integers")
    if 0 in pixels.shape[-2:]:
        raise ValueError("pixels must not be empty")
    passes = [(pixels.ndim - 1, width), (pixels.ndim - 2, height)]
    if not _horizontal_first(pixels.shape[-1], pixels.shape[-2], width, height):
        passes.reverse()
    for axis, size in passes:
        if pixels.shape[axis] != size:
            pixels = _resample(pixels, axis, size)
    return pixels


def _horizontal_first(in_width, in_height, width, height):
    """Pillow's pass order; the first pass's 8-bit rounding makes the order matter.

    Pillow 13 runs the vertical pass first when the height shrinks by more
    than twice what the width does. Earlier versions always start horizontally.
    """
    if PILLOW_MAJOR < 13:
        return True
    return not (in_height - height > 0 and in_height - height > (in_width - width) * 2)

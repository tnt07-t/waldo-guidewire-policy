"""Vessel enhancement from notebooks/results/09_vessel_enhancement.ipynb.

Direct port of Technique 9 (``frangi_comparison``, finalized ``resp_995``):
build the edge/static-overlay/cursor ignore mask, refill ignored pixels
(``clean_frame``), then apply a multiscale Frangi filter for dark tubes
(sigmas 3, 4.5, 6, 8; beta 0.5) whose sensitivity ``c`` is half the 99.5th
percentile of the per-pixel max-over-scales Hessian norm on usable pixels.
Ignored pixels are zeroed and the continuous 0-1 response is returned as an
8-bit gray RGB image (``rint(response * 255)``): vessels bright, background dark.
The notebook runs this per frame (goal and f6 alike), so no other frame is used.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

from guidewire.data.wire_localization import (
    CURSOR,
    EDGE_MARGIN,
    _effective_margin,
    clean_frame,
    gray_array,
    ignore_mask,
)


VESSEL_SIGMAS = (3.0, 4.5, 6.0, 8.0)
BETA = 0.5
C_QUANTILE = 0.995


def hessian_eigenvalues(gray, sigma):
    """Scale-normalized Hessian eigenvalues (l1, l2) with |l1| <= |l2|."""
    gray = np.asarray(gray, dtype=np.float32)
    scale = sigma * sigma
    hyy = ndimage.gaussian_filter(gray, sigma, order=(2, 0), mode="nearest") * scale
    hxx = ndimage.gaussian_filter(gray, sigma, order=(0, 2), mode="nearest") * scale
    hxy = ndimage.gaussian_filter(gray, sigma, order=(1, 1), mode="nearest") * scale
    half_trace = (hxx + hyy) / 2
    root = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    first, second = half_trace + root, half_trace - root
    swap = np.abs(first) < np.abs(second)
    return np.where(swap, first, second), np.where(swap, second, first)


def quantile_c(eigenvalues, valid, quantile=C_QUANTILE):
    """Frangi ``c``: half the ``quantile`` of the max-over-scales Hessian norm on ``valid``."""
    norm = np.max([np.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues], axis=0)
    values = norm[valid]
    return 0.5 * float(np.quantile(values, quantile)) if values.size else 0.0


def vesselness(eigenvalues, *, c, beta=BETA):
    """Frangi vesselness for dark tubes (l2 > 0), maximum over scales, 0-1."""
    out = np.zeros(eigenvalues[0][0].shape, dtype=np.float32)
    if not c > 0:
        return out
    for l1, l2 in eigenvalues:
        safe = np.where(l2 == 0, 1e-12, l2)
        blobness = (l1 / safe) ** 2
        strength = l1 * l1 + l2 * l2
        value = np.exp(-blobness / (2 * beta * beta)) * (1 - np.exp(-strength / (2 * c * c)))
        out = np.maximum(out, np.where(l2 > 0, value, 0.0).astype(np.float32))
    return out


def apply(image, static_mask):
    """Return the 99.5th-percentile-``c`` Frangi dark-vessel response of ``image`` as gray RGB."""
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    ignore = ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)
    clean = clean_frame(gray, ignore)
    eigenvalues = [hessian_eigenvalues(clean, sigma) for sigma in VESSEL_SIGMAS]
    response = vesselness(eigenvalues, c=quantile_c(eigenvalues, ~ignore))
    response = np.where(ignore, 0.0, response)
    pixels = np.clip(np.rint(response * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels).convert("RGB")

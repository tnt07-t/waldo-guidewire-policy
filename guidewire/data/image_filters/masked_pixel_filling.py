"""Masked-pixel filling from notebooks/results/05_masked_pixel_filling.ipynb.

Direct port of Technique 5: combine the 15 px frame edge, the fitted static
overlay mask (padded fixed-overlay boxes, including the warning text) and the
per-frame cursor mask into one ignore mask, then refill every ignored pixel by
normalized convolution from sigma = 3, doubling sigma until each masked pixel
has at least 0.05 unmasked support. Unmasked pixels are left untouched and the
cleaned grayscale frame is returned as RGB.
"""

import numpy as np
from PIL import Image

from guidewire.data.wire_localization import (
    CURSOR,
    EDGE_MARGIN,
    _effective_margin,
    clean_frame,
    gray_array,
    ignore_mask,
)


SIGMA = 3.0


def apply(image, static_mask):
    """Return ``image`` as RGB with edge, overlay and cursor pixels smoothly refilled."""
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    ignore = ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)
    clean = clean_frame(gray, ignore, sigma=SIGMA)
    pixels = np.clip(np.rint(clean * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels).convert("RGB")

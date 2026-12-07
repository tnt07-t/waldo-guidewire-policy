"""Background flattening from notebooks/results/06_background_flattening.ipynb.

Direct port of Technique 6: build the ignore mask (15 px frame edge, fitted
static overlay mask and per-frame cursor), refill ignored pixels from their
surroundings (sigma = 3 normalized convolution) so they do not leak into the
background estimate, then divide the cleaned grayscale frame by its sigma = 60
Gaussian blur, scale to mean 0.5 and clip to [0, 1]. Ignored pixels read 0.5.
The flattened channel is mapped back to 8 bits and returned as RGB.
"""

import numpy as np
from PIL import Image

from guidewire.data.wire_localization import (
    CURSOR,
    EDGE_MARGIN,
    _effective_margin,
    clean_frame,
    gaussian,
    gray_array,
    ignore_mask,
)


SIGMA = 60.0


def apply(image, static_mask):
    """Return ``image`` as RGB with slow brightness variation divided out."""
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    ignore = ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)
    clean = clean_frame(gray, ignore)
    flat = np.clip(0.5 * clean / np.maximum(gaussian(clean, SIGMA), 1e-3), 0.0, 1.0)
    flat = np.where(ignore, 0.5, flat)
    pixels = np.clip(np.rint(flat * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels).convert("RGB")

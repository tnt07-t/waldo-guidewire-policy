"""Wire enhancement from notebooks/results/07_wire_enhancement.ipynb.

Direct port of Technique 7: refill the frame edge, fixed overlays and cursor
from their surroundings, apply a light Gaussian blur (sigma 0.7) and a 7 px
black top-hat (zero on ignored pixels), and scale the response by its
99.9th percentile over usable pixels, as the notebook's
"7 px black top-hat (sigma = 0.7)" panel shows it. The thin dark wire comes
out bright on a dark background.
"""

import numpy as np
from PIL import Image

from guidewire.data.wire_localization import (
    CURSOR, EDGE_MARGIN, _effective_margin, clean_frame, gray_array, ignore_mask, wire_response,
)

WINDOW = 7
BLUR = 0.7
TOP_QUANTILE = 0.999


def apply(image, static_mask):
    """Full-frame PIL image -> RGB image of the scaled 7 px wire top-hat, same size."""
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    ignore = ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)
    clean = clean_frame(gray, ignore)
    response = wire_response(clean, ignore, window=WINDOW, blur=BLUR)
    values = response[~ignore]
    top = float(np.quantile(values, TOP_QUANTILE)) if values.size else 0.0
    scaled = np.clip(response / max(top, 1e-6), 0.0, 1.0)
    u8 = np.clip(np.rint(scaled * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="L").convert("RGB")

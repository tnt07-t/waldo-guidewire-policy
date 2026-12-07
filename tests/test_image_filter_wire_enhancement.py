"""Invented images only; no real data or pretrained weights are needed."""

import unittest

import numpy as np
from PIL import Image

from guidewire.data.image_filters import wire_enhancement


def thin_line_frame(width=160, height=120):
    """Bright frame with a 3 px dark horizontal line and a mild vertical gradient."""
    rows = np.linspace(190.0, 210.0, height, dtype=np.float32)[:, None]
    gray = np.repeat(rows, width, axis=1)
    gray[59:62, 30:130] = 90.0
    return Image.fromarray(gray.astype(np.uint8), mode="L").convert("RGB")


class WireEnhancementTests(unittest.TestCase):
    def test_keeps_size_and_returns_rgb(self):
        image = thin_line_frame()
        out = wire_enhancement.apply(image, None)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, image.size)

    def test_thin_dark_line_is_brighter_than_background(self):
        out = np.asarray(wire_enhancement.apply(thin_line_frame(), None).convert("L"),
                         dtype=np.float32)
        line = out[59:62, 40:120].mean()
        background = out[25:45, 40:120].mean()
        self.assertGreater(line, 150.0)
        self.assertLess(background, 20.0)

    def test_static_mask_pixels_are_zero(self):
        static = np.zeros((120, 160), dtype=bool)
        static[50:70, 60:90] = True
        out = np.asarray(wire_enhancement.apply(thin_line_frame(), static))
        self.assertEqual(int(out[50:70, 60:90].max()), 0)
        self.assertGreater(int(out[59:62, 40:55].max()), 200)


if __name__ == "__main__":
    unittest.main()

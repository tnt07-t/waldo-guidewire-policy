"""Invented-frame checks for the notebook 09 vessel enhancement filter."""

import unittest

import numpy as np
from PIL import Image

from guidewire.data.image_filters.vessel_enhancement import apply


def synthetic_frame():
    """Bright 200 frame with a wide dark tube (12 px) running across it."""
    pixels = np.full((120, 140), 200, dtype=np.uint8)
    pixels[54:66, 25:115] = 80
    return Image.fromarray(pixels).convert("RGB")


class VesselEnhancementTests(unittest.TestCase):
    def test_returns_rgb_of_the_same_size(self):
        image = synthetic_frame()
        static = np.zeros((image.height, image.width), dtype=bool)
        for mask in (static, None):
            with self.subTest(static=mask is not None):
                out = apply(image, mask)
                self.assertEqual(out.mode, "RGB")
                self.assertEqual(out.size, image.size)

    def test_dark_tube_is_brighter_than_background(self):
        out = np.asarray(apply(synthetic_frame(), None))
        self.assertTrue(np.array_equal(out[..., 0], out[..., 1]))
        self.assertTrue(np.array_equal(out[..., 0], out[..., 2]))
        gray = out[..., 0].astype(float)
        tube = gray[57:63, 50:90].mean()
        background = gray[20:40, 30:110].mean()
        self.assertGreater(tube, background + 50)
        self.assertEqual(int(gray[:15].max()), 0)

    def test_static_overlay_pixels_are_zero(self):
        image = synthetic_frame()
        static = np.zeros((image.height, image.width), dtype=bool)
        static[50:70, 60:80] = True
        gray = np.asarray(apply(image, static))[..., 0]
        self.assertEqual(int(gray[50:70, 60:80].max()), 0)


if __name__ == "__main__":
    unittest.main()

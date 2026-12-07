"""Invented-frame checks for the notebook 05 masked-pixel filling filter."""

import unittest

import numpy as np
from PIL import Image

from guidewire.data.image_filters.masked_pixel_filling import apply


def synthetic_frame():
    """Gray 100 frame with a white border, a white overlay block, a cursor blob and a dark wire."""
    pixels = np.full((100, 120), 100, dtype=np.uint8)
    pixels[:15] = pixels[-15:] = 255
    pixels[:, :15] = pixels[:, -15:] = 255
    pixels[20:45, 60:100] = 255
    pixels[60:66, 30:36] = 250
    pixels[75:78, 40:90] = 20
    static = np.zeros(pixels.shape, dtype=bool)
    static[20:45, 60:100] = True
    return Image.fromarray(pixels).convert("RGB"), static


class MaskedPixelFillingTests(unittest.TestCase):
    def test_returns_rgb_of_the_same_size(self):
        image, static = synthetic_frame()
        for mask in (static, None):
            with self.subTest(static=mask is not None):
                filled = apply(image, mask)
                self.assertEqual(filled.mode, "RGB")
                self.assertEqual(filled.size, image.size)

    def test_fills_edge_overlay_and_cursor_but_keeps_unmasked_pixels(self):
        image, static = synthetic_frame()
        raw = np.asarray(image.convert("L"))
        out = np.asarray(apply(image, static))

        self.assertTrue(np.array_equal(out[..., 0], out[..., 1]))
        self.assertTrue(np.array_equal(out[..., 0], out[..., 2]))
        gray = out[..., 0].astype(int)
        self.assertLess(gray[:15].max(), 200)
        self.assertLess(gray[:, -15:].max(), 200)
        self.assertLess(np.abs(gray[20:45, 60:100] - 100).max(), 10)
        self.assertLess(np.abs(gray[60:66, 30:36] - 100).max(), 10)
        self.assertTrue(np.array_equal(gray[75:78, 40:90], raw[75:78, 40:90]))
        self.assertTrue(np.array_equal(gray[45:55, 20:60], raw[45:55, 20:60]))

    def test_without_static_mask_the_overlay_block_stays(self):
        image, _ = synthetic_frame()
        gray = np.asarray(apply(image, None).convert("L"))
        self.assertEqual(int(gray[25:40, 65:95].min()), 255)


if __name__ == "__main__":
    unittest.main()

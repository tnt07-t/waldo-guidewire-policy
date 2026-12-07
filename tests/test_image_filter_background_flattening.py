"""Invented images only; no real data or pretrained weights are needed."""

import unittest

import numpy as np
from PIL import Image

from guidewire.data.image_filters import background_flattening


def ramp_frame(size=600, line_column=None):
    """Horizontal brightness ramp (60 -> 200) with an optional 3 px dark vertical line."""
    row = np.linspace(60.0, 200.0, size)
    pixels = np.tile(row, (size, 1))
    if line_column is not None:
        pixels[:, line_column - 1:line_column + 2] -= 40.0
    return Image.fromarray(np.rint(pixels).astype(np.uint8)).convert("RGB")


class BackgroundFlatteningTests(unittest.TestCase):
    def test_returns_rgb_of_the_same_size(self):
        image = ramp_frame(size=120).resize((130, 120))
        out = background_flattening.apply(image, None)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, image.size)

    def test_flattens_a_smooth_gradient_and_keeps_thin_dark_structures(self):
        image = ramp_frame(line_column=450)
        out = np.asarray(background_flattening.apply(image, None).convert("L"), dtype=np.float32)
        raw = np.asarray(image.convert("L"), dtype=np.float32)
        center = (slice(200, 400), slice(200, 400))
        self.assertGreater(raw[center].std(), 10.0)
        self.assertLess(out[center].std(), 2.0)
        self.assertAlmostEqual(float(out[center].mean()), 128.0, delta=3.0)
        self.assertLess(float(out[200:400, 450].mean()), 110.0)

    def test_ignored_pixels_read_mid_gray(self):
        image = ramp_frame(size=200)
        static = np.zeros((200, 200), dtype=bool)
        static[80:120, 80:120] = True
        out = np.asarray(background_flattening.apply(image, static).convert("L"))
        self.assertTrue((out[80:120, 80:120] == 128).all())
        self.assertTrue((out[:15] == 128).all())


if __name__ == "__main__":
    unittest.main()

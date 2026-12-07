"""Invented images only; no real data or pretrained weights are needed."""

import unittest

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from guidewire.data.image_filters import background_flattening
from guidewire.data.image_filters.background_flattening import SIGMA, apply, apply_batch
from guidewire.data.wire_localization import (
    CURSOR, EDGE_MARGIN, _effective_margin, clean_frame, gray_array, ignore_mask,
)


def reference_apply(image, static_mask):
    """The notebook's scipy.ndimage version, kept as the oracle for the batched port."""
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    ignore = ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)
    clean = clean_frame(gray, ignore)
    blurred = ndimage.gaussian_filter(np.asarray(clean, dtype=np.float32), SIGMA, mode="nearest")
    flat = np.clip(0.5 * clean / np.maximum(blurred, 1e-3), 0.0, 1.0)
    flat = np.where(ignore, 0.5, flat)
    return np.clip(np.rint(flat * 255.0), 0, 255).astype(np.uint8)


def ramp_frame(size=600, line_column=None):
    """Horizontal brightness ramp (60 -> 200) with an optional 3 px dark vertical line."""
    row = np.linspace(60.0, 200.0, size)
    pixels = np.tile(row, (size, 1))
    if line_column is not None:
        pixels[:, line_column - 1:line_column + 2] -= 40.0
    return Image.fromarray(np.rint(pixels).astype(np.uint8)).convert("RGB")


def textured_frame(seed, size=(150, 130)):
    """Smooth random background with dark tubes of several widths and a light cursor."""
    rng = np.random.default_rng(seed)
    width, height = size
    background = ndimage.gaussian_filter(rng.normal(150, 40, (height, width)), 6)
    yy, xx = np.mgrid[:height, :width]
    for _ in range(4):
        angle, offset, radius = rng.uniform(0, np.pi), rng.uniform(-40, 40), rng.uniform(2, 9)
        distance = np.abs((xx - width / 2) * np.sin(angle) - (yy - height / 2) * np.cos(angle) - offset)
        background -= 60 * np.exp(-(distance / radius) ** 2)
    pixels = np.clip(background + rng.normal(0, 3, background.shape), 0, 255).astype(np.uint8)
    pixels[40:46, 70:75] = 250
    return Image.fromarray(pixels).convert("RGB")


def gray_of(image):
    return np.asarray(image)[..., 0]


class BackgroundFlatteningTests(unittest.TestCase):
    def assertMatchesReference(self, actual, expected):
        difference = np.abs(actual.astype(int) - expected.astype(int))
        # Float32 rounding can move a value across a half-level; nothing more.
        self.assertLessEqual(int(difference.max()), 1)
        self.assertLess(float((difference > 0).mean()), 0.002)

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

    def test_matches_scipy_reference(self):
        # The sigma = 60 kernel (radius 240) fits inside the frame.
        static = np.zeros((260, 300), dtype=bool)
        static[180:220, 40:120] = True
        for seed in range(3):
            for mask in (None, static):
                with self.subTest(seed=seed, static=mask is not None):
                    image = textured_frame(seed, size=(300, 260))
                    out = apply(image, mask)
                    self.assertTrue(np.array_equal(np.asarray(out)[..., 0], np.asarray(out)[..., 2]))
                    self.assertMatchesReference(gray_of(out), reference_apply(image, mask))

    def test_matches_reference_on_frames_smaller_than_the_kernel_radius(self):
        static = np.zeros((70, 90), dtype=bool)
        static[50:60, 10:30] = True
        for size, mask in (((90, 70), None), ((90, 70), static), ((150, 130), None), ((400, 100), None)):
            with self.subTest(size=size, static=mask is not None):
                image = textured_frame(5, size=size)
                self.assertMatchesReference(gray_of(apply(image, mask)), reference_apply(image, mask))

    def test_batching_and_mixed_sizes_do_not_change_results(self):
        images = [textured_frame(seed) for seed in range(5)]
        images.insert(2, textured_frame(9, size=(110, 120)))
        images.insert(4, textured_frame(10, size=(300, 260)))
        alone = [gray_of(apply(image, None)) for image in images]
        for chunk_size in (1, 2, 16):
            with self.subTest(chunk_size=chunk_size):
                batched = apply_batch(images, None, chunk_size=chunk_size)
                self.assertEqual([image.size for image in batched], [image.size for image in images])
                for single, together in zip(alone, batched):
                    self.assertMatchesReference(gray_of(together), single)

    def assertDeviceMatchesReference(self, device):
        images = [textured_frame(seed, size=(300, 260)) for seed in range(3)]
        images.append(textured_frame(3, size=(90, 70)))
        for image, out in zip(images, apply_batch(images, None, device=device)):
            self.assertMatchesReference(gray_of(out), reference_apply(image, None))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_scipy_reference(self):
        self.assertDeviceMatchesReference("cuda")
        self.assertTrue(torch.backends.cudnn.allow_tf32)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_matches_scipy_reference(self):
        self.assertDeviceMatchesReference("mps")


if __name__ == "__main__":
    unittest.main()

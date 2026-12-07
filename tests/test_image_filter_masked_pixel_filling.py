"""Invented-frame checks for the notebook 05 masked-pixel filling filter."""

import unittest

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from guidewire.data.image_filters.masked_pixel_filling import SIGMA, apply, apply_batch
from guidewire.data.wire_localization import (
    CURSOR, EDGE_MARGIN, _effective_margin, clean_frame, gray_array, ignore_mask,
)


def reference_ignore(image, static_mask):
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    return ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)


def reference_apply(image, static_mask):
    """The notebook's scipy.ndimage version, kept as the oracle for the batched port."""
    gray = gray_array(image)
    clean = clean_frame(gray, reference_ignore(image, static_mask), sigma=SIGMA)
    return np.clip(np.rint(clean * 255.0), 0, 255).astype(np.uint8)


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


class MaskedPixelFillingTests(unittest.TestCase):
    def assertMatchesReference(self, actual, expected, ignore=None):
        difference = np.abs(actual.astype(int) - expected.astype(int))
        # Float32 rounding can move a value across a half-level; nothing more.
        self.assertLessEqual(int(difference.max()), 1)
        self.assertLess(float((difference > 0).mean()), 0.002)
        if ignore is not None:
            self.assertTrue(np.array_equal(actual[~ignore], expected[~ignore]))

    def assertMatchesScipy(self, image, static_mask, out):
        self.assertMatchesReference(gray_of(out), reference_apply(image, static_mask),
                                    reference_ignore(image, static_mask))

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

    def test_matches_scipy_reference(self):
        static = np.zeros((130, 150), dtype=bool)
        static[90:110, 20:60] = True
        for seed in range(3):
            for mask in (None, static):
                with self.subTest(seed=seed, static=mask is not None):
                    image = textured_frame(seed)
                    self.assertMatchesScipy(image, mask, apply(image, mask))

    def test_matches_reference_when_refill_needs_the_widest_kernel(self):
        # Almost everything is masked, so refilling widens past the frame size.
        image = textured_frame(7)
        static = np.ones((130, 150), dtype=bool)
        static[60:64, 70:74] = False
        self.assertMatchesScipy(image, static, apply(image, static))

    def test_batching_and_mixed_sizes_do_not_change_results(self):
        images = [textured_frame(seed) for seed in range(5)]
        images.insert(2, textured_frame(9, size=(110, 120)))
        alone = [gray_of(apply(image, None)) for image in images]
        for chunk_size in (1, 2, 16):
            with self.subTest(chunk_size=chunk_size):
                batched = apply_batch(images, None, chunk_size=chunk_size)
                self.assertEqual([image.size for image in batched], [image.size for image in images])
                for image, single, together in zip(images, alone, batched):
                    self.assertMatchesReference(gray_of(together), single, reference_ignore(image, None))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_scipy_reference(self):
        images = [textured_frame(seed) for seed in range(3)]
        for image, out in zip(images, apply_batch(images, None, device="cuda")):
            self.assertMatchesScipy(image, None, out)
        self.assertTrue(torch.backends.cudnn.allow_tf32)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_matches_scipy_reference(self):
        images = [textured_frame(seed) for seed in range(3)]
        for image, out in zip(images, apply_batch(images, None, device="mps")):
            self.assertMatchesScipy(image, None, out)


if __name__ == "__main__":
    unittest.main()

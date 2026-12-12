"""Invented images only; no real data or pretrained weights are needed."""

import unittest

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from guidewire.data.image_filters import wire_enhancement
from guidewire.data.image_filters.torch_ops import masked_quantile
from guidewire.data.image_filters.wire_enhancement import BLUR, TOP_QUANTILE, WINDOW
from guidewire.data.wire_localization import (
    CURSOR, EDGE_MARGIN, _effective_margin, clean_frame, gray_array, ignore_mask, wire_response,
)


def reference_apply(image, static_mask):
    """The notebook's scipy.ndimage version, kept as the oracle for the batched port."""
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    ignore = ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)
    clean = clean_frame(gray, ignore)
    response = wire_response(clean, ignore, window=WINDOW, blur=BLUR)
    values = response[~ignore]
    top = float(np.quantile(values, TOP_QUANTILE)) if values.size else 0.0
    scaled = np.clip(response / max(top, 1e-6), 0.0, 1.0)
    return np.clip(np.rint(scaled * 255.0), 0, 255).astype(np.uint8)


def thin_line_frame(width=160, height=120):
    """Bright frame with a 3 px dark horizontal line and a mild vertical gradient."""
    rows = np.linspace(190.0, 210.0, height, dtype=np.float32)[:, None]
    gray = np.repeat(rows, width, axis=1)
    gray[59:62, 30:130] = 90.0
    return Image.fromarray(gray.astype(np.uint8), mode="L").convert("RGB")


def textured_frame(seed, size=(150, 130)):
    """Noisy smooth background with thin dark lines and a light cursor blob."""
    rng = np.random.default_rng(seed)
    width, height = size
    background = ndimage.gaussian_filter(rng.normal(150, 40, (height, width)), 6)
    yy, xx = np.mgrid[:height, :width]
    for _ in range(4):
        angle, offset, radius = rng.uniform(0, np.pi), rng.uniform(-40, 40), rng.uniform(0.8, 1.6)
        distance = np.abs((xx - width / 2) * np.sin(angle) - (yy - height / 2) * np.cos(angle) - offset)
        background -= 60 * np.exp(-(distance / radius) ** 2)
    pixels = np.clip(background + rng.normal(0, 3, background.shape), 0, 255).astype(np.uint8)
    pixels[40:46, 70:75] = 250
    return Image.fromarray(pixels).convert("RGB")


def gray_of(image):
    return np.asarray(image)[..., 0]


class WireEnhancementTests(unittest.TestCase):
    def test_upper_quantiles_with_different_valid_pixel_counts(self):
        rng = np.random.default_rng(12)
        values = rng.random((4, 1, 16, 32)).astype(np.float32)
        valid = rng.random(values.shape) > 0.25
        valid[0] = False
        valid[1] = False
        valid[1, 0, 0, 0] = True
        values[~valid] = 2.0
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            for quantile in (0.5, 0.99, 0.999, 1.0):
                with self.subTest(device=device, quantile=quantile):
                    expected = [
                        float(np.quantile(frame[mask], quantile)) if mask.any() else 0.0
                        for frame, mask in zip(values, valid)
                    ]
                    actual = masked_quantile(
                        torch.from_numpy(values).to(device),
                        torch.from_numpy(valid).to(device),
                        quantile,
                    )
                    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=0)


    def assertMatchesReference(self, actual, expected):
        difference = np.abs(actual.astype(int) - expected.astype(int))
        # Float32 rounding can move a value across a half-level; nothing more.
        self.assertLessEqual(int(difference.max()), 1)
        self.assertLess(float((difference > 0).mean()), 0.002)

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

    def test_matches_scipy_reference(self):
        static = np.zeros((130, 150), dtype=bool)
        static[90:110, 20:60] = True
        for seed in range(3):
            for mask in (None, static):
                with self.subTest(seed=seed, static=mask is not None):
                    image = textured_frame(seed)
                    self.assertMatchesReference(gray_of(wire_enhancement.apply(image, mask)),
                                                reference_apply(image, mask))

    def test_flat_frame_is_all_zero_like_the_reference(self):
        # No response anywhere: the 99.9th percentile is 0 and the 1e-6 floor applies.
        # Black, so the refill and blur are exact and no rounding noise gets amplified.
        image = Image.fromarray(np.zeros((120, 140), dtype=np.uint8)).convert("RGB")
        out = gray_of(wire_enhancement.apply(image, None))
        self.assertEqual(int(out.max()), 0)
        self.assertTrue(np.array_equal(out, reference_apply(image, None)))

    def test_batching_and_mixed_sizes_do_not_change_results(self):
        images = [textured_frame(seed) for seed in range(5)]
        images.insert(2, textured_frame(9, size=(110, 120)))
        alone = [gray_of(wire_enhancement.apply(image, None)) for image in images]
        for chunk_size in (1, 2, 16):
            with self.subTest(chunk_size=chunk_size):
                batched = wire_enhancement.apply_batch(images, None, chunk_size=chunk_size)
                self.assertEqual([image.size for image in batched], [image.size for image in images])
                for single, together in zip(alone, batched):
                    self.assertMatchesReference(gray_of(together), single)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_scipy_reference(self):
        images = [textured_frame(seed) for seed in range(3)]
        for image, out in zip(images, wire_enhancement.apply_batch(images, None, device="cuda")):
            self.assertMatchesReference(gray_of(out), reference_apply(image, None))
        self.assertTrue(torch.backends.cudnn.allow_tf32)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_matches_scipy_reference(self):
        images = [textured_frame(seed) for seed in range(3)]
        for image, out in zip(images, wire_enhancement.apply_batch(images, None, device="mps")):
            self.assertMatchesReference(gray_of(out), reference_apply(image, None))


if __name__ == "__main__":
    unittest.main()

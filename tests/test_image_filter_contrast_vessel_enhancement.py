"""Invented-frame checks for the local-contrast vessel enhancement filter."""

import unittest

import numpy as np
from PIL import Image
import torch

from guidewire.data.image_filters.contrast_vessel_enhancement import apply, apply_batch
from guidewire.data.image_filters.torch_ops import exact_float32, smooth_fill
from guidewire.data.image_filters.vessel_enhancement import contrast_vesselness
from guidewire.data.preprocessing import DINOv2Preprocessor, IMAGE_FILTERS
from guidewire.data.wire_localization import (
    CURSOR, EDGE_MARGIN, _effective_margin, gray_array, ignore_mask,
)


def tube_frame():
    """Bright 200 frame with a dark tube (12 px) running across it."""
    pixels = np.full((120, 140), 200, dtype=np.uint8)
    pixels[54:66, 25:115] = 80
    return Image.fromarray(pixels).convert("RGB")


def reference_apply(image, static_mask):
    """Direct per-frame call of ``contrast_vesselness``, as the review script makes it."""
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    ignore = ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)
    with torch.inference_mode(), exact_float32():
        gray_t = torch.from_numpy(gray)[None, None]
        ignore_t = torch.from_numpy(ignore)[None, None]
        response = contrast_vesselness(smooth_fill(gray_t, ignore_t), ignore_t)[0, 0].numpy()
    return np.clip(np.rint(response * 255.0), 0, 255).astype(np.uint8)


class ContrastVesselEnhancementTests(unittest.TestCase):
    def test_returns_gray_rgb_of_the_same_size(self):
        image = tube_frame()
        out = apply(image, None)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, image.size)
        channels = np.asarray(out)
        self.assertTrue(np.array_equal(channels[..., 0], channels[..., 1]))
        self.assertTrue(np.array_equal(channels[..., 0], channels[..., 2]))

    def test_dark_tube_is_brighter_than_background(self):
        gray = np.asarray(apply(tube_frame(), None))[..., 0].astype(float)
        self.assertGreater(gray[57:63, 50:90].mean(), gray[20:40, 30:110].mean() + 20)
        self.assertEqual(int(gray[:15].max()), 0)

    def test_matches_per_frame_contrast_vesselness(self):
        image = tube_frame()
        actual = np.asarray(apply(image, None))[..., 0].astype(int)
        expected = reference_apply(image, None).astype(int)
        self.assertLessEqual(int(np.abs(actual - expected).max()), 1)

    def test_batch_equals_single_frames(self):
        images = [tube_frame(), Image.fromarray(np.full((120, 140), 150, dtype=np.uint8)).convert("RGB")]
        batch = apply_batch(images, None)
        for image, out in zip(images, batch):
            self.assertTrue(np.array_equal(np.asarray(out), np.asarray(apply(image, None))))

    def test_registered_and_exclusive_with_frangi(self):
        self.assertIn("contrast_vessel_enhancement", IMAGE_FILTERS)
        DINOv2Preprocessor(image_filters=("contrast_vessel_enhancement",))
        with self.assertRaises(ValueError):
            DINOv2Preprocessor(image_filters=("vessel_enhancement", "contrast_vessel_enhancement"))


if __name__ == "__main__":
    unittest.main()

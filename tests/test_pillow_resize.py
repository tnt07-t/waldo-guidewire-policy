"""Invented-pixel checks that the tensor bicubic resize equals Pillow's, bit for bit."""

import unittest

import numpy as np
from PIL import Image
import torch

from guidewire.data.pillow_resize import resize_bicubic


# (source width, source height) -> (target width, target height): the wire crop and
# full-frame preparations, strong reductions, enlargements, and one-axis changes.
SIZES = (
    ((512, 512), (518, 518)),
    ((1065, 1050), (518, 511)),
    ((1065, 1050), (224, 221)),
    ((80, 80), (56, 56)),
    ((120, 100), (56, 47)),
    ((300, 200), (100, 67)),
    ((37, 53), (518, 518)),
    ((8, 8), (518, 518)),
    ((64, 48), (64, 20)),
    ((64, 48), (30, 48)),
    ((64, 48), (64, 48)),
    ((3, 5), (2, 1)),
    ((1, 1), (7, 4)),
    ((700, 9), (14, 300)),
)


def invented_pixels(seed, width, height, channels):
    """Noise, a smooth ramp and hard black/white edges, which exercise the 8-bit clipping."""
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (height, width, channels), dtype=np.uint8)
    pixels[: height // 3] = np.linspace(0, 255, width, dtype=np.uint8)[None, :, None]
    checker = (np.add.outer(np.arange(height), np.arange(width)) // 2) % 2 * 255
    pixels[2 * height // 3:] = checker[2 * height // 3:, :, None]
    return pixels


def pillow_resize(pixels, size_wh):
    image = Image.fromarray(pixels[..., 0] if pixels.shape[-1] == 1 else pixels)
    resized = np.asarray(image.resize(size_wh, resample=Image.Resampling.BICUBIC))
    return resized[..., None] if pixels.shape[-1] == 1 else resized


class PillowResizeTests(unittest.TestCase):
    def assertMatchesPillow(self, device):
        for seed, (source, target) in enumerate(SIZES):
            for channels in (1, 3):
                with self.subTest(source=source, target=target, channels=channels, device=device):
                    pixels = invented_pixels(seed, *source, channels)
                    expected = pillow_resize(pixels, target)
                    tensor = torch.from_numpy(pixels).permute(2, 0, 1).to(device)
                    actual = resize_bicubic(tensor, target)
                    self.assertEqual(actual.dtype, torch.uint8)
                    self.assertEqual(actual.device.type, torch.device(device).type)
                    self.assertTrue(np.array_equal(actual.permute(1, 2, 0).cpu().numpy(), expected))

    def test_matches_pillow_on_cpu(self):
        self.assertMatchesPillow("cpu")

    def test_batches_resize_each_image_independently(self):
        batch = torch.from_numpy(np.stack([invented_pixels(seed, 90, 70, 3) for seed in range(4)]))
        batch = batch.permute(0, 3, 1, 2)
        together = resize_bicubic(batch, (56, 44))
        self.assertEqual(together.shape, (4, 3, 44, 56))
        for image, resized in zip(batch, together):
            self.assertTrue(torch.equal(resize_bicubic(image, (56, 44)), resized))

    def test_rejects_other_inputs(self):
        pixels = torch.zeros(3, 8, 8, dtype=torch.uint8)
        for bad in (pixels.float(), torch.zeros(8, dtype=torch.uint8), torch.zeros(3, 0, 8, dtype=torch.uint8)):
            with self.assertRaises(ValueError):
                resize_bicubic(bad, (4, 4))
        for size in ((0, 4), (4, 4.0), (-1, 4)):
            with self.assertRaises(ValueError):
                resize_bicubic(pixels, size)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_matches_pillow_on_cuda(self):
        self.assertMatchesPillow("cuda")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_matches_pillow_on_mps(self):
        self.assertMatchesPillow("mps")


if __name__ == "__main__":
    unittest.main()

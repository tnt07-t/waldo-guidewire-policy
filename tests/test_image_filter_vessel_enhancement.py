"""Invented-frame checks for the notebook 09 vessel enhancement filter."""

import unittest

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from guidewire.data.image_filters.torch_ops import exact_float32
from guidewire.data.image_filters.vessel_enhancement import (
    BETA, C_QUANTILE, VESSEL_SIGMAS, apply, apply_batch, cleaned_vesselness, contrast_vesselness, frangi_c,
    quantile_c, vessel_kernels,
)
from guidewire.data.wire_localization import (
    CURSOR, EDGE_MARGIN, _effective_margin, clean_frame, gray_array, ignore_mask,
)


def reference_apply(image, static_mask):
    """The notebook's scipy.ndimage version, kept as the oracle for the batched port."""
    gray = gray_array(image)
    margin = _effective_margin(gray.shape, EDGE_MARGIN)
    ignore = ignore_mask(gray, static=static_mask, margin=margin, cursor=CURSOR)
    clean = clean_frame(gray, ignore)
    eigenvalues = []
    for sigma in VESSEL_SIGMAS:
        scale = sigma * sigma
        hyy = ndimage.gaussian_filter(clean, sigma, order=(2, 0), mode="nearest") * scale
        hxx = ndimage.gaussian_filter(clean, sigma, order=(0, 2), mode="nearest") * scale
        hxy = ndimage.gaussian_filter(clean, sigma, order=(1, 1), mode="nearest") * scale
        half_trace = (hxx + hyy) / 2
        root = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
        first, second = half_trace + root, half_trace - root
        swap = np.abs(first) < np.abs(second)
        eigenvalues.append((np.where(swap, first, second), np.where(swap, second, first)))
    norm = np.max([np.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues], axis=0)
    values = norm[~ignore]
    c = 0.5 * float(np.quantile(values, C_QUANTILE)) if values.size else 0.0
    response = np.zeros(gray.shape, dtype=np.float32)
    if c > 0:
        for l1, l2 in eigenvalues:
            safe = np.where(l2 == 0, 1e-12, l2)
            value = (np.exp(-(l1 / safe) ** 2 / (2 * BETA * BETA))
                     * (1 - np.exp(-(l1 * l1 + l2 * l2) / (2 * c * c))))
            response = np.maximum(response, np.where(l2 > 0, value, 0.0).astype(np.float32))
    response = np.where(ignore, 0.0, response)
    return np.clip(np.rint(response * 255.0), 0, 255).astype(np.uint8)


def synthetic_frame():
    """Bright 200 frame with a wide dark tube (12 px) running across it."""
    pixels = np.full((120, 140), 200, dtype=np.uint8)
    pixels[54:66, 25:115] = 80
    return Image.fromarray(pixels).convert("RGB")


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


class VesselEnhancementTests(unittest.TestCase):
    def assertMatchesReference(self, actual, expected):
        difference = np.abs(actual.astype(int) - expected.astype(int))
        # Float32 rounding can move a value across a half-level; nothing more.
        self.assertLessEqual(int(difference.max()), 1)
        self.assertLess(float((difference > 0).mean()), 0.002)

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

    def test_matches_scipy_reference(self):
        static = np.zeros((130, 150), dtype=bool)
        static[90:110, 20:60] = True
        for seed in range(3):
            for mask in (None, static):
                with self.subTest(seed=seed, static=mask is not None):
                    image = textured_frame(seed)
                    self.assertMatchesReference(gray_of(apply(image, mask)), reference_apply(image, mask))

    def test_matches_reference_when_refill_needs_the_widest_kernel(self):
        # Almost everything is masked, so refilling widens past the frame size.
        image = textured_frame(7)
        static = np.ones((130, 150), dtype=bool)
        static[60:64, 70:74] = False
        self.assertMatchesReference(gray_of(apply(image, static)), reference_apply(image, static))

    def test_batching_and_mixed_sizes_do_not_change_results(self):
        images = [textured_frame(seed) for seed in range(5)]
        images.insert(2, textured_frame(9, size=(110, 120)))
        alone = [gray_of(apply(image, None)) for image in images]
        for chunk_size in (1, 2, 16):
            with self.subTest(chunk_size=chunk_size):
                batched = apply_batch(images, None, chunk_size=chunk_size)
                self.assertEqual([image.size for image in batched], [image.size for image in images])
                for single, together in zip(alone, batched):
                    self.assertMatchesReference(gray_of(together), single)

    def test_quantile_c_is_half_the_quantile_of_each_frame(self):
        generator = torch.Generator().manual_seed(0)
        for trial in range(60):
            frames, height, width = (int(torch.randint(1, 40, (), generator=generator)) for _ in range(3))
            frames = min(frames, 4)
            eigenvalues = [tuple(torch.randn(frames, 1, height, width, generator=generator) for _ in range(2))
                           for _ in range(2)]
            if trial % 5 == 0:
                # Equal values, so both interpolated order statistics often coincide.
                eigenvalues = [(l1.round(), l2.round()) for l1, l2 in eigenvalues]
            valid = torch.rand(frames, 1, height, width, generator=generator) < 0.8
            if trial % 7 == 0:
                valid[0] = False
            norm = torch.stack([torch.sqrt(l1 * l1 + l2 * l2) for l1, l2 in eigenvalues]).amax(0)
            for quantile in (C_QUANTILE, 0.99, 1.0, 0.5):
                expected = torch.zeros(frames, 1, 1, 1)
                for index in range(frames):
                    values = norm[index][valid[index]]
                    if values.numel():
                        expected[index] = 0.5 * torch.quantile(values.double(), quantile).float()
                with self.subTest(trial=trial, quantile=quantile):
                    self.assertTrue(torch.equal(quantile_c(eigenvalues, valid, quantile), expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_scipy_reference(self):
        images = [textured_frame(seed) for seed in range(3)]
        for image, out in zip(images, apply_batch(images, None, device="cuda")):
            self.assertMatchesReference(gray_of(out), reference_apply(image, None))
        self.assertTrue(torch.backends.cudnn.allow_tf32)


def reference_c(norm, valid, quantile):
    """quantile_c's per-frame torch.quantile on a precomputed norm."""
    c = torch.zeros(len(norm), 1, 1, 1, dtype=torch.float32)
    for index in range(len(norm)):
        values = norm[index][valid[index]]
        if values.numel():
            c[index] = 0.5 * torch.quantile(values.double(), quantile).float()
    return c


def frame_stack(device="cpu"):
    """Textured frames, one flat frame (c = 0) and an edge plus overlay ignore mask."""
    grays = [gray_of(textured_frame(seed)) for seed in range(3)] + [np.full((130, 150), 90, np.uint8)]
    gray = torch.from_numpy(np.stack(grays)[:, None]).float().div(255).to(device)
    ignore = torch.zeros_like(gray, dtype=torch.bool)
    ignore[..., :6, :] = ignore[..., -6:, :] = ignore[..., :, :6] = ignore[..., :, -6:] = True
    ignore[1:3, :, 90:110, 20:60] = True
    return gray, ignore


class FrangiImplementationTests(unittest.TestCase):
    def norms(self):
        rng = np.random.default_rng(4)
        norm = torch.from_numpy(rng.integers(0, 40, (7, 997)).astype(np.float32) / 7)
        valid = torch.from_numpy(rng.random((7, 997)) > 0.2)
        norm[1, :500] = 0.25  # Many ties around the ranks.
        norm[2, 10] = torch.nan  # A valid NaN.
        valid[2, 10] = True
        norm[3, 20] = torch.nan  # A masked NaN does not count.
        valid[3, 20] = False
        valid[4] = False  # Nothing valid.
        valid[5] = False
        valid[5, 3] = True  # One valid value.
        norm[6, :5] = torch.inf
        return norm.view(7, 1, 1, 997), valid.view(7, 1, 1, 997)

    def test_selections_match_torch_quantile(self):
        norm, valid = self.norms()
        for quantile in (C_QUANTILE, 0.5, 0.0, 1.0):
            expected = reference_c(norm, valid, quantile)
            for method in ("topk", "radix"):
                with self.subTest(quantile=quantile, method=method):
                    actual = frangi_c(norm, valid, quantile, method=method)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_eager_matches_reference_bit_for_bit(self):
        gray, ignore = frame_stack()
        expected = cleaned_vesselness(gray, ignore, impl="reference")
        self.assertTrue(torch.equal(cleaned_vesselness(gray, ignore, impl="eager"), expected))
        self.assertTrue(torch.equal(cleaned_vesselness(gray, ignore), expected))

    def test_triton_needs_cuda(self):
        gray, ignore = frame_stack()
        with self.assertRaises(ValueError):
            cleaned_vesselness(gray, ignore, impl="fused")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_selections_match_torch_quantile(self):
        norm, valid = self.norms()
        expected = reference_c(norm, valid, C_QUANTILE)
        for method in ("topk", "radix"):
            with self.subTest(method=method):
                actual = frangi_c(norm.cuda(), valid.cuda(), method=method).cpu()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    @unittest.skipUnless(torch.cuda.is_available() and vessel_kernels is not None, "CUDA Triton unavailable")
    def test_cuda_fused_implementations_match_eager(self):
        gray, ignore = frame_stack("cuda")
        with torch.inference_mode(), exact_float32():
            expected = cleaned_vesselness(gray, ignore, impl="reference")
            self.assertTrue(torch.equal(cleaned_vesselness(gray, ignore, impl="eager"), expected))
            for impl in ("elementwise", "fused"):
                with self.subTest(impl=impl):
                    self.assertTrue(torch.equal(cleaned_vesselness(gray, ignore, impl=impl), expected))
            # Only the H pass accumulates in a different order.
            torch.testing.assert_close(cleaned_vesselness(gray, ignore, impl="fast"), expected,
                                       rtol=0, atol=1e-5)
class ContrastVesselnessTests(unittest.TestCase):
    """Invented frames for the local-contrast variant; there is no notebook reference."""

    @staticmethod
    def respond(gray):
        clean = torch.from_numpy(gray.astype(np.float32))[None, None]
        ignore = torch.zeros_like(clean, dtype=torch.bool)
        with torch.inference_mode():
            return (cleaned_vesselness(clean, ignore)[0, 0].numpy(),
                    contrast_vesselness(clean, ignore)[0, 0].numpy())

    def test_faint_vessel_in_bright_region_survives_a_dark_catheter(self):
        rng = np.random.default_rng(0)
        gray = np.tile(np.linspace(0.3, 0.9, 240, dtype=np.float32), (240, 1))
        gray[:, 36:44] = 0.08
        gray[136:144, 140:230] *= 0.95
        gray *= 1 + rng.normal(0, 0.01, gray.shape).astype(np.float32)
        frangi, contrast = self.respond(gray)
        faint = np.s_[138:142, 160:210]
        self.assertGreater(contrast[faint].mean(), 0.20)
        self.assertGreater(contrast[faint].mean(), 2 * frangi[faint].mean())
        self.assertGreater(contrast[100:180, 38:42].mean(), 0.5)

    def test_step_edge_is_damped_relative_to_an_equal_line(self):
        rng = np.random.default_rng(1)
        gray = np.full((200, 260), 0.6, dtype=np.float32)
        gray[:, 180:] = 0.5
        gray[:, 60:68] = 0.5
        gray *= 1 + rng.normal(0, 0.01, gray.shape).astype(np.float32)
        _, contrast = self.respond(gray)
        rows = np.s_[40:160]
        self.assertLess(contrast[rows, 168:192].max(axis=1).mean(),
                        0.5 * contrast[rows, 56:72].max(axis=1).mean())


if __name__ == "__main__":
    unittest.main()

"""The pending-pixel fill and cached scan against SciPy and the original code, on invented frames."""

from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from guidewire.data import wire_localization as wire
from guidewire.data.image_filters import torch_ops
from guidewire.pipeline import _filters


def frames(count=3, shape=(61, 77), seed=0):
    """Random float32 frames with edge strips, a deep corner block and a small blob; the last is
    masked except for a 3 x 3 hole, so its fill needs the widest kernel."""
    rng = np.random.default_rng(seed)
    gray = rng.random((count, *shape), dtype=np.float32)
    mask = np.zeros((count, *shape), dtype=bool)
    mask[:, :4] = mask[:, -4:] = True
    mask[:, :, :4] = mask[:, :, -4:] = True
    mask[:, 40:, 50:] = True
    for i in range(count):
        top, left = rng.integers(10, 30, 2)
        mask[i, top:top + 4, left:left + 3] = True
    mask[-1] = True
    mask[-1, 20:23, 30:33] = False
    return gray, mask


def tensors(gray, mask, device="cpu"):
    return torch.from_numpy(gray)[:, None].to(device), torch.from_numpy(mask)[:, None].to(device)


def scan_original(image, static):
    levels = np.asarray(image.convert("L"))
    ignore = wire.edge_mask(levels.shape, wire._effective_margin(levels.shape))
    if static is not None:
        ignore |= static
    level = int(np.flatnonzero(np.arange(256, dtype=np.float32) / 255 >= wire.CURSOR["level"])[0])
    box = wire._bounds((levels >= level) & ~ignore, wire.CURSOR["grow"])
    if box is not None:
        ignore[box] |= wire.cursor_mask(levels[box], exclude=ignore[box], **{**wire.CURSOR, "level": level})
    return levels, ignore


def cursor_image(seed=9, shape=(185, 211)):
    rng = np.random.default_rng(seed)
    levels = rng.integers(0, 225, shape, dtype=np.uint8)
    levels[90:96, 75:80] = 255
    levels[30:34, 150:200] = 250
    return Image.fromarray(levels)


class ExactFillTests(unittest.TestCase):
    def test_matches_scipy_bit_for_bit(self):
        gray, mask = frames()
        out = torch_ops.smooth_fill(*tensors(gray, mask), impl="exact")
        for i in range(len(gray)):
            np.testing.assert_array_equal(out[i, 0].numpy(), wire.smooth_fill(gray[i], mask[i]))

    def test_frames_do_not_depend_on_the_batch(self):
        gray, mask = tensors(*frames(4, seed=1))
        together = torch_ops.smooth_fill(gray, mask, impl="exact")
        self.assertTrue(torch.equal(together[1:], torch_ops.smooth_fill(gray[1:], mask[1:], impl="exact")))
        self.assertTrue(torch.equal(together[2:3], torch_ops.smooth_fill(gray[2:3], mask[2:3], impl="exact")))

    def test_convolution_agrees_to_rounding(self):
        gray, mask = tensors(*frames(seed=2))
        exact = torch_ops.smooth_fill(gray, mask, impl="exact")
        conv = torch_ops.smooth_fill(gray, mask, impl="conv")
        self.assertTrue(torch.equal(exact[~mask], gray[~mask]))
        torch.testing.assert_close(exact, conv, rtol=0, atol=1e-6)

    def test_backend_choice(self):
        gray, mask = tensors(*frames(2, seed=3))
        self.assertEqual(torch_ops.fill_impl("cpu"), "conv")
        self.assertEqual(torch_ops.fill_impl("cpu", "exact"), "exact")
        with self.assertRaises(ValueError):
            torch_ops.fill_impl("cpu", "fft")
        self.assertTrue(torch.equal(torch_ops.smooth_fill(gray, mask),
                                    torch_ops.smooth_fill(gray, mask, impl="conv")))
        with mock.patch.object(torch_ops, "FILL_IMPL", "exact"):
            self.assertTrue(torch.equal(_filters.refill(gray, mask),
                                        torch_ops.smooth_fill(gray, mask, impl="exact")))
        with self.assertRaisesRegex(ValueError, "nothing outside"):
            torch_ops.smooth_fill(gray, torch.ones_like(mask), impl="exact")

    def test_row_reach(self):
        rng = np.random.default_rng(4)
        todo = rng.random((2, 9, 23)) < 0.05
        for radius in (0, 1, 3, 30):
            expected = np.zeros_like(todo)
            for frame, row, col in zip(*np.nonzero(todo)):
                expected[frame, row, max(col - radius, 0):col + radius + 1] = True
            np.testing.assert_array_equal(torch_ops._row_reach(torch.from_numpy(todo), radius).numpy(), expected)


class CleanupTests(unittest.TestCase):
    def test_scan_matches_original_and_returns_fresh_masks(self):
        static = np.zeros((185, 211), dtype=bool)
        static[30:40, 140:205] = True
        for image in (cursor_image(), cursor_image().convert("RGB"), cursor_image(3)):
            for mask in (None, static):
                levels, ignore = _filters.scan(image, mask)
                expected_levels, expected_ignore = scan_original(image, mask)
                np.testing.assert_array_equal(levels, expected_levels)
                np.testing.assert_array_equal(ignore, expected_ignore)
                ignore[:] = True
                np.testing.assert_array_equal(_filters.scan(image, mask)[1], expected_ignore)
        with self.assertRaisesRegex(ValueError, "Static mask size"):
            _filters.scan(cursor_image(), static[1:])

    def test_route_fill_matches_scipy_route(self):
        image = cursor_image()
        with ThreadPoolExecutor(2) as pool:
            clean, mask = _filters.route_frame(image, pool)
        levels, _ = _filters.scan(image, _filters._fixed(image.size))
        np.testing.assert_array_equal(_filters.route_fill(levels, mask, "cpu"), clean)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_cpu_and_scipy(self):
        gray, mask = frames(seed=5)
        cuda = torch_ops.smooth_fill(*tensors(gray, mask, "cuda"))
        self.assertEqual(torch_ops.fill_impl("cuda"), "exact" if torch_ops.triton is not None else "conv")
        if torch_ops.triton is not None:
            self.assertFalse(torch_ops._TRITON_FAILED)
            self.assertTrue(torch.equal(cuda.cpu(), torch_ops.smooth_fill(*tensors(gray, mask), impl="exact")))
            for i in range(len(gray)):
                np.testing.assert_array_equal(cuda[i, 0].cpu().numpy(), wire.smooth_fill(gray[i], mask[i]))
        with ThreadPoolExecutor(2) as pool:
            for image in (cursor_image(), cursor_image(3).resize(wire.NATIVE_SIZE)):
                expected, expected_mask = _filters.route_frame(image, pool)
                clean, route_mask = _filters.route_frame(image, pool, "cuda")
                np.testing.assert_array_equal(route_mask, expected_mask)
                np.testing.assert_array_equal(clean, expected)

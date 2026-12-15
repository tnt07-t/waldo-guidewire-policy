"""Invented-mask checks for the windows the batched refill blurs."""

import unittest

import numpy as np
import torch

from guidewire.data.image_filters import torch_ops
from guidewire.data.image_filters.torch_ops import smooth_fill, todo_windows
from guidewire.data.wire_localization import smooth_fill as reference_smooth_fill


def overlay_mask(shape=(260, 300)):
    """A frame edge, two overlay boxes (one in a corner) and a cursor, like the ignore mask."""
    mask = np.zeros(shape, dtype=bool)
    mask[:15] = mask[-15:] = True
    mask[:, :15] = mask[:, -15:] = True
    mask[30:70, 200:262] = True
    mask[-70:, -120:] = True
    mask[120:129, 90:96] = True
    return mask


class FillWindowTests(unittest.TestCase):
    def test_windows_are_disjoint_trimmed_and_hold_every_pixel(self):
        rng = np.random.default_rng(0)
        for trial in range(200):
            shape = (int(rng.integers(1, 200)), int(rng.integers(1, 200)))
            todo = rng.random(shape) < rng.choice([0.0, 0.001, 0.01, 0.2, 1.0])
            if trial % 3 == 0:
                todo = np.zeros(shape, dtype=bool)
                todo[: shape[0] // 7] = todo[:, : shape[1] // 9] = True
            covered = np.zeros(shape, dtype=int)
            for top, bottom, left, right in todo_windows(todo, int(rng.integers(0, 100))):
                inside = todo[top:bottom, left:right]
                # Every side of a window touches a pixel.
                self.assertTrue(inside[0].any() and inside[-1].any() and inside[:, 0].any() and inside[:, -1].any())
                covered[top:bottom, left:right] += 1
            self.assertLessEqual(int(covered.max()), 1)
            self.assertTrue((covered[todo] == 1).all())

    def test_frame_edge_and_boxes_need_far_less_than_their_bounding_box(self):
        todo = overlay_mask((1050, 1065))
        for radius in (12, 24, 48):
            windows = todo_windows(todo, radius)
            area = sum((bottom - top) * (right - left) for top, bottom, left, right in windows)
            self.assertLess(area, 0.25 * todo.size)
        # A reach beyond the frame leaves one window, the bounding box.
        self.assertEqual(todo_windows(todo, 5000), [(0, 1050, 0, 1065)])
        self.assertEqual(todo_windows(np.zeros((40, 50), dtype=bool), 12), [])

    def assertFillMatchesReference(self, device):
        rng = np.random.default_rng(1)
        mask = overlay_mask()
        grays, masks = [], []
        # Three frames with their own cursors, so their windows differ.
        for index in range(3):
            grays.append(rng.random(mask.shape).astype(np.float32))
            moved = mask.copy()
            moved[150 + 20 * index:159 + 20 * index, 40:46] = True
            masks.append(moved)
        with torch.no_grad():
            filled = smooth_fill(torch.from_numpy(np.stack(grays))[:, None].to(device),
                                 torch.from_numpy(np.stack(masks))[:, None].to(device))[:, 0].cpu().numpy()
        for gray, moved, frame in zip(grays, masks, filled):
            self.assertTrue(np.array_equal(frame[~moved], gray[~moved]))
            # Float32 convolution rounding only.
            self.assertLess(float(np.abs(frame - reference_smooth_fill(gray, moved)).max()), 1e-5)

    def test_windowed_fill_matches_the_scipy_reference(self):
        self.assertFillMatchesReference("cpu")

    def test_windows_do_not_change_the_fill(self):
        rng = np.random.default_rng(2)
        mask = overlay_mask()
        gray = torch.from_numpy(rng.random((2, 1, *mask.shape)).astype(np.float32))
        masks = torch.from_numpy(np.stack([mask, mask]))[:, None]
        with torch.no_grad():
            windowed = smooth_fill(gray, masks)
            # One bounding box, as the refill ran before windows.
            original = torch_ops.todo_windows
            try:
                torch_ops.todo_windows = lambda todo, radius: original(todo, max(todo.shape))
                whole = smooth_fill(gray, masks)
            finally:
                torch_ops.todo_windows = original
        self.assertLess(float((windowed - whole).abs().max()), 1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_fill_matches_the_scipy_reference(self):
        self.assertFillMatchesReference("cuda")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_fill_matches_the_scipy_reference(self):
        self.assertFillMatchesReference("mps")


if __name__ == "__main__":
    unittest.main()

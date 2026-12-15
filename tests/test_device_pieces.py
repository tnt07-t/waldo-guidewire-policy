"""Device wire pieces against the numpy functions of ``wire_localization``."""

import unittest

import numpy as np
from scipy import ndimage
import torch

from guidewire.data import device_pieces
from guidewire.data.wire_localization import (
    RELATIVE_WIRE, _coded_pieces, _piece_pixels, batched_stages, code_crests, keep_recurring,
    strongest_piece, wire_crop_box, device_crop_box,
)
from test_wire_localization import cases, dark_line, frame_inputs


SHAPE = dict(width_range=RELATIVE_WIRE["width_range"], min_length=RELATIVE_WIRE["min_length"],
             min_elongation=RELATIVE_WIRE["min_elongation"])


def random_codes(rng, frames, size):
    """Threshold codes [frames, H, W] of thin lines of mixed widths, some with a blob too thick to measure."""
    codes = []
    for frame in range(frames):
        low = np.zeros(size, dtype=bool)
        for _ in range(int(rng.integers(1, 6))):
            start = (int(rng.integers(0, size[1])), int(rng.integers(0, size[0])))
            end = (int(rng.integers(0, size[1])), int(rng.integers(0, size[0])))
            low |= ndimage.maximum_filter(dark_line(size, start, end), size=int(rng.integers(1, 5)))
        if frame % 4 == 0:
            low[2:16, 3:20] = True
        codes.append(low.astype(np.uint8) + (low & (rng.random(size) < 0.2)))
    return np.stack(codes)


def scattered_masks(rng, frames, shape):
    return np.stack([ndimage.maximum_filter(rng.random(shape) < 0.01, size=(2, 5)) for _ in range(frames)])


class DevicePieceTests(unittest.TestCase):
    device = "cpu"

    def tensor(self, array):
        return torch.from_numpy(np.ascontiguousarray(array)).to(self.device)

    def test_labels_follow_scipy_numbering(self):
        rng = np.random.default_rng(0)
        masks = scattered_masks(rng, 4, (40, 50))
        masks[2] = False
        labels, offsets = device_pieces.label_frames(self.tensor(masks))
        for frame, mask in enumerate(masks):
            expected, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
            found = labels[frame].cpu().numpy()
            self.assertEqual(int(offsets[frame + 1] - offsets[frame]), count)
            np.testing.assert_array_equal(np.where(found > 0, found - int(offsets[frame]), 0), expected)

    def test_any_numbering_is_renumbered_in_raster_order(self):
        rng = np.random.default_rng(1)
        masks = scattered_masks(rng, 3, (30, 30))
        expected, offsets = device_pieces.label_frames(torch.from_numpy(masks))
        # Scramble the numbers, leave gaps, as CuPy may.
        pieces = int(offsets[-1])
        scramble = torch.cat((torch.zeros(1, dtype=torch.long), torch.randperm(pieces, generator=torch.Generator().manual_seed(2)) * 3 + 5))
        relabelled, new_offsets = device_pieces.raster_numbering(scramble[expected])
        torch.testing.assert_close(relabelled, expected)
        torch.testing.assert_close(new_offsets, offsets)

    def test_coded_pieces_match_the_host_shape_test(self):
        rng = np.random.default_rng(3)
        for trial in range(12):
            size = (int(rng.integers(8, 90)), int(rng.integers(8, 90)))
            codes = random_codes(rng, 4, size)
            crests = code_crests(torch.from_numpy(codes)[:, None])[:, 0].numpy()
            kept = device_pieces.coded_pieces(self.tensor(codes), self.tensor(crests), **SHAPE).cpu().numpy()
            for frame in range(len(codes)):
                with self.subTest(trial=trial, frame=frame):
                    np.testing.assert_array_equal(kept[frame], _coded_pieces(codes[frame], **SHAPE))

    def test_recurring_matches_keep_recurring(self):
        rng = np.random.default_rng(4)
        for shape in ((60, 80), (5, 40), (33, 7)):
            for radius, min_support in ((8, 1), (3, 2), (0, 1), (8, 0)):
                masks = np.concatenate((scattered_masks(rng, 5, shape), np.zeros((1, *shape), dtype=bool)))
                with self.subTest(shape=shape, radius=radius, min_support=min_support):
                    found, _labels, _offsets = device_pieces.recurring(self.tensor(masks), radius=radius,
                                                                       min_support=min_support)
                    expected = keep_recurring(list(masks), radius=radius, min_support=min_support)
                    np.testing.assert_array_equal(found.cpu().numpy(), np.stack(expected))

    def test_strongest_and_pixels_match_the_host(self):
        rng = np.random.default_rng(5)
        for trial in range(10):
            masks = scattered_masks(rng, 3, (40, 50))
            # Equal totals on odd trials: the first piece in raster order must win.
            response = np.where(trial % 2, 1.0, rng.random(masks.shape)).astype(np.float32) * np.ones(masks.shape, np.float32)
            labels, offsets = device_pieces.label_frames(self.tensor(masks))
            chosen = device_pieces.strongest(self.tensor(masks), self.tensor(response), labels, offsets).cpu().numpy()
            pixels = device_pieces.piece_pixels(self.tensor(masks), labels, offsets)
            for frame in range(len(masks)):
                with self.subTest(trial=trial, frame=frame):
                    expected = strongest_piece(masks[frame], response[frame])
                    np.testing.assert_array_equal(chosen[frame], np.zeros_like(masks[frame]) if expected is None
                                                  else expected)
                    for part, reference in zip(pixels[frame], _piece_pixels(masks[frame])):
                        np.testing.assert_array_equal(part, reference)

    def test_stages_and_crop_boxes_match_the_host(self):
        for name, history, static, crop in cases():
            grays, ignores = frame_inputs(history, static)
            expected = batched_stages(grays, ignores, faint=False)
            with self.subTest(case=name):
                found = batched_stages(grays, ignores, device=self.device, faint=False)
                for stage, reference in zip(found, expected):
                    for key in ("thin", "recurring"):
                        np.testing.assert_array_equal(stage[key], reference[key])
                    # The device stages also carry each mask's pixels; recurring pieces keep their thin numbers.
                    for key, parts in (("thin_pixels", 3), ("recurring_pixels", 2)):
                        if key in stage:
                            expected_parts = _piece_pixels(stage[key[:-len("_pixels")]])
                            for part, reference_part in list(zip(stage[key], expected_parts))[:parts]:
                                np.testing.assert_array_equal(part, reference_part)
                box = wire_crop_box([stage["thin"] for stage in expected], expected[-1]["response"], crop_size=crop)
                thin = self.tensor(np.stack([stage["thin"] for stage in expected]))
                self.assertEqual(device_crop_box(thin, self.tensor(expected[-1]["response"]), crop_size=crop), box)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class CudaDevicePieceTests(DevicePieceTests):
    device = "cuda"


if __name__ == "__main__":
    unittest.main()

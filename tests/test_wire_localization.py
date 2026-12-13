"""Invented-history checks for the batched notebook 08 wire localization."""

import unittest

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from guidewire.data.wire_localization import (
    CROP_SIZE, CURSOR, EDGE_MARGIN, _effective_margin, batched_stages, clamped_crop_box,
    clean_frame, gray_array, ignore_mask, keep_recurring, localize_wire_crop, piece_midpoint,
    recurring_pieces, relative_stages, select_wire,
)


DEPTHS = [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0]
MASKS = ("thin", "faint", "recurring")


def frame_inputs(history, static_mask, margin=EDGE_MARGIN):
    """Gray frames and their ignore masks, as ``localize_wire_crop`` builds them."""
    grays, ignores = [], []
    for image in history:
        gray = gray_array(image)
        eff_margin = _effective_margin(gray.shape, margin)
        ignores.append(ignore_mask(gray, static=static_mask, margin=eff_margin, cursor=CURSOR))
        grays.append(gray)
    return grays, ignores


def reference_stages(history, static_mask):
    """The scipy.ndimage stages, kept as the oracle for the batched port."""
    grays, ignores = frame_inputs(history, static_mask)
    cleans = [clean_frame(gray, ignore) for gray, ignore in zip(grays, ignores)]
    return relative_stages(cleans, ignores)


def reference_localize_wire_crop(history, depth_relative_mm, *, static_mask=None,
                                 crop_size=CROP_SIZE, margin=EDGE_MARGIN):
    """The original per-frame scipy.ndimage ``localize_wire_crop``."""
    cleans, ignores = [], []
    for image in history:
        gray = gray_array(image)
        eff_margin = _effective_margin(gray.shape, margin)
        ignore = ignore_mask(gray, static=static_mask, margin=eff_margin, cursor=CURSOR)
        cleans.append(clean_frame(gray, ignore))
        ignores.append(ignore)
    stages = relative_stages(cleans, ignores)
    chosen = select_wire(stages, depth_relative_mm)
    piece = chosen["seed"]
    height, width = cleans[-1].shape
    midpoint = piece_midpoint(piece) if piece.any() else None
    center = midpoint if midpoint is not None else (width // 2, height // 2)
    return clamped_crop_box(center, width, height, size=crop_size)


def dark_line(shape, start, end):
    """Boolean 3 px wide straight line from ``start`` to ``end`` (x, y)."""
    height, width = shape
    t = np.linspace(0, 1, 4 * max(shape))
    line = np.zeros(shape, dtype=bool)
    line[np.clip(np.rint(start[1] + (end[1] - start[1]) * t).astype(int), 0, height - 1),
         np.clip(np.rint(start[0] + (end[0] - start[0]) * t).astype(int), 0, width - 1)] = True
    return ndimage.maximum_filter(line, size=3)


def invented_history(seed, *, size=(200, 180), frames=6, wire=True, decoy=False):
    """Noisy smooth frames with a white border, a light cursor and a slowly advancing dark wire.

    ``decoy`` adds a second dark line to the newest frame only.
    """
    rng = np.random.default_rng(seed)
    width, height = size
    start = (int(rng.integers(40, width - 40)), int(rng.integers(30, 50)))
    end = (int(rng.integers(40, width - 40)), int(rng.integers(height - 90, height - 60)))
    history = []
    for index in range(frames):
        pixels = ndimage.gaussian_filter(rng.normal(0, 1, (height, width)), 10)
        pixels = 140 + 25 * pixels / pixels.std()
        if wire:
            pixels[dark_line(pixels.shape, start, (end[0] + index, end[1] + 2 * index))] -= 70
        if decoy and index == frames - 1:
            pixels[dark_line(pixels.shape, (30, height - 25), (width - 30, height - 25))] -= 90
        pixels += rng.normal(0, 2.5, pixels.shape)
        pixels[:9] = pixels[-9:] = 255
        pixels[:, :9] = pixels[:, -9:] = 255
        cy, cx = int(rng.integers(30, height - 40)), int(rng.integers(30, width - 40))
        pixels[cy:cy + 9, cx:cx + 6] = 252
        history.append(Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGB"))
    return history


def static_overlay(size=(200, 180)):
    width, height = size
    mask = np.zeros((height, width), dtype=bool)
    mask[20:34, width - 60:width - 25] = True
    mask[height - 40:, :50] = True
    return mask


def cases():
    """(name, history, static, crop_size) covering wires, overlays, no wire and a decoy."""
    out = []
    for seed in range(4):
        out.append(("wire %d" % seed, invented_history(seed), None, 96))
        out.append(("wire+static %d" % seed, invented_history(10 + seed), static_overlay(), 96))
    out.append(("no wire", invented_history(20, wire=False), None, 96))
    out.append(("no wire+static", invented_history(21, wire=False), static_overlay(), 96))
    out.append(("decoy", invented_history(22, decoy=True), None, 96))
    out.append(("two frames", invented_history(23, frames=2), None, 64))
    out.append(("one frame", invented_history(24, frames=1), None, 64))
    out.append(("wide", invented_history(25, size=(260, 150)), static_overlay((260, 150)), 512))
    return out


class WireLocalizationTests(unittest.TestCase):
    def assertBoxesMatchReference(self, device):
        for name, history, static, crop in cases():
            with self.subTest(case=name, device=device):
                depths = DEPTHS[-len(history):]
                expected = reference_localize_wire_crop(history, depths, static_mask=static, crop_size=crop)
                actual = localize_wire_crop(history, depths, static_mask=static, crop_size=crop, device=device)
                self.assertEqual(tuple(actual), tuple(expected))

    def assertStagesMatchReference(self, device):
        for name, history, static, _ in cases():
            with self.subTest(case=name, device=device):
                expected = reference_stages(history, static)
                actual = batched_stages(*frame_inputs(history, static), device=device)
                self.assertEqual(len(actual), len(expected))
                for index, (stage, reference) in enumerate(zip(actual, expected)):
                    self.assertEqual(stage["response"].dtype, np.float32)
                    # Float32 convolution rounding only.
                    self.assertLess(float(np.abs(stage["response"] - reference["response"]).max()), 1e-5)
                    for key in MASKS:
                        self.assertTrue(np.array_equal(stage[key], reference[key]), (index, key))

    def test_crop_boxes_match_scipy_reference(self):
        self.assertBoxesMatchReference("cpu")

    def test_stage_masks_match_scipy_reference(self):
        self.assertStagesMatchReference("cpu")

    def test_wire_cases_find_a_recurring_piece(self):
        # Guards the comparisons above against trivially empty masks.
        for name, history, static, _ in cases():
            if name.startswith("wire"):
                with self.subTest(case=name):
                    stages = batched_stages(*frame_inputs(history, static))
                    self.assertTrue(stages[-1]["recurring"].any())

    def test_no_wire_falls_back_to_the_frame_center(self):
        frames = [Image.new("RGB", (120, 100), (180, 180, 180)) for _ in range(6)]
        self.assertEqual(localize_wire_crop(frames, DEPTHS, crop_size=60), (30, 20, 90, 80))
        self.assertEqual(reference_localize_wire_crop(frames, DEPTHS, crop_size=60), (30, 20, 90, 80))

    def test_skipping_faint_pieces_keeps_the_other_stages(self):
        _, history, static, _ = cases()[1]
        grays, ignores = frame_inputs(history, static)
        full = batched_stages(grays, ignores)
        for stage, lean in zip(full, batched_stages(grays, ignores, faint=False)):
            self.assertNotIn("faint", lean)
            for key in ("response", "thin", "recurring"):
                self.assertTrue(np.array_equal(stage[key], lean[key]), key)

    def assertRecurringMatchesReference(self, device):
        rng = np.random.default_rng(0)
        # Pieces on the frame edge and frames narrower than the dilation window included.
        for shape in ((60, 80), (5, 40), (33, 7)):
            for radius, min_support in ((8, 1), (3, 2), (0, 1), (8, 0)):
                masks = [ndimage.maximum_filter(rng.random(shape) < 0.01, size=(2, 5)) for _ in range(5)]
                masks.append(np.zeros(shape, dtype=bool))
                with self.subTest(shape=shape, radius=radius, min_support=min_support, device=device):
                    expected = keep_recurring(masks, radius=radius, min_support=min_support)
                    actual = recurring_pieces(masks, radius=radius, min_support=min_support, device=device)
                    for mask, reference in zip(actual, expected):
                        self.assertEqual(mask.dtype, bool)
                        self.assertTrue(np.array_equal(mask, reference))

    def test_recurring_pieces_match_keep_recurring(self):
        self.assertRecurringMatchesReference("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_scipy_reference(self):
        # Localization disables TF32 only inside its own convolutions and must
        # restore the caller's setting. Earlier suite tests can leave it False.
        previous = torch.backends.cudnn.allow_tf32
        self.assertBoxesMatchReference("cuda")
        self.assertStagesMatchReference("cuda")
        self.assertRecurringMatchesReference("cuda")
        self.assertEqual(torch.backends.cudnn.allow_tf32, previous)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_matches_scipy_reference(self):
        self.assertBoxesMatchReference("mps")
        self.assertStagesMatchReference("mps")
        self.assertRecurringMatchesReference("mps")


if __name__ == "__main__":
    unittest.main()

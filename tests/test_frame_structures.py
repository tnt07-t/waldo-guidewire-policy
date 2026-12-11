"""Invented-input checks for guidewire/diagnostics/frame_structures.py (no real images)."""

import math
import unittest

import numpy as np

from guidewire.diagnostics.frame_structures import (
    StaticPixels, case_structures, chain_pieces, clean_frame, cursor_mask, difference_channel,
    dye_scores, edge_mask, flat_channel, frangi, geodesic_distance, hysteresis, ignore_mask,
    keep_recurring, noise_thresholds, piece_shapes, realistic_fill, select_pieces, smooth_fill,
    tip_distance, undyed_frames, vessel_mask, wire_masks, wire_response, wire_tip, CURSOR,
)
from guidewire.diagnostics.image_probes import flatten_background, gray_array, to_image

BACKGROUND = 0.7
WIRE = 0.45     # 3 px wide horizontal wire, rows 80-82, columns 40-139
VESSEL = 0.45   # 14 px wide vertical vessel, columns 30-43


def frame(size=160, wire=True, line9=False, speck=False, vessel=False, noise=0.0, seed=0):
    """Gray scene: flat background, optional wire, 9 px line, 5 px speck and wide vessel."""
    gray = np.full((size, size), BACKGROUND, dtype=np.float32)
    if vessel:
        gray[:, 30:44] = VESSEL
    if wire:
        gray[80:83, 40:140] = WIRE
    if line9:
        gray[120:129, 20:140] = 0.5
    if speck:
        gray[30:35, 100:105] = 0.4
    if noise:
        gray += np.random.default_rng(seed).normal(0.0, noise, gray.shape).astype(np.float32)
    return np.clip(gray, 0.0, 1.0)


def raw_case(gray=None):
    """A raw-reader-shaped case of one gray scene with a red marking at (120, 40)."""
    gray = frame() if gray is None else gray
    goal_raw = to_image(gray)
    goal = goal_raw.convert("RGB")
    goal.paste((255, 0, 0), (117, 37, 123, 43))
    return {"goal": goal, "goal_raw": goal_raw, "goal_xy": [120.0, 40.0],
            "history": [to_image(gray) for _ in range(6)],
            "depth_relative_mm": [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            "history_offsets_s": [-4.0, -3.2, -2.4, -1.6, -0.8, 0.0],
            "label": 1, "episode": "e0", "case_id": "c0"}


class IgnoreTests(unittest.TestCase):
    def test_edge_mask(self):
        mask = edge_mask((50, 40), 5)
        self.assertEqual(int(mask.sum()), 50 * 40 - 40 * 30)
        self.assertFalse(mask[5:45, 5:35].any())
        self.assertFalse(edge_mask((10, 10), 0).any())
        with self.assertRaises(ValueError):
            edge_mask((10, 10), 5)
        with self.assertRaises(ValueError):
            edge_mask((10, 10), -1)

    def test_static_pixels_find_a_fixed_icon(self):
        stats = StaticPixels()
        rng = np.random.default_rng(0)
        for _ in range(20):
            gray = rng.uniform(0.2, 0.8, (40, 40)).astype(np.float32)
            gray[5:10, 5:15] = 0.95
            stats.add(gray)
        mask = stats.mask(grow=0)
        self.assertTrue(mask[5:10, 5:15].all())
        self.assertEqual(int(mask.sum()), 50)
        with self.assertRaises(ValueError):
            stats.add(np.zeros((4, 4)))
        single = StaticPixels()
        single.add(np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            single.std()

    def test_cursor_mask_keeps_small_bright_blobs_only(self):
        gray = np.full((100, 100), 0.5, dtype=np.float32)
        gray[20:30, 20:28] = 1.0
        gray[50:100, :] = 1.0
        options = dict(CURSOR, grow=0)
        mask = cursor_mask(gray, **options)
        self.assertTrue(mask[20:30, 20:28].all())
        self.assertEqual(int(mask.sum()), 80)
        exclude = np.zeros_like(mask)
        exclude[20:30, 20:28] = True
        self.assertFalse(cursor_mask(gray, exclude=exclude, **options).any())

    def test_ignore_mask_joins_edge_static_and_cursor(self):
        gray = np.full((60, 60), 0.5, dtype=np.float32)
        gray[30:34, 30:34] = 1.0
        static = np.zeros((60, 60), dtype=bool)
        static[20:22, 40:50] = True
        mask = ignore_mask(gray, static=static, margin=3)
        self.assertTrue(mask[0, 0] and mask[20, 45] and mask[31, 31] and mask[28, 31])
        self.assertFalse(mask[45, 15])
        self.assertFalse(ignore_mask(gray, static=static, margin=3, cursor=None)[31, 31])
        with self.assertRaises(ValueError):
            ignore_mask(gray, cursor={"colour": "white"})


class FillTests(unittest.TestCase):
    def test_smooth_fill_restores_a_constant(self):
        gray = np.full((64, 64), 0.6, dtype=np.float32)
        gray[20:30, 20:40] = 0.0
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:30, 20:40] = True
        out = smooth_fill(gray, mask)
        np.testing.assert_allclose(out[mask], 0.6, atol=1e-5)
        np.testing.assert_array_equal(out[~mask], gray[~mask])
        np.testing.assert_array_equal(smooth_fill(gray, np.zeros_like(mask)), gray)
        with self.assertRaises(ValueError):
            smooth_fill(gray, np.ones_like(mask))

    def test_smooth_fill_follows_a_ramp_across_a_thin_hole(self):
        ramp = np.tile(np.linspace(0.2, 0.8, 64, dtype=np.float32), (64, 1))
        mask = np.zeros((64, 64), dtype=bool)
        mask[:, 30:34] = True
        np.testing.assert_allclose(smooth_fill(ramp, mask)[:, 30:34], ramp[:, 30:34], atol=0.02)

    def test_clean_frame_fills_the_frame_edge_from_inside(self):
        gray = np.full((64, 64), 0.7, dtype=np.float32)
        gray[:6] = 0.0
        np.testing.assert_allclose(clean_frame(gray, edge_mask((64, 64), 6)), 0.7, atol=1e-5)

    def test_realistic_fill_matches_level_and_grain(self):
        rng = np.random.default_rng(1)
        gray = (0.6 + rng.normal(0.0, 0.03, (128, 128))).astype(np.float32)
        mask = np.zeros((128, 128), dtype=bool)
        mask[40:90, 40:90] = True
        out = realistic_fill(gray, mask, np.random.default_rng(2))
        self.assertAlmostEqual(float(out[mask].mean()), 0.6, delta=0.01)
        self.assertAlmostEqual(float(out[mask].std()), 0.03, delta=0.008)
        np.testing.assert_array_equal(out[~mask], gray[~mask])

    def test_realistic_fill_leaves_ignored_pixels(self):
        gray = frame(noise=0.01)
        mask = np.zeros(gray.shape, dtype=bool)
        mask[78:85, 40:140] = True
        ignore = edge_mask(gray.shape, 5)
        ignore[78:85, 40:60] = True
        out = realistic_fill(gray, mask, np.random.default_rng(0), ignore=ignore)
        np.testing.assert_array_equal(out[ignore], gray[ignore])
        self.assertAlmostEqual(float(out[78:85, 70:130].mean()), BACKGROUND, delta=0.01)


class WireTests(unittest.TestCase):
    def test_seven_px_tophat_lights_the_wire_not_the_9px_line(self):
        gray = frame(line9=True)
        response = wire_response(gray, window=7, blur=0.0)
        self.assertAlmostEqual(float(response[81, 90]), BACKGROUND - WIRE, places=4)
        self.assertAlmostEqual(float(response[124, 90]), 0.0, places=6)
        self.assertGreater(float(wire_response(gray)[81, 90]), 0.15)
        ignore = np.zeros(gray.shape, dtype=bool)
        ignore[80:83, 80:100] = True
        self.assertEqual(float(wire_response(gray, ignore)[81, 90]), 0.0)

    def test_thresholds_follow_noise_and_floor_on_flat_frames(self):
        flat = np.zeros((32, 32), dtype=np.float32)
        valid = np.ones((32, 32), dtype=bool)
        self.assertEqual(noise_thresholds(flat, valid, low=3, high=6, min_contrast=0.02),
                         (0.01, 0.02))
        noisy = np.abs(np.random.default_rng(0).normal(0, 0.01, (64, 64))).astype(np.float32)
        low, high = noise_thresholds(noisy, np.ones((64, 64), bool), low=3, high=6,
                                     min_contrast=0.001)
        self.assertGreater(high, low)
        self.assertGreater(high, float(np.median(noisy)))
        with self.assertRaises(ValueError):
            noise_thresholds(flat, valid, low=3, high=6, min_contrast=0.0)

    def test_hysteresis_keeps_weak_pieces_with_a_strong_pixel(self):
        response = np.zeros((10, 20), dtype=np.float32)
        response[2, 0:8] = 0.5
        response[2, 3] = 1.0
        response[7, 0:8] = 0.5
        mask = hysteresis(response, 0.4, 0.9)
        self.assertTrue(mask[2, 0:8].all())
        self.assertFalse(mask[7].any())

    def test_piece_shapes_measure_width_and_elongation(self):
        mask = np.zeros((80, 80), dtype=bool)
        mask[10:13, 5:65] = True
        mask[40:50, 40:50] = True
        labels, shapes = piece_shapes(mask)
        by_pixels = {shape["pixels"]: shape for shape in shapes}
        self.assertEqual(by_pixels[180]["width"], 3.0)
        self.assertAlmostEqual(by_pixels[180]["length"], 60.0)
        self.assertEqual(by_pixels[100]["width"], 9.0)
        self.assertLess(by_pixels[100]["elongation"], 2.0)
        kept = select_pieces(mask, width_range=(2, 6), min_length=20, min_elongation=4)
        self.assertTrue(kept[10:13, 5:65].all())
        self.assertFalse(kept[40:50, 40:50].any())

    def test_keep_recurring_drops_a_piece_seen_once(self):
        masks = []
        for index in range(3):
            mask = np.zeros((60, 60), dtype=bool)
            mask[20 + 2 * index:23 + 2 * index, 10:40] = True
            if index == 0:
                mask[50:53, 10:40] = True
            masks.append(mask)
        kept = keep_recurring(masks, radius=4, min_support=1)
        self.assertTrue(kept[0][20:23, 10:40].all())
        self.assertFalse(kept[0][50:53].any())
        self.assertTrue(kept[2][24:27, 10:40].all())

    def test_chain_pieces_bridges_small_gaps_only(self):
        pieces = np.zeros((40, 160), dtype=bool)
        pieces[20:23, 10:40] = True
        pieces[20:23, 48:80] = True
        pieces[20:23, 120:150] = True
        anchor = np.zeros_like(pieces)
        anchor[20:23, 10:40] = True
        chained = chain_pieces(pieces, anchor, max_gap=12)
        self.assertTrue(chained[20:23, 10:80].any() and chained[21, 60])
        self.assertFalse(chained[:, 120:].any())
        self.assertFalse(chain_pieces(pieces, np.zeros_like(pieces), max_gap=12).any())

    def test_wire_masks_keep_the_wire_and_drop_speck_and_wide_line(self):
        gray = frame(line9=True, speck=True)
        ignore = edge_mask(gray.shape, 5)
        stages = wire_masks([gray] * 6, [ignore] * 6)
        wire = stages[5]["wire"]
        self.assertTrue(wire[80:83, 45:135].all())
        self.assertFalse(wire[28:37, 98:107].any())
        self.assertFalse(wire[118:131].any())
        self.assertTrue(stages[5]["candidates"][30:35, 100:105].any())
        self.assertEqual(stages[5]["anchor_kind"], "largest piece")
        with self.assertRaises(ValueError):
            wire_masks([gray], [ignore], options={"windw": 7})


class TipTests(unittest.TestCase):
    def test_geodesic_distance_follows_the_path(self):
        region = np.zeros((40, 40), dtype=bool)
        region[10, 0:21] = True
        region[10:31, 20] = True
        sources = np.zeros_like(region)
        sources[10, 0] = True
        distance = geodesic_distance(region, sources)
        self.assertAlmostEqual(float(distance[30, 20]), 38 + math.sqrt(2), places=5)
        self.assertTrue(math.isinf(distance[0, 0]))

    def test_tip_is_the_far_end_from_the_catheter(self):
        wire = np.zeros((100, 160), dtype=bool)
        wire[50:53, 30:130] = True
        anchor = np.zeros_like(wire)
        anchor[46:57, 10:28] = True
        tip, kind = wire_tip(wire, anchor=anchor)
        self.assertEqual(kind, "catheter")
        self.assertEqual(tip[0], 129)
        self.assertTrue(50 <= tip[1] <= 52)

    def test_tip_without_catheter_is_the_end_away_from_the_border(self):
        wire = np.zeros((100, 160), dtype=bool)
        wire[50:53, 2:80] = True
        tip, kind = wire_tip(wire)
        self.assertEqual(kind, "border")
        self.assertEqual(tip[0], 79)
        self.assertEqual(wire_tip(np.zeros_like(wire)), (None, "no wire"))

    def test_tip_distance(self):
        self.assertEqual(tip_distance((10, 20), (13, 16)), (5.0, 4))


class VesselAndChannelTests(unittest.TestCase):
    def test_frangi_lights_a_dark_tube(self):
        gray = np.full((96, 96), 0.8, dtype=np.float32)
        gray[:, 40:52] = 0.5
        response = frangi(gray, (3.0, 4.0))
        self.assertGreater(float(response[48, 46]), 0.5)
        self.assertLess(float(response[48, 10]), 0.01)
        self.assertEqual(float(frangi(1.0 - gray, (3.0, 4.0))[48, 46]), 0.0)
        self.assertGreater(float(frangi(1.0 - gray, (3.0, 4.0), dark=False)[48, 46]), 0.5)
        self.assertFalse(frangi(np.full((32, 32), 0.5, np.float32)).any())

    def test_vessel_mask_threshold_specks_and_exclude(self):
        response = np.zeros((40, 40), dtype=np.float32)
        response[:, 10:20] = 0.5
        response[2:4, 30:32] = 0.9
        mask = vessel_mask(response, threshold=0.15, min_pixels=20)
        self.assertTrue(mask[:, 10:20].all())
        self.assertFalse(mask[:, 30:].any())
        exclude = np.zeros_like(mask)
        exclude[:, 10:12] = True
        self.assertFalse(vessel_mask(response, min_pixels=20, exclude=exclude)[:, 10:12].any())

    def test_dye_scores_pick_out_dyed_frames(self):
        frames = [frame(size=96, wire=False, vessel=index in (2, 3), noise=0.01, seed=index)
                  for index in range(6)]
        ignores = [edge_mask((96, 96), 2)] * 6
        scores = dye_scores(frames, ignores)
        self.assertGreater(min(scores[2], scores[3]), 3 * max(scores[0], scores[1], scores[4]))
        self.assertEqual(undyed_frames(scores), [0, 1, 4, 5])
        self.assertEqual(undyed_frames([0.2, 0.2]), [0, 1])

    def test_difference_median_over_undyed_frames_ignores_dye(self):
        frames = [frame(size=64, wire=False, vessel=index < 3) for index in range(6)]
        ignores = [np.zeros((64, 64), dtype=bool)] * 6
        every = difference_channel(frames, ignores)
        undyed = difference_channel(frames, ignores, frames=[3, 4, 5])
        self.assertAlmostEqual(float(every[5][32, 35]), (BACKGROUND - VESSEL) / 2, places=5)
        self.assertAlmostEqual(float(undyed[5][32, 35]), 0.0, places=6)
        self.assertAlmostEqual(float(undyed[0][32, 35]), VESSEL - BACKGROUND, places=5)
        ignored = [np.ones((64, 64), dtype=bool)] * 6
        self.assertFalse(np.any(difference_channel(frames, ignored)[0]))

    def test_flat_channel_ignores_the_dark_frame_edge(self):
        gray = np.full((80, 80), BACKGROUND, dtype=np.float32)
        gray[:4] = 0.0
        ignore = edge_mask(gray.shape, 4)
        flat = flat_channel(clean_frame(gray, ignore), ignore, sigma=10.0)
        self.assertAlmostEqual(float(flat[6, 40]), 0.5, delta=0.01)
        self.assertEqual(float(flat[0, 40]), 0.5)
        old = gray_array(flatten_background(to_image(gray), sigma=10.0))
        self.assertGreater(float(old[6, 40]), 0.55)


class CaseTests(unittest.TestCase):
    def test_case_structures_on_a_plain_case(self):
        # The wire enters from the left edge, so its tip is the right end.
        gray = frame(wire=False)
        gray[80:83, 6:100] = WIRE
        structures = case_structures(raw_case(gray), margin=5)
        self.assertEqual(len(structures["history_wire"]), 6)
        self.assertEqual(structures["undyed"], [0, 1, 2, 3, 4, 5])
        self.assertFalse(structures["catheter"].any())
        self.assertTrue(structures["history_wire"][5]["wire"][80:83, 10:95].all())
        self.assertTrue(structures["goal_wire"]["wire"][80:83, 10:95].all())
        self.assertEqual(structures["tip_kind"], "border")
        self.assertLessEqual(abs(structures["tip"][0] - 99), 2)
        self.assertTrue(structures["marking"][38:42, 118:122].all())


if __name__ == "__main__":
    unittest.main()

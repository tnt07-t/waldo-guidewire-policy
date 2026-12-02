"""Invented-input checks for guidewire/diagnostics/review_checks.py (no real images)."""

import math
import random
import unittest

import numpy as np

from guidewire.diagnostics import review_checks as rc
from guidewire.diagnostics import structure_explorations as ex
from guidewire.diagnostics.image_probes import gray_array, rgb_array, to_image

CLEAR = np.zeros((160, 160), dtype=bool)


def textured(shape=(160, 160), seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(0.6 + 0.03 * rng.standard_normal(shape), 0, 1).astype(np.float32)


def wire_mask(start=40, end=120):
    mask = CLEAR.copy()
    mask[80:83, start:end] = True
    return mask


class IntervalTests(unittest.TestCase):
    def test_wilson(self):
        low, high = rc.wilson_interval(50, 50)
        self.assertTrue(0.9 < low < 1.0)
        self.assertAlmostEqual(high, 1.0)
        self.assertLess(rc.wilson_interval(5, 5)[0], 0.9)
        with self.assertRaises(ValueError):
            rc.wilson_interval(0, 0)


class OverlayTests(unittest.TestCase):
    def test_icon_shift_is_recovered(self):
        reference = np.full((120, 120), 0.5, dtype=np.float32)
        reference[40:60, 40:43] = reference[50:53, 40:70] = 1.0
        mask = np.zeros((120, 120), dtype=bool)
        mask[30:75, 30:80] = True
        moved = np.roll(reference, (1, 2), axis=(0, 1))
        self.assertEqual(rc.icon_shift(moved, reference, mask)[0], (2, 1))
        self.assertEqual(rc.icon_shift(reference, reference, mask)[0], (0, 0))


class DyeTests(unittest.TestCase):
    def test_counted_pixels_match_the_score(self):
        gray = np.full((160, 160), 0.7, dtype=np.float32)
        gray[:, 60:74] = 0.4
        c = ex.dye_c(gray, CLEAR)
        counted = rc.dye_pixels(gray, CLEAR, c=c)
        self.assertAlmostEqual(counted.mean(), ex.dye_area(gray, CLEAR, c=c), places=6)
        self.assertTrue(counted[80, 66])

    def test_levels_and_agreement(self):
        scores = [0.3, 0.1, 0.9, 0.2, 0.5]
        self.assertEqual(rc.low_middle_high(scores), (1, 0, 2))
        self.assertEqual(rc.order_agreement([1, 2, 3], [0, 1, 2]), (3, 3))
        self.assertEqual(rc.order_agreement([1, 2, 3], [2, 1, 0]), (0, 3))
        self.assertEqual(rc.order_agreement([1, 2, 3], [0, 1, 2], ambiguous=(1,)), (1, 1))


class MarkTests(unittest.TestCase):
    POINTS = [(119, 81), (80, 81), (40, 81)]

    def test_gate_keeps_marked_pixels_and_refuses_others(self):
        mask = wire_mask()
        mask[20:23, 20:140] = True
        kept = rc.verified_wire(mask, self.POINTS)
        self.assertTrue(kept[81, 40:120].all())
        self.assertFalse(kept[:60].any())
        for points in ([], [(119, 81)], [(119, 20), (40, 20)]):
            with self.assertRaises(ValueError):
                rc.verified_wire(wire_mask(), points)
        with self.assertRaises(ValueError):
            rc.verified_wire(CLEAR, self.POINTS)

    def test_tip_classes(self):
        wire = wire_mask()
        ends = ((40, 81), (119, 81))
        kind = lambda tip, e=ends, m=wire: rc.classify_tip(tip, e, m, self.POINTS)
        self.assertEqual(kind(None), "missing")
        self.assertEqual(kind((118, 80)), "right")
        self.assertEqual(kind((40, 81)), "wrong end")
        # The trace runs on past the marked tip.
        long = wire_mask(40, 158)
        self.assertEqual(kind((157, 81), ((40, 81), (157, 81)), long), "past or short of tip")
        away = CLEAR.copy()
        away[10:13, 10:90] = True
        self.assertEqual(kind((89, 11), ((10, 11), (89, 11)), away), "wrong structure")

    def test_rank_and_contrast(self):
        mask = wire_mask()
        mask[20:23, 20:140] = True
        response = np.where(mask, 0.2, 0.01)
        labels, ranking = ex.rank_pieces(mask, response)
        self.assertEqual(rc.marked_piece_rank(labels, ranking, self.POINTS), 2)
        self.assertIsNone(rc.marked_piece_rank(labels, ranking, [(80, 140), (90, 140)]))
        only = np.where(wire_mask(), 0.2, 0.01)
        self.assertAlmostEqual(rc.tophat_contrast(only, self.POINTS, CLEAR), 20, places=3)


class EndTests(unittest.TestCase):
    def test_faint_continuation_is_proximal(self):
        seed = wire_mask(60, 120)
        response = np.where(seed, 0.3, 0.005).astype(np.float32)
        response[80:83, 10:60] = 0.05
        tip, kind, _ = rc.clean_stop_tip(response, seed, CLEAR)
        self.assertEqual(kind, "clean stop")
        self.assertEqual(tip[0], 119)

    def test_wire_leaving_the_frame_is_proximal(self):
        seed = wire_mask(0, 100)
        tip, kind, values = rc.clean_stop_tip(np.where(seed, 0.3, 0.01), seed, CLEAR)
        self.assertEqual((kind, tip[0]), ("clean stop", 99))
        self.assertTrue(math.isinf(max(values)))

    def test_equal_ends_fall_back_to_border(self):
        seed = wire_mask(30, 100)
        self.assertEqual(rc.clean_stop_tip(np.where(seed, 0.3, 0.01), seed, CLEAR)[1], "border")

    def test_mask_ends_bridge_a_gap(self):
        mask = wire_mask()
        mask[:, 75:82] = False
        xs = sorted(end[0] for end in rc.mask_ends(mask, (119, 81)))
        self.assertLess(xs[0], 45)
        self.assertGreater(xs[1], 115)


class EditTests(unittest.TestCase):
    def test_soft_edit_is_local_and_changes_the_wire(self):
        wire = wire_mask()
        gray = np.where(wire, 0.35, textured()).astype(np.float32)
        faded = rc.feathered_edit(gray, wire, "fade", np.random.default_rng(0))
        dark = rc.feathered_edit(gray, wire, "darken", np.random.default_rng(0))
        self.assertGreater(faded[81, 60:100].mean(), 0.5)
        self.assertLess(dark[81, 60:100].mean(), 0.25)
        for out in (faded, dark):
            np.testing.assert_array_equal(out[:70], gray[:70])
        blocked = rc.feathered_edit(gray, wire, "fade", np.random.default_rng(0), ignore=~CLEAR)
        np.testing.assert_array_equal(blocked, gray)
        with self.assertRaises(ValueError):
            rc.feathered_edit(gray, wire, "invert", np.random.default_rng(0))


class TransplantTests(unittest.TestCase):
    def test_alignment_recovers_the_move(self):
        base = textured((220, 220))
        base[60:160, 100:112] = 0.2
        base[100:108, 60:170] = 0.3
        donor = np.roll(base, (6, 10), axis=(0, 1))
        offset, score = rc.align_anatomy(base, donor, (110, 110), half=50, radius=14)
        self.assertEqual(offset, (10, 6))
        self.assertGreater(score, 0.9)
        gray, wire, ignore = rc.move_donor(donor, np.zeros_like(donor, dtype=bool),
                                           np.zeros_like(donor, dtype=bool), offset)
        np.testing.assert_allclose(gray[20:180, 20:180], base[20:180, 20:180], atol=1e-6)
        self.assertTrue(ignore[-1].all() and ignore[:, -1].all())
        self.assertFalse(wire.any())

    def test_no_overlap_is_nan(self):
        base = textured()
        self.assertTrue(math.isnan(rc.align_anatomy(base, base, (80, 80), exclude=~CLEAR)[1]))


class OcclusionTests(unittest.TestCase):
    BOX = (60, 60, 92, 92)

    def case(self):
        gray = textured()
        gray[74:77, 20:140] = 0.2
        raw = to_image(gray)
        goal = raw.convert("RGB")
        goal.paste((255, 0, 0), (70, 66, 76, 72))
        marking = CLEAR.copy()
        marking[66:72, 70:76] = True
        return {"goal": goal, "goal_raw": raw, "history": [raw] * 6}, marking

    def test_parts_separate_marking_and_anatomy(self):
        case, marking = self.case()
        avoid = CLEAR.copy()
        avoid[72:79] = True
        options = {"avoids": [avoid] * 6, "goal_avoid": avoid, "marking": marking}
        only_mark = rc.occlude_part(case, self.BOX, "marking", **options)
        np.testing.assert_array_equal(rgb_array(only_mark["goal"]), rgb_array(case["goal_raw"]))
        self.assertIs(only_mark["history"][0], case["history"][0])
        anatomy = rc.occlude_part(case, self.BOX, "anatomy", **options)
        np.testing.assert_array_equal(rgb_array(anatomy["goal"])[marking],
                                      rgb_array(case["goal"])[marking])
        both = rc.occlude_part(case, self.BOX, "both", **options)
        self.assertLess(float(np.ptp(rgb_array(both["goal"])[69, 73])), 0.5)
        for edited in (anatomy, both):
            gray = gray_array(edited["history"][0])
            self.assertGreater(gray[75, 76], 0.4)
            np.testing.assert_array_equal(gray[:55], gray_array(case["history"][0])[:55])
        with self.assertRaises(ValueError):
            rc.occlude_part(case, self.BOX, "everything", **options)

    def test_no_texture_source(self):
        case, _ = self.case()
        with self.assertRaises(ValueError):
            rc.occlude_textured(case["goal_raw"], self.BOX, avoid=~CLEAR)

    def test_control_boxes_avoid_and_do_not_overlap(self):
        avoid = CLEAR.copy()
        avoid[:80] = True
        boxes = rc.control_boxes((160, 160), 32, avoid=avoid, rng=random.Random(0), count=3)
        self.assertEqual(len(boxes), 3)
        for left, top, right, bottom in boxes:
            self.assertFalse(avoid[top:bottom, left:right].any())


class ControlCropTests(unittest.TestCase):
    def test_matches_distance_and_content(self):
        wire = np.zeros((300, 300), dtype=bool)
        wire[149:152] = True
        bright = np.full((300, 300), 0.5)
        bright[:, 220:] = 0.9
        centers, goal, count = rc.matched_centers(
            (60, 100), wire, {"brightness": bright}, crop=64, tolerances={"brightness": 0.02},
            rng=random.Random(0))
        self.assertGreater(count, 0)
        self.assertEqual(goal["wire distance"], 49.0)
        for x, y in centers:
            self.assertLessEqual(x, 195)
            self.assertLessEqual(abs(abs(y - 150) - 50), 9)
            self.assertGreaterEqual(math.dist((x, y), (60, 100)), 64)
        with self.assertRaises(ValueError):
            rc.matched_centers((60, 100), wire, {"a": bright}, crop=64, tolerances={},
                               rng=random.Random(0))


if __name__ == "__main__":
    unittest.main()

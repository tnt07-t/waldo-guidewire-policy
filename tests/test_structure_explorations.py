"""Invented-input checks for guidewire/diagnostics/structure_explorations.py (no real images)."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from guidewire.diagnostics import structure_explorations as ex

NO_IGNORE = np.zeros((160, 160), dtype=bool)


def scene(end=120, faint=False):
    """Flat background and a 3 px dark wire on rows 80-82 from column 40 to ``end``."""
    gray = np.full((160, 160), 0.7, dtype=np.float32)
    gray[80:83, 40:end] = 0.3
    if faint:
        gray[80:83, 10:30] = 0.62
    return gray


class OverlayTests(unittest.TestCase):
    def test_boxes_fill_gaps_and_skip_specks_and_edge(self):
        static, edge = np.zeros((200, 200), dtype=bool), np.zeros((200, 200), dtype=bool)
        edge[:10] = static[:10] = True
        static[50:70:2, 60:80] = True   # striped icon
        static[150, 150] = True         # speck
        boxes, dropped = ex.overlay_boxes(static, edge, join=3, pad=2, min_pixels=30)
        self.assertEqual(boxes, [(58, 48, 82, 71)])
        self.assertEqual(dropped, [])
        self.assertTrue(ex.box_mask(static.shape, boxes)[51:69, 60:80].all())

    def test_oversized_box_is_dropped(self):
        static = np.ones((100, 100), dtype=bool)
        boxes, dropped = ex.overlay_boxes(static, ~static)
        self.assertEqual(boxes, [])
        self.assertEqual(len(dropped), 1)

    def test_edge_band(self):
        frame = np.full((300, 300), 0.6)
        frame[:, :7] = frame[:4] = 0.1
        self.assertEqual(ex.edge_band_widths(frame),
                         {"left": 7, "right": 0, "top": 4, "bottom": 0})

    def test_ring_leftover(self):
        overlay = np.zeros((100, 100), dtype=bool)
        overlay[40:50, 40:50] = True
        response = np.zeros((100, 100))
        response[52:56, 40:50] = 1.0
        near, elsewhere = ex.ring_leftover(response, overlay, overlay)
        self.assertGreater(near, 0.9)
        self.assertEqual(elsewhere, 0.0)


class DyeTests(unittest.TestCase):
    def test_dyed_frame_scores_higher(self):
        plain = np.full((160, 160), 0.7, dtype=np.float32)
        dyed = plain.copy()
        dyed[:, 60:74] = 0.4
        c = ex.dye_c(dyed, NO_IGNORE)
        self.assertGreater(c, 0)
        self.assertGreater(ex.dye_area(dyed, NO_IGNORE, c=c), 0.02)
        self.assertEqual(ex.dye_area(plain, NO_IGNORE, c=c), 0.0)

    def test_otsu_splits_two_groups(self):
        values = np.r_[np.linspace(0, 0.1, 50), np.linspace(0.9, 1.0, 50)]
        threshold, separation = ex.otsu(values)
        self.assertTrue(0.1 < threshold <= 0.9)
        self.assertGreater(separation, 0.9)
        self.assertEqual(ex.otsu([1.0, 1.0])[1], 0.0)


class TubeTests(unittest.TestCase):
    def test_tube_kept_and_one_sided_edge_dropped(self):
        gray = np.full((200, 200), 0.7, dtype=np.float32)
        gray[40:50, 20:180] = 0.4       # tube, bright on both sides
        gray[120:] = 0.35               # step: bright above only
        mask = np.zeros((200, 200), dtype=bool)
        mask[40:50, 20:180] = mask[120:130, 20:180] = True
        kept = ex.two_sided_pieces(gray, mask)
        self.assertTrue(kept[40:50, 20:180].all())
        self.assertFalse(kept[120:130].any())


class WireTests(unittest.TestCase):
    def test_strongest_recurring_piece_wins(self):
        gray = scene()
        gray[20:23, 40:100] = 0.5       # weaker, shorter line
        stages = ex.relative_stages([gray] * 3, [NO_IGNORE] * 3)
        result = ex.select_wire(stages, [0.0, 0.0, 0.0])
        self.assertTrue(result["wire"][81, 60:100].all())
        self.assertFalse(result["wire"][:60].any())
        self.assertEqual(result["tip_kind"], "border")

    def test_blank_frame_has_no_wire(self):
        blank = np.full((160, 160), 0.7, dtype=np.float32)
        result = ex.select_wire(ex.relative_stages([blank] * 2, [NO_IGNORE] * 2), [0.0, 0.0])
        self.assertIsNone(result["tip"])
        self.assertEqual(result["tip_kind"], "no wire")

    def test_ends_and_direction(self):
        piece = scene() < 0.5
        ends = sorted(ex.piece_ends(piece))
        self.assertEqual((ends[0][0], ends[1][0]), (40, 119))
        dx, dy = ex.end_direction(piece, ends[1])
        self.assertGreater(dx, 0.95)
        self.assertLess(abs(dy), 0.2)

    def test_extension_bridges_only_aligned_pieces(self):
        seed, faint = np.zeros((160, 160), dtype=bool), np.zeros((160, 160), dtype=bool)
        seed[80:83, 60:120] = True
        faint[80:83, 10:40] = True      # 20 px gap, in line
        faint[20:50, 88:91] = True      # off to the side
        mask, ends, added = ex.extend_wire(seed, faint)
        self.assertTrue(mask[80:83, 10:40].all())
        self.assertFalse(mask[20:50, 88:91].any())
        self.assertEqual(sum(value > 0 for value in added), 1)
        self.assertGreater(added[int(ends[1][0] < ends[0][0])], 0)

    def test_faint_continuation_marks_the_other_end_as_tip(self):
        seed, faint = np.zeros((160, 160), dtype=bool), np.zeros((160, 160), dtype=bool)
        seed[80:83, 60:150] = True
        faint[80:83, 10:40] = True
        stage = {"response": seed.astype(np.float32), "thin": seed, "recurring": seed,
                 "faint": faint}
        result = ex.select_wire([stage] * 2, [0.0, 0.0], extend=True)
        self.assertEqual(result["tip_kind"], "no continuation")
        self.assertEqual(result["tip"][0], 149)

    def test_depth_finds_the_moving_end(self):
        thins = [scene(end) < 0.5 for end in (70, 90, 110)]
        ends = ((40, 81), (109, 81))
        fixed, moving = ex.depth_motion(ends, thins, [-20.0, -10.0, 0.0], reach=25)
        self.assertGreater(moving["agreement"], 0.8)
        self.assertEqual(fixed["motion"], 0.0)
        self.assertEqual(ex.depth_motion(ends, thins, [0.0, 0.0, 0.0])[0]["pairs"], 0)
        with self.assertRaises(ValueError):
            ex.depth_motion(ends, thins, [0.0])

    def test_depth_overrides_the_border_rule(self):
        stages = []
        for end in (70, 100, 130):
            thin = scene(end) < 0.5
            stages.append({"response": thin.astype(np.float32), "thin": thin,
                           "recurring": thin, "faint": np.zeros_like(thin)})
        plain = ex.select_wire(stages, [-20.0, -10.0, 0.0])
        depth = ex.select_wire(stages, [-20.0, -10.0, 0.0], use_depth=True)
        self.assertEqual(plain["tip"][0], 40)
        self.assertEqual((depth["tip"][0], depth["tip_kind"]), (129, "depth"))


class VesselTests(unittest.TestCase):
    def test_quantile_c_recovers_a_weak_tube_beside_an_outlier(self):
        gray = np.full((160, 160), 0.7, dtype=np.float32)
        gray[:, 40:54] = 0.6
        gray[100:112, 110:122] = 0.0
        plain = ex.vessel_response(gray, NO_IGNORE)
        quantile = ex.vessel_response(gray, NO_IGNORE, c_quantile=0.9)
        self.assertGreater(quantile[40, 47], plain[40, 47])

    def test_hysteresis_joins_and_subtraction_removes_fixed_structure(self):
        response = np.zeros((100, 100), dtype=np.float32)
        response[40:50, 10:90] = 0.08
        response[40:50, 10:30] = response[40:50, 70:90] = 0.3
        self.assertEqual(ex.vessel_summary(ex.vessel_pieces(response, min_pixels=50),
                                           (20, 45))["pieces"], 2)
        joined = ex.vessel_pieces(response, low=0.05, min_pixels=50)
        self.assertEqual(ex.vessel_summary(joined, (20, 45))["pieces"], 1)
        self.assertTrue(ex.vessel_summary(joined, (20, 45))["hit"])
        self.assertFalse(ex.vessel_summary(joined, (20, 90))["hit"])
        self.assertEqual(float(ex.dyed_minus_undyed(response, [response]).max()), 0.0)
        with self.assertRaises(ValueError):
            ex.dyed_minus_undyed(response, [])


class MarkTests(unittest.TestCase):
    def test_choice_uses_one_case_per_episode(self):
        episodes = ["e{}".format(i // 3) for i in range(30)]
        chosen = ex.choose_marking(episodes, count=8, holdout=3, seed=1)
        self.assertEqual(len({episodes[position] for position in chosen}), 8)
        self.assertEqual(list(chosen.values()).count("holdout"), 3)
        self.assertEqual(chosen, ex.choose_marking(episodes, count=8, holdout=3, seed=1))
        with self.assertRaises(ValueError):
            ex.choose_marking(episodes, count=11)

    def test_marks_round_trip_and_replace(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "marks.csv"
            self.assertEqual(ex.read_marks(path), {})
            ex.save_mark(path, 4, "tune", [(1, 2), (3.5, 4)])
            ex.save_mark(path, 2, "holdout", [])
            ex.save_mark(path, 4, "tune", [(9, 8)])
            self.assertEqual(ex.read_marks(path), {
                2: {"role": "holdout", "points": []},
                4: {"role": "tune", "points": [(9.0, 8.0)]}})

    def test_error_and_coverage_summaries(self):
        summary = ex.tip_error_summary([5.0, 20.0, None])
        self.assertEqual((summary["n"], summary["missing"], summary["median"]), (3, 1, 20.0))
        self.assertTrue(math.isclose(summary["within_10"], 1 / 3))
        share, interval = ex.crop_coverage([100, 200, 400, 500], 512)
        self.assertEqual(share, 0.5)
        self.assertTrue(0.0 <= interval[0] <= share <= interval[1] <= 1.0)


if __name__ == "__main__":
    unittest.main()

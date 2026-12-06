"""Invented-input checks for guidewire/diagnostics/findings_checks.py (no real images)."""

import unittest

import numpy as np
from scipy import stats

from guidewire.diagnostics import findings_checks as fc

CLEAR = np.zeros((160, 160), dtype=bool)


def wire_mask(start=40, end=120):
    mask = CLEAR.copy()
    mask[80:83, start:end] = True
    return mask


def motion(agreement, size):
    return {"agreement": agreement, "motion": size, "pairs": 3}


class ConventionTests(unittest.TestCase):
    def test_the_end_that_follows_depth_wins(self):
        self.assertEqual(fc.moving_end([motion(0.9, 40.0), motion(0.1, 40.0)]), 0)
        self.assertEqual(fc.moving_end([motion(0.4, 6.0), motion(0.9, 30.0)]), 1)

    def test_unclear_motion_gives_no_answer(self):
        # Both below a minimum, then both clear but too similar.
        self.assertIsNone(fc.moving_end([motion(0.2, 40.0), motion(0.9, 2.0)]))
        self.assertIsNone(fc.moving_end([motion(0.9, 30.0), motion(0.8, 30.0)]))
        with self.assertRaises(ValueError):
            fc.moving_end([motion(0.9, 30.0)])


class PieceTests(unittest.TestCase):
    def test_midpoint_is_halfway_along_a_bent_piece(self):
        piece = CLEAR.copy()
        piece[80, 40:101] = True      # 60 px along the row
        piece[20:81, 100] = True      # then 60 px up the column
        self.assertEqual(fc.piece_midpoint(piece), (100, 80))
        x, y = fc.piece_midpoint(wire_mask())
        self.assertTrue(78 <= x <= 81 and 80 <= y <= 82)

    def test_profile_has_no_empty_bin_on_a_diagonal(self):
        piece = CLEAR.copy()
        index = np.arange(20, 120)
        piece[index, index] = True
        _, first, _ = fc.end_distances(piece)
        profile = fc.centreline_profile(piece, np.where(piece, 0.3, 0.0), first)
        self.assertTrue((profile == 0.3).all())

    def test_overrun_into_a_weaker_tube_is_cut_at_the_drop(self):
        piece = wire_mask(20, 140)
        response = np.where(piece, 0.3, 0.0)
        response[:, 100:] *= 0.3      # the wire ends at column 100; a fainter vessel runs on
        result = fc.cut_overrun(piece, response)
        self.assertTrue(result["wire"][81, 20:98].all())
        self.assertFalse(result["wire"][:, 104:].any())
        self.assertTrue(96 <= result["cut"][0] <= 103)
        self.assertEqual(result["ends"][1], result["cut"])
        self.assertLess(result["ends"][0][0], 22)
        strong, weak = result["levels"]
        self.assertAlmostEqual(strong, 0.3, places=2)
        self.assertAlmostEqual(weak, 0.09, places=2)

    def test_the_strong_part_may_be_at_either_end(self):
        piece = wire_mask(20, 140)
        response = np.where(piece, 0.3, 0.0)
        response[:, :60] *= 0.3
        result = fc.cut_overrun(piece, response)
        self.assertFalse(result["wire"][:, :56].any())
        self.assertTrue(result["wire"][81, 64:140].all())
        self.assertTrue(57 <= result["cut"][0] <= 63)

    def test_even_pieces_and_short_dips_stay_whole(self):
        piece = wire_mask(20, 140)
        even = np.where(piece, 0.3, 0.0)
        dip = even.copy()
        dip[:, 70:78] *= 0.2          # a crossing, not an overrun
        short = even.copy()
        short[:, 132:] *= 0.2         # weaker for 8 px only
        for response in (even, dip, short):
            result = fc.cut_overrun(piece, response)
            self.assertIsNone(result["cut"])
            self.assertTrue((result["wire"] == piece).all())
            self.assertIsNone(result["levels"])


class SegmenterTipTests(unittest.TestCase):
    def test_tip_is_an_end_of_the_strongest_piece(self):
        wire = np.where(wire_mask(), 0.9, 0.0).astype(np.float32)
        wire[20:23, 20:50] = 0.7      # a shorter stray piece
        tip = np.zeros((160, 160), dtype=np.float32)
        tip[81, 117] = 0.4            # near the right end of the wire
        tip[21, 30] = 0.95            # a brighter speck on the stray piece
        found, ends = fc.tip_on_piece(wire, tip)
        self.assertEqual(found[0], 119)
        self.assertTrue(80 <= found[1] <= 82)
        self.assertEqual(sorted(end[0] for end in ends), [40, 119])

    def test_no_piece_gives_no_tip(self):
        empty = np.zeros((160, 160), dtype=np.float32)
        self.assertEqual(fc.tip_on_piece(empty, empty), (None, ()))


class DyeTests(unittest.TestCase):
    def test_variance_shares_add_up(self):
        values = np.array([1.0, 1.2, 0.8, 5.0, 5.2, 4.8])
        groups = np.array(["a", "a", "a", "b", "b", "b"])
        between, within = fc.variance_shares(values, groups)
        self.assertAlmostEqual(between + within, values.var())
        self.assertGreater(between / (between + within), 0.99)
        between, within = fc.variance_shares(values, np.array(["a", "b", "c"] * 2))
        self.assertLess(between / (between + within), 0.05)
        with self.assertRaises(ValueError):
            fc.variance_shares(values, groups[:3])

    def test_group_lowest_spans_every_row_of_the_group(self):
        scores = np.array([[0.3, 0.2], [0.5, 0.1], [0.9, 0.8]])
        lowest = fc.group_lowest(scores, ["a", "a", "b"])
        self.assertEqual(lowest.tolist(), [0.1, 0.1, 0.8])

    def test_valley_needs_two_groups(self):
        grid = (np.arange(400) + 0.5) / 400
        single = stats.norm.ppf(grid)                   # one bell-shaped group
        two = np.r_[0.2 * grid, 0.8 + 0.2 * grid]
        self.assertLess(fc.valley(single)["depth"], 0.05)
        found = fc.valley(two)
        self.assertGreater(found["depth"], 0.9)
        self.assertTrue(0.2 < found["threshold"] < 0.8)
        self.assertAlmostEqual(found["minor_share"], 0.5, places=2)

    def test_a_few_outliers_are_not_a_second_group(self):
        grid = (np.arange(400) + 0.5) / 400
        values = np.r_[0.2 * grid, [5.0, 5.1, 5.2]]
        self.assertEqual(fc.valley(values)["depth"], 0.0)
        self.assertIsNone(fc.valley(np.ones(10))["threshold"])


class VesselTests(unittest.TestCase):
    def test_goal_hits_and_rates(self):
        mask = wire_mask()
        self.assertEqual(fc.goal_hits(mask, [(60, 90), (60, 95), (500, 81), (129.4, 81)]),
                         [True, False, False, True])
        hits = [[True, False, False], [True, True, False], [False, False, False]]
        own, other = fc.own_and_other_rate(hits)
        self.assertAlmostEqual(own, 2 / 3)
        self.assertAlmostEqual(other, 1 / 6)
        with self.assertRaises(ValueError):
            fc.own_and_other_rate([[True, False]])


class FoldTests(unittest.TestCase):
    def test_depth_trend(self):
        net, slope = fc.depth_trend([-10, -8, -6, -4, -2, 0], [-4.0, -3.2, -2.4, -1.6, -0.8, 0.0])
        self.assertAlmostEqual(net, 10.0)
        self.assertAlmostEqual(slope, 2.5)
        self.assertEqual(fc.depth_trend([1.0, 0.0], [0.0, 0.0]), (-1.0, 0.0))

    def test_groups_stay_whole_and_folds_are_balanced(self):
        groups = np.repeat(np.arange(10), 3)
        fold = fc.shuffled_group_folds(groups, 5, np.random.default_rng(0))
        self.assertTrue(all(len(set(fold[groups == g])) == 1 for g in range(10)))
        self.assertEqual(np.bincount(fold).tolist(), [6] * 5)
        other = fc.shuffled_group_folds(groups, 5, np.random.default_rng(1))
        self.assertFalse((fold == other).all())
        with self.assertRaises(ValueError):
            fc.shuffled_group_folds(groups, 11, np.random.default_rng(0))

    def test_pooled_scores_and_paired_difference(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        groups = np.arange(8)
        right = np.tile(np.where(y == 1, 0.9, 0.1), (3, 1))
        coin = np.tile([0.9, 0.1] * 4, (3, 1))
        perfect = fc.pooled_scores(y, right, groups, repeats=200)
        self.assertEqual(perfect["mean"], 1.0)
        self.assertEqual(perfect["interval"], [1.0, 1.0])
        self.assertEqual(perfect["fold_noise"], 0.0)
        self.assertAlmostEqual(fc.pooled_scores(y, coin, groups, repeats=200)["mean"], 0.5)
        gain = fc.pooled_scores(y, right, groups, baseline=coin, repeats=200)
        self.assertAlmostEqual(gain["mean"], 0.5)
        self.assertGreater(gain["interval"][0], 0.0)
        with self.assertRaises(ValueError):
            fc.pooled_scores(np.zeros(8, dtype=int), right, groups)

    def test_repeated_folds_are_shared_between_inputs(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn is not installed")
        rng = np.random.default_rng(0)
        y = np.tile([0, 1], 30)
        groups = np.repeat(np.arange(20), 3)
        signal = np.c_[y + 0.3 * rng.standard_normal(60), rng.standard_normal(60)]
        noise = rng.standard_normal((60, 2))
        first = fc.repeated_oof(signal, y, groups, repeats=4, strength=1.0)
        second = fc.repeated_oof(noise, y, groups, repeats=4, strength=1.0)
        self.assertEqual(first.shape, (4, 60))
        self.assertTrue(((first >= 0) & (first <= 1)).all())
        self.assertTrue((first == fc.repeated_oof(signal, y, groups, repeats=4, strength=1.0)).all())
        self.assertGreater(fc.pooled_scores(y, first, groups, repeats=200)["mean"], 0.9)
        gain = fc.pooled_scores(y, first, groups, baseline=second, repeats=200)
        self.assertGreater(gain["interval"][0], 0.0)
        with self.assertRaises(ValueError):
            fc.repeated_oof(signal, np.r_[np.zeros(57, dtype=int), [1, 1, 1]], groups, repeats=1)


if __name__ == "__main__":
    unittest.main()

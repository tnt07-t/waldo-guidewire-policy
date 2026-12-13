"""Invented-input checks for guidewire/diagnostics/realistic_edits.py (no real images)."""

import math
import random
import unittest

import numpy as np

from guidewire.diagnostics.frame_structures import case_structures, geodesic_distance
from guidewire.diagnostics.image_probes import gray_array, rgb_array, to_image
from guidewire.diagnostics.realistic_edits import (
    apply_gray_delta, centered_box, distance_matched_center, edit_case_wire,
    move_marking_along_vessel, occlude, occlude_case, occlusion_boxes, same_episode_donors,
    soft_window, transplant_case_wire, vessel_path_targets, wire_edit_gray,
)

BACKGROUND = 0.7
WIRE = 0.45


def scene(wire_row=80, size=160):
    """Flat background with a 3 px wide wire entering from the left edge (columns 6-99)."""
    gray = np.full((size, size), BACKGROUND, dtype=np.float32)
    if wire_row is not None:
        gray[wire_row:wire_row + 3, 6:100] = WIRE
    return gray


def wire_region(wire_row=80):
    mask = np.zeros((160, 160), dtype=bool)
    mask[wire_row:wire_row + 3, 6:100] = True
    return mask


def raw_case(wire_row=80, marking=(117, 37, 123, 43), label=1):
    """A raw-reader-shaped case: marked RGB goal, unmarked goal, six L frames."""
    goal_raw = to_image(scene(wire_row))
    goal = goal_raw.convert("RGB")
    goal.paste((255, 0, 0), marking)
    left, top, right, bottom = marking
    return {"goal": goal, "goal_raw": goal_raw,
            "goal_xy": [(left + right - 1) / 2, (top + bottom - 1) / 2],
            "history": [to_image(scene(wire_row)) for _ in range(6)],
            "depth_relative_mm": [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            "history_offsets_s": [-4.0, -3.2, -2.4, -1.6, -0.8, 0.0],
            "label": label, "episode": "e0", "case_id": "c{}".format(wire_row)}


class ColourTests(unittest.TestCase):
    def test_gray_delta_keeps_colour_and_mode(self):
        rgb = np.zeros((4, 4, 3), dtype=np.float32)
        rgb[...] = [0.8, 0.4, 0.4]
        out = apply_gray_delta(to_image(rgb), np.full((4, 4), -0.2, dtype=np.float32))
        self.assertEqual(out.mode, "RGB")
        np.testing.assert_allclose(rgb_array(out)[0, 0], [0.6, 0.2, 0.2], atol=1 / 255)
        gray = apply_gray_delta(to_image(np.full((4, 4), 0.4)), np.full((4, 4), 0.2))
        self.assertEqual(gray.mode, "L")
        np.testing.assert_allclose(gray_array(gray), 0.6, atol=1 / 255)
        with self.assertRaises(ValueError):
            apply_gray_delta(to_image(rgb), np.zeros((3, 3)))


class WireEditTests(unittest.TestCase):
    def test_fade_and_darken(self):
        gray, wire = scene(), wire_region()
        rng = np.random.default_rng(0)
        removed = wire_edit_gray(gray, wire, "fade", rng)
        self.assertAlmostEqual(float(removed[wire].mean()), BACKGROUND, delta=0.01)
        np.testing.assert_array_equal(removed[~wire], gray[~wire])
        half = wire_edit_gray(gray, wire, "fade", rng, strength=0.5)
        self.assertAlmostEqual(float(half[81, 50]), (WIRE + BACKGROUND) / 2, delta=0.01)
        darker = wire_edit_gray(gray, wire, "darken", rng)
        self.assertAlmostEqual(float(darker[81, 50]), 2 * WIRE - BACKGROUND, places=4)
        with self.assertRaises(ValueError):
            wire_edit_gray(gray, wire, "remove", rng)
        with self.assertRaises(ValueError):
            wire_edit_gray(gray, wire, "fade", rng, strength=-1.0)

    def test_case_edit_reaches_goal_and_spares_the_marking(self):
        # The marking sits on the wire, so the guard matters.
        case = raw_case(marking=(60, 78, 66, 85))
        structures = case_structures(case, margin=5)
        edited = edit_case_wire(case, structures, "fade", seed=1)
        for image in edited["history"] + [edited["goal_raw"]]:
            self.assertAlmostEqual(float(gray_array(image)[81, 20:50].mean()), BACKGROUND,
                                   delta=0.02)
        goal, edited_goal = rgb_array(case["goal"]), rgb_array(edited["goal"])
        self.assertAlmostEqual(float(gray_array(edited["goal"])[81, 20:50].mean()), BACKGROUND,
                               delta=0.02)
        np.testing.assert_array_equal(edited_goal[78:85, 60:66], goal[78:85, 60:66])
        np.testing.assert_array_equal(edited_goal[81, 57:69], goal[81, 57:69])
        self.assertEqual(edited["history"][0].mode, case["history"][0].mode)
        self.assertEqual(edited["label"], case["label"])


class TransplantTests(unittest.TestCase):
    def test_donors_share_the_episode_and_prefer_the_other_label(self):
        episodes = ["a", "a", "b", "c", "c", "c"]
        labels = [0, 1, 0, 0, 0, 1]
        donors = same_episode_donors(episodes, labels, seed=4)
        self.assertEqual(donors, same_episode_donors(episodes, labels, seed=4))
        self.assertEqual(donors[0], 1)
        self.assertIsNone(donors[2])
        self.assertEqual(donors[3], 5)
        self.assertIn(donors[5], (3, 4))
        for case, donor in enumerate(donors):
            if donor is not None:
                self.assertNotEqual(case, donor)
                self.assertEqual(episodes[case], episodes[donor])

    def test_transplant_moves_the_wire_in_all_seven_images(self):
        case, donor = raw_case(wire_row=40), raw_case(wire_row=110, label=0)
        structures = case_structures(case, margin=5)
        donor_structures = case_structures(donor, margin=5)
        out = transplant_case_wire(case, structures, donor, donor_structures, seed=2)
        for image in out["history"] + [out["goal_raw"], out["goal"]]:
            gray = gray_array(image)
            self.assertAlmostEqual(float(gray[111, 30:80].mean()), WIRE, delta=0.03)
            self.assertAlmostEqual(float(gray[41, 30:80].mean()), BACKGROUND, delta=0.02)
        np.testing.assert_array_equal(rgb_array(out["goal"])[38:42, 118:122],
                                      rgb_array(case["goal"])[38:42, 118:122])
        self.assertEqual(out["label"], 1)

    def test_transplant_needs_one_view(self):
        case = raw_case()
        small = dict(case, goal_raw=case["goal_raw"].resize((80, 80)))
        with self.assertRaises(ValueError):
            transplant_case_wire(case, None, small, None)


class MarkingTests(unittest.TestCase):
    def setUp(self):
        # An L-shaped 7 px vessel: along row 23 from x = 10 to the corner, then down x = 86.
        self.vessels = np.zeros((120, 120), dtype=bool)
        self.vessels[20:27, 10:90] = True
        self.vessels[20:100, 83:90] = True

    def test_targets_lie_the_right_distance_along_the_vessel(self):
        start, targets = vessel_path_targets(self.vessels, (14.0, 23.0), 100)
        self.assertEqual(start, (14, 23))
        self.assertTrue(targets)
        seed = np.zeros_like(self.vessels)
        seed[23, 14] = True
        along = geodesic_distance(self.vessels, seed)
        for x, y in targets:
            self.assertTrue(self.vessels[y, x])
            self.assertLessEqual(abs(along[y, x] - 100), 10)
            self.assertGreater(y, 35)
            self.assertLess(math.hypot(x - 14, y - 23), 95)
        self.assertEqual(vessel_path_targets(self.vessels, (14.0, 110.0), 100), (None, []))

    def test_marking_moves_along_the_vessel(self):
        goal_raw = to_image(np.full((120, 120), BACKGROUND, dtype=np.float32))
        goal = goal_raw.convert("RGB")
        goal.paste((255, 0, 0), (11, 20, 17, 26))
        case = {"goal": goal, "goal_raw": goal_raw, "goal_xy": [14.0, 23.0], "label": 1}
        edited, info = move_marking_along_vessel(case, self.vessels, 60, random.Random(0))
        dx, dy = info["offset"]
        self.assertEqual(edited["goal_xy"], [14.0 + dx, 23.0 + dy])
        x, y = (int(value) for value in edited["goal_xy"])
        self.assertTrue(self.vessels[y, x])
        np.testing.assert_allclose(rgb_array(edited["goal"])[y, x], [1.0, 0.0, 0.0])
        self.assertIs(edited["goal_raw"], goal_raw)
        self.assertEqual(case["goal_xy"], [14.0, 23.0])
        none, reason = move_marking_along_vessel(case, self.vessels, 1000, random.Random(0))
        self.assertIsNone(none)
        self.assertIn("along the vessel", reason)


class OcclusionTests(unittest.TestCase):
    def test_boxes_cover_every_pixel(self):
        for patch, stride in ((40, 30), (40, 40), (96, 48)):
            width, height = (100, 60) if patch == 40 else (300, 200)
            covered = np.zeros((height, width), dtype=int)
            for left, top, right, bottom in occlusion_boxes((width, height), patch, stride):
                self.assertEqual((right - left, bottom - top), (patch, patch))
                covered[top:bottom, left:right] += 1
            self.assertTrue((covered > 0).all())
        self.assertEqual(len(occlusion_boxes((100, 60), 40, 30)), 3 * 2)
        with self.assertRaises(ValueError):
            occlusion_boxes((100, 60), 40, 50)
        with self.assertRaises(ValueError):
            occlusion_boxes((100, 60), 80, 10)
        self.assertEqual(centered_box((100, 60), (95, 5), 40), (60, 0, 100, 40))
        self.assertEqual(centered_box((100, 60), (50, 30), 40), (30, 10, 70, 50))

    def test_soft_window(self):
        window = soft_window(20, 30, 5)
        self.assertEqual(float(window[10, 15]), 1.0)
        self.assertLess(float(window[0, 0]), 0.05)
        np.testing.assert_allclose(window, window[::-1, ::-1], atol=1e-6)
        np.testing.assert_array_equal(soft_window(4, 4, 0), np.ones((4, 4)))

    def test_occlude_hides_wire_and_marking_inside_the_box_only(self):
        case = raw_case(marking=(60, 78, 66, 85))
        box = (40, 50, 104, 114)
        out = gray_array(occlude(case["goal_raw"], box, np.random.default_rng(0), feather=8))
        self.assertGreater(float(out[81, 72]), 0.6)
        np.testing.assert_array_equal(out[10], gray_array(case["goal_raw"])[10])
        again = gray_array(occlude(case["goal_raw"], box, np.random.default_rng(0), feather=8))
        np.testing.assert_array_equal(out, again)
        marked = rgb_array(occlude(case["goal"], box, np.random.default_rng(0), feather=8,
                                   reference=case["goal_raw"]))
        self.assertLess(abs(float(marked[81, 63, 0] - marked[81, 63, 1])), 0.05)
        with self.assertRaises(ValueError):
            occlude(case["goal_raw"], (150, 0, 170, 20), np.random.default_rng(0))

    def test_occlude_case_changes_all_seven_images_in_the_box(self):
        case = raw_case()
        box = (40, 50, 104, 114)
        out = occlude_case(case, box, seed=3, feather=8)
        for key in ("goal", "goal_raw"):
            before, after = gray_array(case[key]), gray_array(out[key])
            self.assertGreater(float(after[81, 72] - before[81, 72]), 0.1)
            np.testing.assert_array_equal(after[10], before[10])
        for before, after in zip(case["history"], out["history"]):
            self.assertGreater(float(gray_array(after)[81, 72] - gray_array(before)[81, 72]), 0.1)
        np.testing.assert_array_equal(gray_array(out["goal"])[60:100, 60:90],
                                      gray_array(out["goal_raw"])[60:100, 60:90])


class ControlTests(unittest.TestCase):
    def test_center_matches_the_goal_distance_to_the_wire(self):
        wire = np.zeros((100, 100), dtype=bool)
        wire[:, 10] = True
        center, distance = distance_matched_center(wire, (40.0, 50.0), random.Random(0),
                                                   min_separation=30, tolerance=4)
        self.assertEqual(distance, 30.0)
        x, y = center
        self.assertLessEqual(abs(abs(x - 10) - 30), 4)
        self.assertGreaterEqual(math.hypot(x - 40, y - 50), 30)
        self.assertEqual(distance_matched_center(wire, (40.0, 50.0), random.Random(0),
                                                 min_separation=500), (None, 30.0))
        ignore = np.zeros_like(wire)
        ignore[:, :50] = True
        center, _ = distance_matched_center(wire, (40.0, 50.0), random.Random(0),
                                            min_separation=30, tolerance=4, ignore=ignore,
                                            border=5)
        self.assertIsNone(center)
        with self.assertRaises(ValueError):
            distance_matched_center(np.zeros_like(wire), (40.0, 50.0), random.Random(0),
                                    min_separation=10)


if __name__ == "__main__":
    unittest.main()

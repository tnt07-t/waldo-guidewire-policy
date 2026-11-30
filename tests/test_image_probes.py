"""Invented-input checks for guidewire/diagnostics/image_probes.py (no real images)."""

import math
import random
import unittest

import numpy as np
import torch
from PIL import Image

from guidewire.diagnostics.image_probes import (
    adjust_contrast, adjust_gamma, affine_matrix, annotation_mask, augment_case,
    autocontrast, balanced_accuracy, black_tophat, blur_box, control_offsets,
    cross_episode_donors, edit_structure, encode_cases, equalize, fit_head,
    flatten_background, gray_array, grid_boxes, keep_mask, keep_window, map_point,
    matched_controls, move_annotation, nearest_mask_point, nearest_neighbor_context,
    offset_map, predict_advance, prediction_change, probe_offsets, remove_masked,
    rgb_array, roc_auc, sample_augmentation, sensitivity_ratio, shift, swap_goal,
    to_image, transplant_wire, vessel_mask, wire_mask,
)

BACKGROUND = 0.7
WIRE = 0.5      # 3 px wide horizontal wire, rows 60-62, columns 50-109
VESSEL = 0.5    # 15 px wide vertical vessel, columns 20-34


def scene(wire_row=60, vessel=True):
    """128 x 128 gray array: flat background, one wide vessel, one thin wire."""
    gray = np.full((128, 128), BACKGROUND, dtype=np.float32)
    if vessel:
        gray[:, 20:35] = VESSEL
    if wire_row is not None:
        gray[wire_row:wire_row + 3, 50:110] = WIRE
    return gray


def wire_region(wire_row=60):
    mask = np.zeros((128, 128), dtype=bool)
    mask[wire_row:wire_row + 3, 50:110] = True
    return mask


def raw_case(label=1, episode="e0"):
    """A raw-reader-shaped case: marked RGB goal, unmarked goal, six L frames."""
    goal_raw = to_image(scene())
    goal = goal_raw.convert("RGB")
    goal.paste((255, 0, 0), (80, 20, 86, 26))
    return {"goal": goal, "goal_raw": goal_raw, "goal_xy": [82.0, 22.0],
            "history": [to_image(scene()) for _ in range(6)],
            "depth_relative_mm": [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            "history_offsets_s": [-4.0, -3.2, -2.4, -1.6, -0.8, 0.0],
            "label": label, "episode": episode}


class MaskTests(unittest.TestCase):
    def test_tophat_lights_the_wire_not_the_background(self):
        response = black_tophat(scene(), 11)
        self.assertAlmostEqual(float(response[61, 80]), BACKGROUND - WIRE, places=5)
        self.assertAlmostEqual(float(response[100, 80]), 0.0, places=6)
        self.assertGreaterEqual(float(response.min()), 0.0)

    def test_wire_mask_finds_the_wire_and_skips_the_wide_vessel(self):
        mask = wire_mask(scene())
        self.assertTrue(mask[wire_region()].all())
        self.assertFalse(mask[:, 20:35].any())
        self.assertEqual(int(mask.sum()), int(wire_region().sum()))

    def test_flat_image_gives_empty_masks(self):
        flat = np.full((64, 64), 0.5, dtype=np.float32)
        self.assertFalse(wire_mask(flat).any())
        self.assertFalse(vessel_mask(flat).any())

    def test_vessel_mask_finds_the_vessel_and_skips_the_wire(self):
        mask = vessel_mask(scene())
        self.assertTrue(mask[:, 22:33].all())
        self.assertFalse(mask[wire_region()].any())

    def test_vessel_mask_honors_exclude(self):
        exclude = np.zeros((128, 128), dtype=bool)
        exclude[:, 20:28] = True
        self.assertFalse(vessel_mask(scene(), exclude=exclude)[:, 20:28].any())

    def test_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):
            black_tophat(scene(), 10)
        with self.assertRaises(ValueError):
            vessel_mask(scene(), window=11, wire_window=11)
        with self.assertRaises(ValueError):
            wire_mask(scene(), min_contrast=0.0)

    def test_nearest_mask_point(self):
        self.assertEqual(nearest_mask_point(wire_region(), (0, 0)), (50, 60))
        self.assertIsNone(nearest_mask_point(np.zeros((4, 4), dtype=bool), (0, 0)))

    def test_remove_masked_restores_background(self):
        removed = remove_masked(scene(), wire_region(), 11)
        np.testing.assert_allclose(removed[wire_region()], BACKGROUND, atol=1e-6)
        np.testing.assert_array_equal(removed[~wire_region()], scene()[~wire_region()])


class EditTests(unittest.TestCase):
    def setUp(self):
        self.image = to_image(scene())
        self.mask = wire_region()
        self.gray = gray_array(self.image)
        # 8-bit levels after to_image, not the float scene constants.
        self.background = float(self.gray[100, 80])
        self.wire = float(self.gray[61, 80])
        self.depth = self.background - self.wire

    def edited_gray(self, mode, strength=1.0):
        return edit_structure(self.image, self.mask, mode, strength=strength)[..., 0]

    def test_remove_darken_invert_change_only_the_wire(self):
        for mode, expected in (("remove", self.background), ("darken", self.wire - self.depth),
                               ("invert", self.background + self.depth)):
            with self.subTest(mode=mode):
                edited = self.edited_gray(mode)
                np.testing.assert_allclose(edited[self.mask], expected, atol=1e-5)
                np.testing.assert_array_equal(edited[~self.mask], self.gray[~self.mask])

    def test_half_strength_remove_fades(self):
        edited = self.edited_gray("remove", 0.5)
        self.assertAlmostEqual(float(edited[61, 80]), self.wire + self.depth / 2, places=5)

    def test_red_colors_the_wire_only(self):
        edited = edit_structure(self.image, self.mask, "red")
        np.testing.assert_allclose(edited[61, 80], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(edited[100, 80], rgb_array(self.image)[100, 80])

    def test_invalid_edits_rejected(self):
        with self.assertRaises(ValueError):
            edit_structure(self.image, self.mask, "blur")
        with self.assertRaises(ValueError):
            edit_structure(self.image, self.mask, "red", strength=1.5)
        with self.assertRaises(ValueError):
            edit_structure(self.image, self.mask[:10], "remove")

    def test_shift_moves_and_zero_fills(self):
        array = np.arange(12, dtype=float).reshape(3, 4)
        np.testing.assert_array_equal(shift(array, 1, -1),
                                      [[0, 0, 0, 0], [1, 2, 3, 0], [5, 6, 7, 0]])
        np.testing.assert_array_equal(shift(array, 5, 0), np.zeros((3, 4)))

    def test_controls_match_the_edit_and_avoid_the_wire(self):
        original = rgb_array(self.image)
        edited = edit_structure(self.image, self.mask, "remove")
        offsets = control_offsets(self.mask, random.Random(0), count=4, margin=4)
        self.assertEqual(len(offsets), 4)
        self.assertEqual(len(set(offsets)), 4)
        grown = np.zeros_like(self.mask)
        grown[56:67, 46:114] = True
        for control, (dy, dx) in zip(matched_controls(original, edited, offsets), offsets):
            change = control - original
            self.assertFalse(np.abs(change[grown]).any())
            # Same total change unless clipping at 1 bites (it cannot here).
            self.assertAlmostEqual(float(change.sum()), float((edited - original).sum()), places=3)

    def test_no_controls_for_empty_mask_or_no_room(self):
        self.assertEqual(control_offsets(np.zeros((8, 8), bool), random.Random(0), count=2), [])
        full = np.ones((8, 8), dtype=bool)
        self.assertEqual(control_offsets(full, random.Random(0), count=2), [])

    def test_transplant_moves_the_wire(self):
        source, destination = to_image(scene(wire_row=60)), to_image(scene(wire_row=20))
        out = transplant_wire(source, destination)
        self.assertAlmostEqual(float(out[61, 80]), WIRE, places=2)
        self.assertAlmostEqual(float(out[21, 80]), BACKGROUND, places=2)

    def test_keep_window_and_keep_mask(self):
        kept = gray_array(keep_window(self.image, (80, 61), 10, gray=0))
        self.assertAlmostEqual(float(kept[61, 80]), self.gray[61, 80], places=6)
        self.assertEqual(float(kept[10, 10]), 0.0)
        masked = gray_array(keep_mask(self.image, self.mask, gray=255))
        self.assertAlmostEqual(float(masked[61, 80]), self.gray[61, 80], places=6)
        self.assertEqual(float(masked[100, 100]), 1.0)

    def test_blur_box_hides_the_wire_inside_the_box_only(self):
        blurred = gray_array(blur_box(self.image, (70, 50, 90, 74), sigma=4.0))
        self.assertGreater(float(blurred[61, 80]), self.gray[61, 80] + 0.05)
        np.testing.assert_array_equal(blurred[61, 100], self.gray[61, 100])

    def test_grid_boxes(self):
        boxes = grid_boxes((100, 60), 20, 20)
        self.assertEqual(len(boxes), 5 * 3)
        self.assertEqual(boxes[-1], (80, 40, 100, 60))
        with self.assertRaises(ValueError):
            grid_boxes((10, 10), 20, 5)


class ContrastTests(unittest.TestCase):
    def test_edits_keep_mode_and_size(self):
        for image in (to_image(scene()), to_image(scene()).convert("RGB")):
            for edit in (lambda i: adjust_contrast(i, 0.5), lambda i: adjust_gamma(i, 1.5),
                         equalize, autocontrast, flatten_background):
                out = edit(image)
                self.assertEqual((out.mode, out.size), (image.mode, image.size))

    def test_identity_settings(self):
        image = to_image(scene())
        np.testing.assert_array_equal(np.asarray(adjust_contrast(image, 1.0)), np.asarray(image))
        np.testing.assert_array_equal(np.asarray(adjust_gamma(image, 1.0)), np.asarray(image))

    def test_low_contrast_shrinks_the_wire_depth(self):
        image = to_image(scene())
        low = gray_array(adjust_contrast(image, 0.5))
        self.assertLess(float(black_tophat(low, 11)[61, 80]),
                        float(black_tophat(gray_array(image), 11)[61, 80]))

    def test_flatten_removes_a_brightness_ramp(self):
        ramp = np.tile(np.linspace(0.3, 0.9, 128, dtype=np.float32), (128, 1))
        flat = gray_array(flatten_background(to_image(ramp), sigma=20.0))
        self.assertLess(float(flat[64, 20:108].std()), float(ramp[64, 20:108].std()) / 5)


class GoalTests(unittest.TestCase):
    def test_annotation_mask_is_the_marker(self):
        case = raw_case()
        mask = annotation_mask(case["goal"], case["goal_raw"])
        self.assertEqual(int(mask.sum()), 36)
        self.assertTrue(mask[20:26, 80:86].all())

    def test_move_annotation(self):
        case = raw_case()
        moved = rgb_array(move_annotation(case["goal"], case["goal_raw"], 10, 5))
        np.testing.assert_allclose(moved[27, 92], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(moved[21, 81], rgb_array(case["goal_raw"])[21, 81])
        self.assertIsNone(move_annotation(case["goal"], case["goal_raw"], 100, 0))
        with self.assertRaises(ValueError):
            move_annotation(case["goal_raw"], case["goal_raw"], 0, 0)

    def test_donors_come_from_other_episodes_and_are_seeded(self):
        episodes = ["a", "a", "b", "c", "c"]
        donors = cross_episode_donors(episodes, seed=3)
        self.assertEqual(donors, cross_episode_donors(episodes, seed=3))
        for case, donor in enumerate(donors):
            self.assertNotEqual(episodes[case], episodes[donor])
        with self.assertRaises(ValueError):
            cross_episode_donors(["a", "a"])

    def test_swap_goal_keeps_history_and_label(self):
        case, donor = raw_case(label=1), raw_case(label=0)
        donor["goal_xy"] = [1.0, 2.0]
        swapped = swap_goal(case, donor)
        self.assertIs(swapped["goal"], donor["goal"])
        self.assertEqual(swapped["goal_xy"], [1.0, 2.0])
        self.assertIs(swapped["history"], case["history"])
        self.assertEqual(swapped["label"], 1)
        self.assertEqual(case["goal_xy"], [82.0, 22.0])


class AugmentationTests(unittest.TestCase):
    def test_flip_maps_pixel_indices(self):
        matrix = affine_matrix((100, 50), flip=True)
        self.assertEqual(map_point(matrix, (0, 7)), [99.0, 7.0])
        self.assertEqual(map_point(affine_matrix((100, 50)), (3, 4)), [3.0, 4.0])

    def test_goal_xy_follows_the_images(self):
        case = raw_case()
        dot = np.full((128, 128), 0.8, dtype=np.float32)
        dot[49:52, 39:42] = 0.0
        case["history"] = [to_image(dot)] * 6
        case["goal_xy"] = [40.0, 50.0]
        params = sample_augmentation(random.Random(0), photometric=False)
        params.update(flip=True, angle=7.0, shift=(5.0, -3.0))
        out = augment_case(case, params)
        frame = gray_array(out["history"][5])
        ys, xs = np.nonzero(frame < 0.4)
        self.assertAlmostEqual(float(xs.mean()), out["goal_xy"][0], delta=1.0)
        self.assertAlmostEqual(float(ys.mean()), out["goal_xy"][1], delta=1.0)
        self.assertEqual(out["label"], case["label"])
        self.assertEqual(case["goal_xy"], [40.0, 50.0])

    def test_goal_leaving_the_image_returns_none(self):
        params = sample_augmentation(random.Random(0), photometric=False)
        params.update(flip=False, angle=0.0, shift=(500.0, 0.0))
        self.assertIsNone(augment_case(raw_case(), params))

    def test_photometric_and_wire_settings_apply_and_are_seeded(self):
        params = sample_augmentation(random.Random(1), geometric=False, wire=True)
        params.update(wire_mode="remove", wire_strength=1.0, noise=0.0)
        out = augment_case(raw_case(), params)
        self.assertEqual(len(out["history"]), 6)
        first = np.asarray(augment_case(raw_case(), params)["history"][0])
        np.testing.assert_array_equal(np.asarray(out["history"][0]), first)
        self.assertEqual(out["goal_xy"], [82.0, 22.0])
        # The wire is gone, so the frame now matches the wire-free scene's look.
        self.assertFalse(wire_mask(gray_array(out["history"][0])).any())


class ScoreTests(unittest.TestCase):
    def test_balanced_accuracy_and_auc(self):
        labels = np.array([0, 0, 1, 1, 1, 1])
        probability = np.array([0.1, 0.9, 0.8, 0.7, 0.2, 0.6])
        self.assertAlmostEqual(balanced_accuracy(probability, labels), (0.5 + 0.75) / 2)
        # Positives beat negative 0.1 in 4 of 8 pairs and never beat 0.9.
        self.assertAlmostEqual(roc_auc(probability, labels), 0.5)
        self.assertTrue(math.isnan(roc_auc(probability, np.ones(6))))

    def test_prediction_change_of_an_identity_edit(self):
        clean = np.array([[0.2, 0.7, 0.6, 0.4], [0.3, 0.8, 0.4, 0.6]])
        result = prediction_change(clean, clean.copy(), [0, 1, 1, 0], ["a", "b", "c", "d"],
                                   repeats=50)
        self.assertEqual(result["flip_rate"], 0.0)
        self.assertEqual(result["mean_abs_dp"], 0.0)
        self.assertEqual(result["delta_bal_acc"], 0.0)
        self.assertEqual(result["delta_bal_acc_95"], [0.0, 0.0])

    def test_prediction_change_counts_flips(self):
        clean = np.array([[0.2, 0.7, 0.6, 0.4]])
        edited = np.array([[0.8, 0.7, 0.4, 0.4]])
        result = prediction_change(clean, edited, [0, 1, 1, 0], ["a", "b", "c", "d"], repeats=50)
        self.assertEqual(result["flip_rate"], 0.5)
        self.assertAlmostEqual(result["mean_abs_dp"], 0.2)
        self.assertAlmostEqual(result["delta_bal_acc"], 0.5 - 1.0)

    def test_sensitivity_ratio(self):
        base = torch.zeros(4)
        self.assertAlmostEqual(sensitivity_ratio(base, torch.tensor([2.0, 0, 0, 0]),
                                                 [torch.tensor([1.0, 0, 0, 0])]), 2.0)
        self.assertIsNone(sensitivity_ratio(base, base + 1, []))
        self.assertIsNone(sensitivity_ratio(base, base + 1, [base]))

    def test_nearest_neighbor_context(self):
        episodes = ["a", "a", "b", "b", "c", "c"]
        labels = np.array([0, 0, 1, 1, 0, 0])
        features = torch.tensor([[1.0, 0, 0], [0.9, 0.1, 0], [0, 1.0, 0], [0.1, 0.9, 0],
                                 [0, 0, 1.0], [0, 0.1, 0.9]])
        result = nearest_neighbor_context(features, episodes, labels)
        self.assertEqual(result["same_episode"], 1.0)
        self.assertAlmostEqual(result["same_episode_chance"], 1 / 5)
        self.assertAlmostEqual(result["label_chance"], (4 / 6) ** 2 + (2 / 6) ** 2)

    def test_offset_map(self):
        means, counts, edges = offset_map([[-5, -5], [5, 5], [6, 6], [50, 0]], [1.0, 2.0, 4.0, 9.0],
                                          bin_size=10, radius=10)
        self.assertEqual(edges.tolist(), [-10.0, 0.0, 10.0])
        self.assertEqual(means[0, 0], 1.0)
        self.assertEqual(means[1, 1], 3.0)
        self.assertEqual(int(counts.sum()), 3)
        self.assertTrue(math.isnan(means[0, 1]))

    def test_offset_probe_finds_a_linear_offset(self):
        rng = np.random.default_rng(0)
        offsets = rng.uniform(-100, 100, size=(40, 2))
        x = np.hstack([offsets, rng.normal(size=(40, 6))]) + rng.normal(scale=0.1, size=(40, 8))
        groups = np.repeat(np.arange(10), 4)
        result = probe_offsets(x, offsets, groups, shuffles=3)
        self.assertLess(result["probe_px"], result["mean_offset_px"] / 5)
        self.assertLess(result["probe_px"], result["shuffled_px"] / 5)
        self.assertGreater(result["distance_spearman"], 0.8)


class HarnessTests(unittest.TestCase):
    class MeanPrepare:
        """Stand-in preparation: each image -> [3, 4, 4] filled with its mean gray."""

        def tensor(self, image):
            return torch.full((3, 4, 4), float(gray_array(image).mean()))

        def prepare_case(self, case):
            return {"history": torch.stack([self.tensor(i) for i in case["history"]]),
                    "goal": self.tensor(case["goal"])}

    class MeanEncoder(torch.nn.Module):
        def forward(self, images):
            return images.mean(dim=(-1, -2)).repeat_interleave(171, dim=-1)[..., :512]

    def test_encode_cases_applies_edits_in_order(self):
        cases = [raw_case(label=index % 2) for index in range(3)]

        def darken_case(case, index):
            return dict(case, history=[to_image(np.full((8, 8), index / 10.0))] * 6)

        features = encode_cases(self.MeanEncoder(), cases, self.MeanPrepare(), device="cpu",
                                edit=darken_case, batch_size=2, num_workers=0)
        self.assertEqual(tuple(features["history"].shape), (3, 6, 512))
        self.assertEqual(features["index"].tolist(), [0, 1, 2])
        self.assertEqual(features["label"].tolist(), [0, 1, 0])
        np.testing.assert_allclose(features["history"][:, 0, 0].numpy(), [0.0, 0.1, 0.2],
                                   atol=1 / 255)

    def test_fit_head_and_predict(self):
        generator = torch.Generator().manual_seed(0)

        def features(n):
            return {"history": torch.rand(n, 6, 512, generator=generator),
                    "goal": torch.rand(n, 512, generator=generator),
                    "depth": torch.rand(n, 6, generator=generator),
                    "offsets": torch.rand(n, 6, generator=generator),
                    "label": torch.arange(n) % 2}

        train, validation = features(12), features(6)
        model, rows = fit_head(train, validation, seed=0, device="cpu", epochs=2)
        self.assertEqual(len(rows), 2)
        probability = predict_advance([model, model], validation, device="cpu")
        self.assertEqual(probability.shape, (2, 6))
        self.assertTrue(((probability >= 0) & (probability <= 1)).all())
        again, _ = fit_head(train, validation, seed=0, device="cpu", epochs=2)
        np.testing.assert_allclose(predict_advance([again], validation, device="cpu")[0],
                                   probability[0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()

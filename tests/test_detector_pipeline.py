"""Invented-input checks for the dual-detector pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from guidewire.nnunet.export import write_image_channels
from guidewire.geometry.descriptors import case_geometry
from guidewire.pipeline.detect import (
    case_wire_masks,
    heuristic_detection,
    heuristic_history_masks,
    history_stages,
    localization_against_marks,
    nnunet_detection,
    resolve_missing_tip,
    tip_from_mask,
)
from guidewire.pipeline.features import BASE_GEOMETRY_NAMES, GEOMETRY_NAMES, case_geometry_features, geometry_vector
from guidewire.pipeline.features import GEOMETRY_NAMES, geometry_vector
from guidewire.pipeline.evaluate import _heuristic_case, map_cases, stop_case_workers
from guidewire.pipeline.nnunet_infer import (
    check_dataset_503_channels,
    fold_for_episode,
    read_mask,
)


def _wire_frame(column):
    """A 48 x 48 gray frame with a dark vertical 3-pixel line ending at row 30."""
    frame = np.full((48, 48), 120, dtype=np.uint8)
    frame[8:30, column:column + 3] = 40
    return frame


class DetectorPipelineTests(unittest.TestCase):
    def test_empty_mask_is_explicit_and_uses_shared_fallback(self):
        empty = np.zeros((40, 50), dtype=bool)
        detection = nnunet_detection(empty)
        self.assertIsNone(detection.tip_xy)
        self.assertIsNone(detection.centroid_xy)
        self.assertTrue(detection.missing_tip)
        self.assertEqual(detection.fallback, "frame_center")
        self.assertEqual(detection.resolved_xy, (25.0, 20.0))
        self.assertIn("empty mask", detection.flags)

    def test_mask_tip_is_the_end_farther_from_the_border(self):
        mask = np.zeros((40, 60), dtype=bool)
        mask[20, 2:40] = True
        tip, other, kind = tip_from_mask(mask)
        self.assertEqual(kind, "border")
        self.assertEqual(tip, (39, 20))
        self.assertEqual(other, (2, 20))
        detection = nnunet_detection(mask)
        self.assertEqual(detection.tip_xy, (39, 20))
        self.assertFalse(detection.missing_tip)
        self.assertIsNotNone(detection.centroid_xy)

    def test_missing_tip_fallback_matches_across_detectors(self):
        centroid = (10.0, 12.0)
        resolved, missing, fallback = resolve_missing_tip(None, centroid, (40, 50))
        self.assertTrue(missing)
        self.assertEqual(fallback, "centroid")
        self.assertEqual(resolved, centroid)
        resolved, missing, fallback = resolve_missing_tip(None, None, (40, 50))
        self.assertEqual(fallback, "frame_center")
        self.assertEqual(resolved, (25.0, 20.0))

    def test_wrong_end_and_localization_error(self):
        mask = np.zeros((40, 60), dtype=bool)
        mask[20, 2:40] = True
        detection = nnunet_detection(mask)
        # Hand tip is the border end, opposite the predicted distal end.
        row = localization_against_marks(detection, [(39.0, 20.0), (2.0, 20.0)])
        self.assertTrue(row["wrong_end"])
        self.assertGreater(row["localization_error_px"], 30)
        aligned = localization_against_marks(detection, [(2.0, 20.0), (39.0, 20.0)])
        self.assertFalse(aligned["wrong_end"])
        self.assertAlmostEqual(aligned["localization_error_px"], 0.0)

    def test_geometry_vector_keeps_centroid_separate(self):
        geometry = {
            "frame_size": (60, 40),
            "goal_xy": (30.0, 20.0),
            "resolved_xy": (39.0, 20.0),
            "centroid_xy": (20.0, 20.0),
            "missing_tip": False,
            "mask_area": 0.1,
            "route_found": False,
            "route_length": 0.0,
            "angle_degrees": None,
        }
        vector = geometry_vector(geometry)
        self.assertEqual(len(vector), len(BASE_GEOMETRY_NAMES))
        self.assertEqual(GEOMETRY_NAMES[3:5], ("centroid_x", "centroid_y"))
        self.assertIn("series_route_latest", GEOMETRY_NAMES)
        self.assertNotEqual(vector[1], vector[3])

    def test_dataset_503_channel_order_and_writer(self):
        frame = Image.fromarray(np.full((32, 32), 80, dtype=np.uint8)).convert("RGB")
        with tempfile.TemporaryDirectory() as tmp:
            write_image_channels(frame, None, tmp, "case_1", extra_tophat=True)
            self.assertTrue((Path(tmp) / "case_1_0000.png").is_file())
            self.assertTrue((Path(tmp) / "case_1_0001.png").is_file())
            model = Path(tmp) / "model"
            model.mkdir()
            (model / "dataset.json").write_text(json.dumps({
                "channel_names": {"0": "cleaned_gray", "1": "tophat_7px"}
            }))
            self.assertEqual(check_dataset_503_channels(model), ("cleaned_gray", "tophat_7px"))
            (model / "dataset.json").write_text(json.dumps({
                "channel_names": {"0": "tophat_7px", "1": "cleaned_gray"}
            }))
            with self.assertRaises(ValueError):
                check_dataset_503_channels(model)

    def test_out_of_fold_assignment(self):
        splits = [
            {"train": ["case_2"], "val": ["case_1"]},
            {"train": ["case_1"], "val": ["case_2"]},
        ]
        mapping = {"case_1": "epA", "case_2": "epB"}
        self.assertEqual(fold_for_episode("epA", splits, mapping, [0, 1]), 0)
        self.assertEqual(fold_for_episode("epB", splits, mapping, [0, 1]), 1)
        self.assertIsNone(fold_for_episode("epZ", splits, mapping, [0, 1]))

    def test_cached_mask_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case_1.png"
            mask = np.zeros((16, 18), dtype=np.uint8)
            mask[4:7, 3:12] = 1
            Image.fromarray(mask).save(path)
            loaded = read_mask(path, (16, 18))
            self.assertEqual(int(loaded.sum()), 27)

    def test_detector_masks_feed_geometry_transformer_series(self):
        frames = [Image.fromarray(np.full((48, 48), 90, dtype=np.uint8)).convert("RGB")
                  for _ in range(6)]
        goal = Image.fromarray(np.full((48, 48), 100, dtype=np.uint8)).convert("RGB")
        history_masks = heuristic_history_masks(frames, device="cpu")
        self.assertEqual(len(history_masks), 6)
        masks = case_wire_masks(history_masks, (48, 48))
        geometry = case_geometry(
            [goal, *frames], (24.0, 24.0), [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0],
            device="cpu", wire_masks=masks,
        )
        self.assertEqual(geometry["series"].shape, (6, 6))
        detection = heuristic_detection(frames, [0, 0, 0, 0, 0, 0], device="cpu")
        case = {
            "goal_raw": goal,
            "goal_xy": [24.0, 24.0],
            "history": frames,
            "depth_relative_mm": [0, 0, 0, 0, 0, 0],
            "history_offsets_s": [0, 0, 0, 0, 0, 0],
        }
        _geometry, vector = case_geometry_features(
            case, detection, history_masks=history_masks, device="cpu"
        )
        self.assertEqual(len(vector), len(GEOMETRY_NAMES))
        self.assertTrue(np.isfinite(vector).all())

    def test_shared_stages_match_separate_detection_and_masks(self):
        frames = [Image.fromarray(_wire_frame(column)).convert("RGB") for column in range(20, 26)]
        depths = [0, 1, 2, 3, 4, 5]
        stages = history_stages(frames, device="cpu")
        shared = heuristic_detection(frames, depths, stages=stages)
        separate = heuristic_detection(frames, depths, device="cpu")
        self.assertEqual(shared.tip_xy, separate.tip_xy)
        np.testing.assert_array_equal(shared.mask, separate.mask)
        for left, right in zip(heuristic_history_masks(frames, stages=stages),
                               heuristic_history_masks(frames, device="cpu")):
            np.testing.assert_array_equal(left, right)

    def test_parallel_geometry_matches_serial_in_case_order(self):
        goal = Image.fromarray(np.full((48, 48), 100, dtype=np.uint8)).convert("RGB")
        cases = [{
            "goal_raw": goal,
            "goal_xy": [24.0, 24.0],
            "history": [Image.fromarray(_wire_frame(start + step)).convert("RGB") for step in range(6)],
            "depth_relative_mm": [0, 1, 2, 3, 4, 5],
            "history_offsets_s": [0, 1, 2, 3, 4, 5],
        } for start in (12, 18, 24)]
        serial = map_cases(_heuristic_case, cases, static_mask=None, device="cpu", workers=1)
        self.addCleanup(stop_case_workers)
        parallel = map_cases(_heuristic_case, cases, static_mask=None, device="cpu", workers=2)
        for (left, left_detection), (right, right_detection) in zip(serial, parallel):
            np.testing.assert_array_equal(left, right)
            self.assertEqual(left_detection.tip_xy, right_detection.tip_xy)

    def test_heuristic_empty_history_uses_same_fallback(self):
        frames = [Image.fromarray(np.full((48, 48), 120, dtype=np.uint8)).convert("RGB")
                  for _ in range(6)]
        detection = heuristic_detection(frames, [0, 0, 0, 0, 0, 0], device="cpu")
        self.assertTrue(detection.missing_tip)
        self.assertIn(detection.fallback, ("centroid", "frame_center"))
        self.assertEqual(len(detection.resolved_xy), 2)


if __name__ == "__main__":
    unittest.main()

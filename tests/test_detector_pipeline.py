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
    localization_against_marks,
    nnunet_detection,
    resolve_missing_tip,
    tip_from_mask,
)
from guidewire.pipeline.features import BASE_GEOMETRY_NAMES, GEOMETRY_NAMES, case_geometry_features, geometry_vector
from guidewire.pipeline.features import GEOMETRY_NAMES, geometry_vector
from guidewire.pipeline.nnunet_infer import (
    check_dataset_503_channels,
    fold_for_episode,
    read_mask,
)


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

    def test_in_process_nnunet_inputs_match_the_written_channels(self):
        from PIL import ImageDraw
        from guidewire.pipeline.nnunet_infer import dataset_503_inputs

        frames = []
        for step in range(3):
            image = Image.new("L", (420, 360), 190)
            draw = ImageDraw.Draw(image)
            draw.line([(109, 105), (245, 105), (270, 164), (360, 164)], fill=100, width=12)
            draw.line([(0, 105), (96 + 2 * step, 105)], fill=35, width=3)
            frames.append(image.convert("RGB"))
        static = np.zeros((360, 420), dtype=bool)
        static[300:340, 20:90] = True
        inputs = dataset_503_inputs(frames, static, "cpu")
        self.assertEqual(inputs.shape, (3, 2, 1, 360, 420))
        with tempfile.TemporaryDirectory() as tmp:
            for index, frame in enumerate(frames):
                write_image_channels(frame, static, tmp, f"f{index}", extra_tophat=True)
                for channel in range(2):
                    written = np.asarray(Image.open(Path(tmp) / f"f{index}_000{channel}.png"), dtype=np.float32)
                    # Float32 filter rounding can move a level by one.
                    difference = np.abs(inputs[index, channel, 0] - written)
                    self.assertLessEqual(float(difference.max()), 1.0)
                    self.assertLess(float((difference > 0).mean()), 0.001)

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

    def test_heuristic_empty_history_uses_same_fallback(self):
        frames = [Image.fromarray(np.full((48, 48), 120, dtype=np.uint8)).convert("RGB")
                  for _ in range(6)]
        detection = heuristic_detection(frames, [0, 0, 0, 0, 0, 0], device="cpu")
        self.assertTrue(detection.missing_tip)
        self.assertIn(detection.fallback, ("centroid", "frame_center"))
        self.assertEqual(len(detection.resolved_xy), 2)


if __name__ == "__main__":
    unittest.main()

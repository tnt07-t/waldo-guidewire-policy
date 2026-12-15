"""Invented-input checks for the dual-detector pipeline."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from guidewire.nnunet.export import write_image_channels
from guidewire.data.preprocessing import DINOv2Preprocessor
from guidewire.encoders.cnn import FrameEncoder
from guidewire.geometry.descriptors import case_geometry, case_series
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
from guidewire.pipeline.features import METADATA_NAMES, decision_features, encode_crop_case
from guidewire.pipeline.evaluate import (
    GeometryHead, _heuristic_case, benchmark_cases, benchmark_positions, decide_crop_only, evaluate_arm,
    map_cases, matched_timing, stop_case_workers, time_decisions, time_inference,
)
from guidewire.pipeline.latency import main as latency_main
from guidewire.pipeline.latency import overlap_matches_sequential, synthetic_case, synthetic_static_mask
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


def _vessel_case(shift=0):
    """A wire entering a bent vessel that leads to the goal, with the wire advancing over the history."""
    def frame(step):
        image = Image.new("L", (420, 360), 190)
        draw = ImageDraw.Draw(image)
        draw.line([(109, 105 + shift), (245, 105 + shift), (270, 164), (360, 164)], fill=100, width=12, joint="curve")
        draw.line([(0, 105 + shift), (96 + 2 * step, 105 + shift)], fill=35, width=3)
        return image.convert("RGB")

    return {
        "goal": frame(6), "goal_raw": frame(6), "goal_xy": [355.5, 164.5],
        "history": [frame(step) for step in range(6)],
        "depth_relative_mm": [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0],
        "history_offsets_s": [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0],
    }


class DetectorPipelineTests(unittest.TestCase):
    def test_decision_features_match_the_separate_stages(self):
        torch.manual_seed(0)
        encoder = FrameEncoder(pretrained=False).eval()
        prepare = DINOv2Preprocessor(size=518, wire_localization=True, crop_size=256)
        static = np.zeros((360, 420), dtype=bool)
        static[300:340, 20:90] = True
        prepare.static_mask = static
        case = _vessel_case()
        stages = history_stages(case["history"], static_mask=static)
        detection = heuristic_detection(case["history"], case["depth_relative_mm"], stages=stages)
        masks = heuristic_history_masks(case["history"], stages=stages)
        geometry, vector = case_geometry_features(case, detection, history_masks=masks, static_mask=static)
        goal, latest = encode_crop_case(case, prepare, encoder, "cpu")
        self.assertTrue(geometry["route_found"])

        fused = decision_features(case, prepare, encoder)
        self.assertEqual(fused["detection"].tip_xy, detection.tip_xy)
        np.testing.assert_array_equal(fused["detection"].mask, detection.mask)
        self.assertEqual(fused["geometry"], geometry)
        np.testing.assert_allclose(fused["vector"], vector, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(fused["goal"], goal, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(fused["latest"], latest, rtol=1e-4, atol=1e-5)

        # Another detector's masks steer the geometry while the heuristic wire still places the crop.
        other = decision_features(case, prepare, encoder, wire_detector=lambda _case: (detection, masks))
        np.testing.assert_allclose(other["vector"], vector, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(other["goal"], goal, rtol=1e-4, atol=1e-5)

    def test_series_alone_matches_the_case_geometry(self):
        case = _vessel_case()
        masks = case_wire_masks(heuristic_history_masks(case["history"]), (360, 420))
        arguments = ([case["goal_raw"], *case["history"]], case["goal_xy"],
                     case["depth_relative_mm"], case["history_offsets_s"])
        np.testing.assert_array_equal(case_series(*arguments, wire_masks=masks),
                                      case_geometry(*arguments, wire_masks=masks)["series"])

    def test_benchmark_reports_the_slowest_case_by_stage(self):
        torch.manual_seed(0)
        encoder = FrameEncoder(pretrained=False).eval()
        prepare = DINOv2Preprocessor(size=518, wire_localization=True, crop_size=256)
        prepare.static_mask = np.zeros((360, 420), dtype=bool)
        head = GeometryHead(extra_dim=len(GEOMETRY_NAMES) + len(METADATA_NAMES)).eval()
        cases = [_vessel_case(shift) for shift in (0, 4, 8)]
        self.assertEqual(len(benchmark_cases(cases * 10)), 16)
        timing = time_inference(benchmark_cases(cases), prepare, encoder, head, "cpu", repeats=1, warmups=1)
        self.assertEqual(timing["cases"], 3)
        self.assertGreaterEqual(timing["milliseconds_max"], timing["milliseconds_median"])
        self.assertEqual(len(timing["case_milliseconds_median"]), 3)
        self.assertIn(timing["action"], ("ADVANCE", "RETRACT"))
        for stage in ("scan", "refill", "wire_filters", "wire_pieces", "wire_recurrence", "vessels", "detection", "history_masks",
                      "goal_route", "route", "wire_series", "series", "crop_resize", "encoder", "head"):
            self.assertIn(stage, timing["slowest_case_stage_milliseconds"])
        finished = timing["median_case_finished_milliseconds"]
        self.assertEqual(set(finished), set(timing["slowest_case_stage_milliseconds"]))
        # The head reads every other stage, so it finishes last.
        self.assertEqual(max(finished.values()), finished["head"])

    def test_overlapped_stages_give_the_sequential_features(self):
        torch.manual_seed(0)
        encoder = FrameEncoder(pretrained=False).eval()
        size = (420, 360)
        prepare = DINOv2Preprocessor(size=518, wire_localization=True, crop_size=256)
        prepare.static_mask = synthetic_static_mask(size)
        for seed in range(3):
            case = synthetic_case(seed, size)
            with self.subTest(seed=seed):
                self.assertTrue(overlap_matches_sequential(case, prepare, encoder, "cpu"))
        self.assertTrue(decision_features(synthetic_case(0, size), prepare, encoder)["geometry"]["route_found"])
        # A stage that fails on its thread fails the decision.
        broken = dict(synthetic_case(0, size), goal_xy=None)
        with self.assertRaises((TypeError, ValueError, IndexError)):
            decision_features(broken, prepare, encoder)

    def test_latency_command_times_invented_frames(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            timing = latency_main(["--synthetic", "--synthetic-size", "420", "360", "--device", "cpu",
                                   "--cases", "2", "--repeats", "1", "--warmups", "1"])
        self.assertEqual(json.loads(printed.getvalue())["timing"]["heuristic"], timing)
        self.assertEqual(timing["cases"], 2)
        self.assertTrue(timing["overlap_matches_sequential"])
        self.assertFalse(timing["missing_tip"])
        self.assertEqual(timing["frames"], "synthetic")
        self.assertGreaterEqual(timing["host"]["worker_threads"], 1)
        for name in ("marked_pixels", "strong_pixels", "marked_pieces", "thin_pixels", "recurring_pixels",
                     "marked_box_share", "thin_box_share"):
            self.assertEqual(len(timing["slowest_case_wire_counts"][name]), 6)
        self.assertGreater(min(timing["slowest_case_wire_counts"]["thin_pixels"]), 0)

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
        from guidewire.pipeline.nnunet_infer import dataset_503_inputs

        case = _vessel_case()
        static = np.zeros((360, 420), dtype=bool)
        static[300:340, 20:90] = True
        inputs = dataset_503_inputs(case["history"][:3], static, "cpu")
        self.assertEqual(inputs.shape, (3, 2, 1, 360, 420))
        with tempfile.TemporaryDirectory() as tmp:
            for index, frame in enumerate(case["history"][:3]):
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

    def test_selected_arm_is_scored_on_test_without_choosing_by_it(self):
        rng = np.random.default_rng(0)

        def part(count, offset):
            labels = np.arange(count) % 2
            return ({"goal": rng.normal(size=(count, 512)).astype(np.float32),
                     "latest": (rng.normal(size=(count, 512)) + labels[:, None]).astype(np.float32),
                     "metadata": rng.normal(size=(count, 12)).astype(np.float32),
                     "y": labels, "episode": np.asarray([f"e{offset + i}" for i in range(count)])},
                    {"geometry": rng.normal(size=(count, len(GEOMETRY_NAMES))).astype(np.float32)})

        (train_crop, train_geo), (val_crop, val_geo), (test_crop, test_geo) = part(24, 0), part(8, 100), part(6, 200)
        report, selected = evaluate_arm("heuristic_crop_geometry", train_crop, val_crop, train_geo, val_geo,
                                        seeds=[0, 1], epochs=2, patience=1, device="cpu",
                                        test_crop=test_crop, test_geo=test_geo)
        best = max(report["runs"], key=lambda run: run["validation"]["balanced_accuracy"])
        self.assertEqual(report["selected_seed"], best["seed"])
        self.assertEqual(report["test"], best["test"])
        self.assertEqual(report["test"]["n"], 6)
        self.assertAlmostEqual(report["test_balanced_accuracy_mean"],
                               np.mean([run["test"]["balanced_accuracy"] for run in report["runs"]]))
        self.assertTrue(all("head" not in run and "test_probability" not in run for run in report["runs"]))
        self.assertEqual(selected["test_probability"].shape, (6,))
        json.dumps(report, allow_nan=False, default=float)

    def test_timed_decisions_are_checked_against_the_scored_predictions(self):
        actions = iter([1, 1, 0, 0, 1, 1])
        timing = time_decisions(["a", "b"], lambda case: next(actions), "cpu", repeats=2, warmups=2)
        self.assertEqual((timing["cases"], len(timing["case_milliseconds_median"])), (2, 2))
        self.assertEqual(timing["case_actions"], [0, 1])
        matched = matched_timing(timing, np.array([0.9, 0.2, 0.8]), np.array([1, 2]), "test")
        self.assertEqual((matched["decisions_matching_scored_predictions"], matched["partition"]), (2, "test"))
        self.assertNotIn("case_actions", matched)
        np.testing.assert_array_equal(benchmark_positions(40), np.linspace(0, 39, 16, dtype=int))

    def test_crop_only_decision_matches_the_cached_crop_features(self):
        torch.manual_seed(0)
        encoder = FrameEncoder(pretrained=False).eval()
        prepare = DINOv2Preprocessor(size=518, wire_localization=True, crop_size=256)
        prepare.static_mask = np.zeros((360, 420), dtype=bool)
        head = GeometryHead().eval()
        case = _vessel_case()
        goal, latest = encode_crop_case(case, prepare, encoder, "cpu")
        metadata = torch.tensor(np.stack((case["depth_relative_mm"], case["history_offsets_s"]), -1),
                                dtype=torch.float32)[None]
        with torch.no_grad():
            expected = int(head(torch.tensor(latest).expand(1, 6, -1), torch.tensor(goal)[None], metadata).argmax(-1))
        self.assertEqual(decide_crop_only(case, prepare, encoder, head, "cpu"), expected)


if __name__ == "__main__":
    unittest.main()

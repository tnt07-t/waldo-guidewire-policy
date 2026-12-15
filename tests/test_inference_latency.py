"""Exact batch-one checks on invented inputs. No dataset, weights, training or network."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn

from guidewire.data import wire_localization as wire
from guidewire.data.image_filters import torch_ops, vessel_enhancement
from guidewire.data.preprocessing import DINOv2Preprocessor
from guidewire.diagnostics.single_frame_geometry import _prepare_frame
from guidewire.pipeline import _filters, _wire
from guidewire.pipeline.evaluate import extract_heuristic_geometry
from guidewire.pipeline.inference import Inference, Timeline, _download, _staged, reference
from guidewire.pipeline.latency import benchmark_decisions, stage_table
from guidewire.pipeline.profile_latency import differences, measure, Mismatch


def fixture(n, blank=False):
    def image(i):
        frame = Image.new("RGB", (128, 96), "gray")
        if not blank:
            draw = ImageDraw.Draw(frame)
            draw.line((8, 42, 75 + i, 44), fill="black", width=3)
            draw.rectangle((71 + i, 22, 79 + i, 26), fill="white")
        return frame
    marked = image(1)
    ImageDraw.Draw(marked).ellipse((102, 44, 109, 51), fill="red")
    return dict(history=[image(i) for i in range(6-n, 6)], goal_raw=image(1), goal=marked,
                goal_xy=[105, 47], depth_relative_mm=list(range(1-n, 1)),
                history_offsets_s=[-0.2 * i for i in reversed(range(n))])


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        static = np.zeros((96, 128), bool)
        static[38:46, 24:29] = True  # Only the temporal path uses this mask.
        self.prepare = DINOv2Preprocessor(56, wire_localization=True, crop_size=64, static_mask=static)
        self.encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()

    def test_all_windows_and_encoders(self):
        for n, crop in [(6, 6), (6, 3), (4, 4), (3, 3)]:
            for encoder in (None, self.encoder):
                with self.subTest(frames=n, crop=crop, encoded=encoder is not None):
                    case = fixture(n)
                    if encoder is None:
                        del case["goal"]
                    head = nn.Linear(26 + 2 * n + (6 if encoder else 0), 2).eval()
                    expected = reference(case, self.prepare, encoder, head, "cpu", crop)
                    self.assertIsNotNone(expected.detection.tip_xy)
                    with Inference(self.prepare, encoder, head, "cpu", workers=2, crop_history=crop, conservative=False) as runner:
                        self.assertEqual(differences(expected, runner.decide(case)), [])

    def test_missing_tip_cutoff_order_and_one_worker(self):
        cases = [fixture(4, True), fixture(4), fixture(4, True)]
        head = nn.Linear(40, 2).eval()
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
        expected = [reference(case, self.prepare, self.encoder, head, "cpu", 4) for case in cases]
        self.assertTrue(expected[0].action)  # Equal logits advance at the existing >= 0.5 cutoff.
        self.assertTrue(expected[0].fallback)
        self.assertTrue(expected[0].detection.missing_tip)
        with Inference(self.prepare, self.encoder, head, "cpu", workers=1, conservative=True) as runner:
            for overlap in (False, True):
                rows = list(runner.stream(range(3), cases.__getitem__, overlap=overlap))
                self.assertEqual(len(rows), 3)
                for (result, seconds), target in zip(rows, expected):
                    self.assertGreater(seconds, 0)
                    self.assertEqual(differences(target, result), [])
        changed = replace(expected[0], inputs=expected[0].inputs + 1)
        with self.assertRaisesRegex(Mismatch, "features"):
            measure(lambda case: changed, cases[:1], "cpu", 1, expected)

    def test_trained_head_timer_preserves_weights_and_counts_mismatches(self):
        cases = [fixture(4), fixture(4, True)]
        head = nn.Linear(34, 2).eval()
        initial = [param.detach().clone() for param in head.parameters()]
        expected = [reference(case, self.prepare, None, head, "cpu", 4).action for case in cases]
        expected[1] = not expected[1]
        result = benchmark_decisions(cases, self.prepare, None, head, expected, "cpu", crop_history=4)
        self.assertEqual(result["cached_prediction_mismatches"], 1)
        self.assertEqual(result["cases"], 2)
        self.assertNotIn("encoder", result["stages"])
        self.assertIn("route_filter", result["stages"])
        for before, param in zip(initial, head.parameters()):
            self.assertTrue(torch.equal(before, param))

    def test_geometry_cache_from_engine_matches_reference(self):
        cases = []
        for i, case in enumerate([fixture(6), fixture(6, True), fixture(6)]):
            cases.append(dict(case, case_id=f"invented-{i}", label=i % 2, episode="invented"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            serial = extract_heuristic_geometry(cases, self.prepare.static_mask, "cpu", root / "serial.npz")
            engine = extract_heuristic_geometry(cases, self.prepare.static_mask, "cpu", root / "engine.npz",
                                                prepare=self.prepare, workers=2, verify=len(cases))
        for key in ("geometry", "missing_tip", "tip_xy", "centroid_xy", "case_id"):
            np.testing.assert_array_equal(serial[key], engine[key])
        self.assertTrue(engine["missing_tip"][1])
        head = nn.Linear(38, 2).eval()
        expected = reference(cases[0], self.prepare, None, head, "cpu", 6)
        with Inference(self.prepare, None, None, "cpu", workers=1) as runner:
            features = runner.decide(cases[0])
        self.assertIsNone(features.action)
        self.assertTrue(torch.equal(features.inputs, expected.inputs))
        np.testing.assert_array_equal(features.numeric, expected.numeric)

    def test_stage_table_groups_and_cpu_timeline(self):
        stages, groups = stage_table([{"total": 9, "wire_refill": 1, "vessel_refill": 2},
                                      {"total": 8, "wire_refill": 3, "encoder": 4}])
        self.assertEqual(stages["vessel_refill"]["milliseconds_median"], 1)
        self.assertEqual(groups["refill"]["milliseconds_median"], 3)
        self.assertNotIn("total", stages)
        self.assertNotIn("route_filter", groups)
        self.assertIsNone(Timeline(True, sync="cpu").sync)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_engine_matches_reference(self):
        cases = [fixture(6), fixture(6, True), fixture(4)]
        self.prepare.filter_device = "cuda"  # As build_crop_preprocessor on a GPU run.
        for case in cases:
            n = len(case["history"])
            head = nn.Linear(32 + 2 * n, 2).to("cuda").eval()
            encoder = self.encoder.to("cuda")
            expected = reference(case, self.prepare, encoder, head, "cuda", n)
            for conservative in (True, False):
                with Inference(self.prepare, encoder, head, "cuda", workers=3,
                               conservative=conservative) as runner:
                    for timeline in (None, Timeline(True, sync="cuda")):
                        self.assertEqual(differences(expected, runner.decide(case, timeline)), [])
        levels = np.arange(12, dtype=np.uint8).reshape(3, 4)
        uploaded, host = _staged([levels, levels + 1], "cuda")
        self.assertTrue(uploaded.is_cuda)
        np.testing.assert_array_equal(_download([uploaded])[0], host)

    def test_sparse_cleanup_matches_original_for_multiple_widths(self):
        rng = np.random.default_rng(9)
        levels = rng.integers(0, 225, (185, 211), dtype=np.uint8)
        levels[90:96, 75:80] = 255
        image = Image.fromarray(levels)
        with ThreadPoolExecutor(2) as pool:
            clean, ignore = _filters.route_frame(image, pool)
        original, mask, _ = _prepare_frame(image)
        np.testing.assert_array_equal(ignore, mask)
        np.testing.assert_array_equal(clean, original)
        levels, fitted = _filters.scan(image, None)
        fitted[34:153, 90:190] = True
        images = torch.from_numpy(np.stack([levels, levels])[:, None]).float() / 255
        masks = torch.from_numpy(np.stack([fitted, mask])[:, None])
        # Different convolution shapes can round differently inside the mask.
        # Exact equality at the classifier boundary is tested separately above.
        tiled = _filters.refill(images, masks)
        self.assertTrue(torch.equal(tiled[~masks], images[~masks]))
        torch.testing.assert_close(tiled, torch_ops.smooth_fill(images, masks), rtol=0, atol=1e-6)
        self.assertTrue(torch.equal(_filters.vesselness(images, masks),
                                    vessel_enhancement.cleaned_vesselness(images, masks)))

    def test_component_labels_near_background_and_wide_fallback(self):
        codes = np.zeros((3, 96, 128), np.uint8)
        codes[:, 45:48, 10:83] = 2
        codes[1, 50:78, 92:115] = 2
        codes[2, 10:13, 10:83] = 2
        crests = _wire.code_crests(torch.from_numpy(codes[:, None]))[:, 0].numpy()
        self.assertIn(_wire.CREST_UNKNOWN, crests[1])
        rows = list(map(_wire.pieces, codes, crests))
        options = {key: wire.RELATIVE_WIRE[key] for key in ("width_range", "min_length", "min_elongation")}
        masks = [wire._coded_pieces(code, **options) for code in codes]
        recurring = wire.recurring_pieces(masks, radius=8, min_support=1)
        for i in range(3):
            selected = _wire.strongest(i, rows, codes[i], thin_fallback=False)
            np.testing.assert_array_equal(selected, recurring[i])
        # A solitary thin piece counts in the series, never in detection.
        lone = [rows[0], _wire.pieces(np.zeros_like(codes[0]), np.zeros_like(crests[0]))]
        self.assertFalse(_wire.strongest(0, lone, codes[0], thin_fallback=False).any())
        np.testing.assert_array_equal(_wire.strongest(0, lone, codes[0], thin_fallback=True), masks[0])


if __name__ == "__main__":
    unittest.main()

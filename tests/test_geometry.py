"""Invented-input checks for the wire-vessel geometry and transformer; no real data or weights."""

import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy.sparse.csgraph import dijkstra
import torch

from guidewire.data.preprocessing import DINOv2Preprocessor
from guidewire.geometry.descriptors import CHANNELS, SERIES, case_geometry, fill_missing
from guidewire.geometry.fields import (
    GRID, along_vessel, coarse_cost, coarse_node, grid_graph, line_orientation, patch_centers, patch_index, pool_max, pool_mean,
    structure_tensor,
)
from guidewire.geometry.model import (
    ARMS, WireVesselTransformer, build_model, load_checkpoint, model_config, save_checkpoint,
    series_features,
)
from guidewire.geometry.__main__ import main as geometry_command
from guidewire.geometry.train import arm_listing, build_parser, resolve_arms, shuffled_frames
from guidewire.temporal.evaluation import assess, fit


NATIVE = (1065, 1050)


def ridge(shape, angle):
    """Bright Gaussian line through the image center at ``angle`` radians from +x toward +y."""
    ys, xs = np.mgrid[:shape[0], :shape[1]].astype(np.float64)
    ys, xs = ys - shape[0] / 2, xs - shape[1] / 2
    across = -xs * math.sin(angle) + ys * math.cos(angle)
    return torch.tensor(np.exp(-across ** 2 / 4.0), dtype=torch.float32)


def series_case(route, depth):
    series = torch.zeros(1, 6, len(SERIES))
    series[0, :, SERIES.index("depth_mm")] = torch.tensor(depth)
    series[0, :, SERIES.index("route_progress_px")] = torch.tensor(route)
    series[0, :, SERIES.index("wire_goal_px")] = torch.tensor(route)
    series[0, :, SERIES.index("wire_found")] = 1
    return series


def model_inputs(n=6, k=8, seed=0):
    generator = torch.Generator().manual_seed(seed)
    positions = torch.stack([torch.randperm(GRID * GRID, generator=generator)[:k] for _ in range(n)])
    return (torch.randn(n, 7, k, 384, generator=generator).half(),
            torch.rand(n, 7, k, len(CHANNELS), generator=generator),
            torch.rand(n, k, k, 2, generator=generator),
            positions,
            torch.rand(n, 6, len(SERIES), generator=generator) * 100)


class PatchGridTests(unittest.TestCase):
    def test_square_input_maps_pixels_to_their_own_patch(self):
        index = patch_index((518, 518))
        for y, x in ((0, 0), (13, 14), (517, 517), (200, 31)):
            self.assertEqual(int(index[y, x]), (y // 14) * GRID + x // 14)

    def test_native_frame_matches_preprocessor_padding(self):
        _, geometry = DINOv2Preprocessor().preview_image(Image.new("L", NATIVE))
        self.assertEqual(geometry["padding_ltrb"][1], 3)
        index = patch_index(NATIVE)
        self.assertEqual(int(index[0, 0]), 0)
        self.assertEqual(int(index[-1, -1]), GRID * GRID - 1)
        self.assertTrue((torch.bincount(index.reshape(-1), minlength=GRID * GRID) > 0).all())

    def test_patch_centers_fall_in_their_patch(self):
        index, centers = patch_index(NATIVE), patch_centers(NATIVE)
        for patch in (0, 40, 684, 1368):
            x, y = centers[patch].round().long().tolist()
            self.assertEqual(int(index[y, x]), patch)

    def test_pooling(self):
        index = torch.tensor([[0, 0], [1, 2]])
        maps = torch.tensor([[[1.0, 3.0], [5.0, 7.0]]])
        torch.testing.assert_close(pool_mean(maps, index, 4), torch.tensor([[2.0, 5.0, 7.0, 0.0]]))
        torch.testing.assert_close(pool_max(maps, index, 4), torch.tensor([[3.0, 5.0, 7.0, 0.0]]))


class OrientationTests(unittest.TestCase):
    def orientation(self, angle):
        tensor = structure_tensor(ridge((64, 64), angle)[None])[:, 0, 8:-8, 8:-8].sum((1, 2))
        return line_orientation(tensor)

    def test_line_angle_is_a_coherent_double_angle(self):
        for angle in (0.0, math.pi / 4, math.pi / 2, -math.pi / 4):
            cos2, sin2 = self.orientation(angle).tolist()
            self.assertAlmostEqual(cos2, math.cos(2 * angle), delta=0.05)
            self.assertAlmostEqual(sin2, math.sin(2 * angle), delta=0.05)

    def test_flat_map_has_no_orientation(self):
        tensor = structure_tensor(torch.zeros(1, 32, 32))[:, 0].sum((1, 2))
        torch.testing.assert_close(line_orientation(tensor), torch.zeros(2))


class AlongVesselTests(unittest.TestCase):
    def test_straight_vessel_matches_straight_distance(self):
        roadmap = torch.zeros(64, 256)
        roadmap[28:36] = 1
        field = along_vessel(roadmap, np.array([[8.0, 32.0]]), 4)[0]
        self.assertAlmostEqual(field[32 // 4, 232 // 4] / 224, 1.0, delta=0.1)

    def test_parallel_branch_is_far_along_the_vessels(self):
        # A U: two vertical branches 48 px apart, joined only at the bottom.
        roadmap = torch.zeros(256, 128)
        roadmap[8:248, 32:40] = 1
        roadmap[8:248, 88:96] = 1
        roadmap[240:248, 32:96] = 1
        field = along_vessel(roadmap, np.array([[36.0, 16.0]]), 4)[0]
        across = field[16 // 4, 92 // 4]
        self.assertGreater(across, 400)
        self.assertLess(field[200 // 4, 36 // 4], 200)


    def test_distances_match_the_undirected_search(self):
        generator = torch.Generator().manual_seed(4)
        for height, width, factor in ((40, 56, 4), (9, 70, 8), (33, 5, 4), (4, 4, 4)):
            # Flat stretches give many routes of equal length.
            roadmap = (torch.rand(height, width, generator=generator) * 4).round() / 4
            points = np.array([[1.0, 2.0], [width - 1.0, height - 1.0], [width / 2, 0.0]])
            cost = coarse_cost(roadmap, factor)
            expected = dijkstra(grid_graph(cost, factor), directed=False,
                                indices=coarse_node(points, factor, cost.shape))
            with self.subTest(height=height, width=width, factor=factor):
                # The device search adds a path's edge costs in another order than Dijkstra.
                np.testing.assert_allclose(along_vessel(roadmap, points, factor),
                                           expected.reshape(3, *cost.shape), rtol=1e-9, atol=1e-6)


class SeriesTests(unittest.TestCase):
    def test_fill_missing_carries_nearest_earlier_value(self):
        found = np.array([False, True, False, True, False, False])
        values = [np.nan, 5.0, np.nan, 3.0, np.nan, np.nan]
        np.testing.assert_allclose(fill_missing(values, found, 99.0), [5, 5, 5, 3, 3, 3])
        np.testing.assert_allclose(fill_missing(values, np.zeros(6, bool), 99.0), [99] * 6)

    def test_transmission_ratio(self):
        features = series_features(series_case([500, 460, 420, 380, 340, 300],
                                               [-10, -8, -6, -4, -2, 0]), "full")
        derived = features[0, 12:]
        self.assertAlmostEqual(float(derived[2]), 2.0)
        self.assertAlmostEqual(float(derived[5]), 10.0)
        self.assertAlmostEqual(float(derived[7]), 200 / 11, places=4)
        self.assertAlmostEqual(float(derived[8]), 40 / 3, places=4)
        stalled = series_features(series_case([300] * 6, [-10, -8, -6, -4, -2, 0]), "full")
        self.assertEqual(float(stalled[0, 12 + 7]), 0.0)

    def test_metadata_mode_is_depth_then_time(self):
        series = torch.arange(36.0).reshape(1, 6, 6)
        torch.testing.assert_close(series_features(series, "metadata"),
                                   torch.cat((series[0, :, 0], series[0, :, 1]))[None])


class CaseGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        frames = []
        for tip in [None, 60, 80, 100, 120, 140, 160]:
            pixels = np.full((224, 224), 0.6, dtype=np.float32)
            pixels[100:115, 20:205] = 0.35
            if tip is not None:
                pixels[106:109, 20:tip] = 0.15
            frames.append(Image.fromarray(np.uint8(pixels * 255)))
        cls.out = case_geometry(frames, [195, 107], [-10, -8, -6, -4, -2, 0],
                                [-4, -3.2, -2.4, -1.6, -0.8, 0], tokens=32)

    def test_shapes_and_finiteness(self):
        out = self.out
        self.assertEqual(out["positions"].shape, (32,))
        self.assertTrue((np.diff(out["positions"]) > 0).all())
        self.assertEqual(out["patch"].shape, (7, 32, len(CHANNELS)))
        self.assertEqual(out["series"].shape, (6, len(SERIES)))
        self.assertEqual(out["pair"].shape, (32, 32, 2))
        for key in ("patch", "series", "pair"):
            self.assertTrue(np.isfinite(out[key]).all(), key)

    def test_wire_advances_along_the_vessel(self):
        series = self.out["series"]
        self.assertTrue((series[:, SERIES.index("wire_found")] == 1).all())
        route = series[:, SERIES.index("route_progress_px")]
        self.assertLess(route[-1], route[0] - 50)
        self.assertGreater(series[-1, SERIES.index("on_vessel_fraction")], 0.5)

    def test_goal_frame_has_no_recurring_wire(self):
        self.assertEqual(float(self.out["patch"][0, :, CHANNELS.index("recurring")].max()), 0.0)


class PatchBackbone(torch.nn.Module):
    """Invented DINOv2 layout: CLS then 1369 patches, each echoing its image marker and index."""
    num_features = 384
    num_prefix_tokens = 1

    def forward_features(self, images):
        marker = images[:, 0, 0, 0].reshape(-1, 1, 1)
        tokens = torch.arange(1370, dtype=torch.float32).reshape(1, 1370, 1)
        return (marker * 10000 + tokens).expand(-1, -1, 384)


class EncodePatchesTests(unittest.TestCase):
    def test_drops_cls_and_keeps_image_order_across_chunks(self):
        from guidewire.encoders.vit import DINOv2Encoder

        encoder = DINOv2Encoder(backbone=PatchBackbone())
        images = torch.arange(3, dtype=torch.float32)[:, None, None, None].expand(-1, 3, 518, 518)
        patches = encoder.encode_patches(images.contiguous(), image_chunk_size=2)
        self.assertEqual(patches.shape, (3, 1369, 384))
        self.assertEqual(float(patches[2, 0, 0]), 20001.0)
        self.assertEqual(float(patches[0, -1, 0]), 1369.0)
        with self.assertRaises(ValueError):
            encoder.encode_patches(torch.zeros(1, 3, 224, 224))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_every_arm_runs_backward_within_budget(self):
        inputs = model_inputs()
        for name, config in ARMS.items():
            torch.manual_seed(0)
            model = WireVesselTransformer(**config)
            logits = model(*inputs)
            self.assertEqual(logits.shape, (6, 2), name)
            logits.sum().backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()), name)
            self.assertLess(sum(p.numel() for p in model.parameters()), 150_000, name)

    def test_token_order_does_not_matter(self):
        visual, geometry, pair, positions, series = model_inputs(n=2)
        model = WireVesselTransformer(**ARMS["hybrid_vessel"]).eval()
        order = torch.tensor([3, 0, 7, 1, 6, 2, 5, 4])
        permuted = (visual[:, :, order], geometry[:, :, order], pair[:, order][:, :, order],
                    positions[:, order], series)
        with torch.no_grad():
            torch.testing.assert_close(model(visual, geometry, pair, positions, series),
                                       model(*permuted), atol=1e-5, rtol=1e-4)

    def test_cases_are_independent(self):
        inputs = model_inputs(n=4)
        model = WireVesselTransformer(**ARMS["hybrid_vessel"]).eval()
        with torch.no_grad():
            whole = model(*inputs)
            first = model(*(x[:1] for x in inputs))
        torch.testing.assert_close(whole[:1], first, atol=1e-5, rtol=1e-4)

    def test_frame_shuffle_keeps_goal_and_moves_series_with_frames(self):
        inputs = model_inputs(n=3)
        labels = torch.tensor([0, 1, 0])
        visual, geometry, _, _, series, _ = shuffled_frames((*inputs, labels), seed=1)
        torch.testing.assert_close(geometry[:, 0], inputs[1][:, 0])
        for case in range(3):
            for frame in range(6):
                source = int((inputs[4][case, :, 0] == series[case, frame, 0]).nonzero()[0])
                torch.testing.assert_close(geometry[case, frame + 1], inputs[1][case, source + 1])

    def test_series_only_learns_transmission(self):
        torch.manual_seed(0)
        cases, labels = [], []
        for i in range(32):
            advance = 2.0 + i % 5
            moving = i % 2
            route = [500 - moving * 30 * step for step in range(6)]
            cases.append(series_case(route, [-advance * (5 - s) for s in range(6)]))
            labels.append(moving)
        series = torch.cat(cases)
        inputs = (*model_inputs(n=32)[:4], series, torch.tensor(labels))
        model = WireVesselTransformer(**ARMS["series_only"])
        model.fit_normalization(inputs[1], series)
        fit(model, inputs, inputs, epochs=40, patience=40, lr=0.01, seed=0)
        self.assertGreater(assess(model, inputs)["balanced_accuracy"], 0.95)


class ConfigurationTests(unittest.TestCase):
    def arms(self, *argv):
        parser = build_parser()
        return resolve_arms(parser.parse_args(list(argv)), parser)

    def test_presets_are_unchanged_by_config(self):
        for name, preset in ARMS.items():
            config = model_config(name)
            self.assertEqual({key: config[key] for key in preset}, preset)
            self.assertEqual(config["channels"], CHANNELS)

    def test_default_runs_every_probe_and_preset(self):
        names = [name for name, _ in self.arms()]
        self.assertEqual(names, ["series_probe", "metadata_probe", *ARMS])

    def test_component_flag_selects_only_the_custom_arm(self):
        (name, config), = self.arms("--no-visual", "--bias", "euclidean", "--width", "32")
        self.assertEqual(name, "custom")
        self.assertEqual((config["visual"], config["geometry"], config["bias"], config["width"]),
                         (False, True, "euclidean", 32))

    def test_custom_starts_from_base_and_drops_channels(self):
        (name, config), = self.arms("--base", "geometry", "--drop-channels", "goal_geodesic",
                                    "--name", "no_goal_field")
        self.assertEqual(name, "no_goal_field")
        self.assertFalse(config["visual"])
        self.assertNotIn("goal_geodesic", config["channels"])
        self.assertEqual(len(config["channels"]), len(CHANNELS) - 1)

    def test_presets_and_custom_together(self):
        names = [name for name, _ in self.arms("--arms", "hybrid", "custom", "--frames", "latest")]
        self.assertEqual(names, ["hybrid", "custom"])

    def test_invalid_combinations_are_rejected(self):
        with open(os.devnull, "w") as quiet, contextlib.redirect_stderr(quiet):
            for argv in (["--arms", "hybrid", "--no-visual"],
                         ["--no-visual", "--no-geometry", "--series", "none"],
                         ["--channels", "wire_mean", "--drop-channels", "ignored"],
                         ["--name", "hybrid", "--bias", "none"],
                         ["--width", "30", "--heads", "4"]):
                with self.assertRaises(SystemExit, msg=argv):
                    self.arms(*argv)

    def test_listing_names_every_preset(self):
        text = "\n".join(arm_listing())
        for name in ARMS:
            self.assertIn(name, text)

    def test_channel_subset_ignores_dropped_channels(self):
        config = model_config("geometry", channels=("wire_mean", "alignment"))
        model = build_model(config).eval()
        inputs = list(model_inputs(n=2))
        changed = inputs[1].clone()
        changed[..., CHANNELS.index("goal_geodesic")] += 5
        with torch.no_grad():
            torch.testing.assert_close(model(*inputs), model(inputs[0], changed, *inputs[2:]))
            changed[..., CHANNELS.index("alignment")] += 5
            self.assertFalse(torch.allclose(model(*inputs), model(inputs[0], changed, *inputs[2:])))

    def test_checkpoint_round_trip(self):
        config = model_config("hybrid_latest", width=32, channels=("wire_mean", "recurring"))
        model = build_model(config)
        inputs = model_inputs(n=3)
        model.fit_normalization(inputs[1], inputs[4])
        model.eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "arm.pt"
            save_checkpoint(path, model, config, seed=2)
            loaded, checkpoint = load_checkpoint(path)
        self.assertEqual(checkpoint["seed"], 2)
        with torch.no_grad():
            torch.testing.assert_close(loaded(*inputs), model(*inputs))


class CommandTests(unittest.TestCase):
    def test_unknown_command_prints_usage(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as exit_:
            geometry_command(["bogus"])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("python -m guidewire.geometry train", out.getvalue())

    def test_arms_command_lists_presets(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            geometry_command(["arms"])
        self.assertIn("hybrid_vessel", out.getvalue())

    def test_train_scores_test_partition_only_on_request(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            cache.mkdir()
            for seed, (name, n) in enumerate((("train", 12), ("validation", 8), ("test", 6))):
                visual, geometry, pair, positions, series = model_inputs(n=n, seed=seed)
                torch.save(dict(visual=visual, geometry=geometry, pair=pair.half(), positions=positions,
                                series=series, label=torch.arange(n) % 2), cache / (name + ".pt"))
            argv = ["train", "--cache-dir", str(cache), "--arms", "series_probe", "geometry",
                    "--seeds", "2", "--epochs", "2", "--patience", "2", "--device", "cpu"]
            with contextlib.redirect_stdout(io.StringIO()):
                geometry_command(argv + ["--output-dir", str(Path(directory) / "plain")])
                geometry_command(argv + ["--output-dir", str(Path(directory) / "scored"), "--evaluate-test"])
            plain = json.loads((Path(directory) / "plain" / "results.json").read_text())
            scored = json.loads((Path(directory) / "scored" / "results.json").read_text())
            self.assertNotIn("test", plain["results"]["series_probe"])
            self.assertNotIn("test", plain["results"]["geometry"]["seeds"][0])
            self.assertEqual(scored["test_cases"], 6)
            self.assertEqual(scored["results"]["series_probe"]["test"]["n"], 6)
            for run in scored["results"]["geometry"]["seeds"]:
                self.assertEqual(sum(run["test"]["prediction_counts"].values()), 6)
            # Test scoring must not change what was trained or selected.
            for before, after in zip(plain["results"]["geometry"]["seeds"], scored["results"]["geometry"]["seeds"]):
                self.assertEqual(before["validation"], after["validation"])
            summary = (Path(directory) / "scored" / "summary.md").read_text()
            self.assertIn("## Held-out test", summary)
            self.assertNotIn("## Held-out test", (Path(directory) / "plain" / "summary.md").read_text())


if __name__ == "__main__":
    unittest.main()

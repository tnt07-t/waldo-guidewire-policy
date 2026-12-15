"""Fast wire-detection paths against the implementations they replace, on invented inputs."""

import unittest

import numpy as np
from scipy import ndimage
import torch

from guidewire.data import crest_kernels
from guidewire.data import wire_localization as wire
from guidewire.pipeline import _wire, detect
from test_wire_localization import DEPTHS, cases, frame_inputs, invented_history, static_overlay


SHAPE = ("width_range", "min_length", "min_elongation")


def regions(seed):
    """Boolean regions: blobs, a snake, several pieces and ones touching the array edge."""
    rng = np.random.default_rng(seed)
    out = []
    for shape in ((40, 60), (25, 9), (70, 70)):
        points = rng.random(shape) < 0.02
        points[shape[0] // 2, shape[1] // 2] = True
        out.append(ndimage.binary_dilation(points, iterations=int(rng.integers(1, 4))))
    snake = np.zeros((50, 80), dtype=bool)
    for row in range(2, 44, 6):
        turn = 2 if row % 12 else 76
        snake[row:row + 2, 2:78] = True
        snake[row:row + 8, turn:turn + 2] = True
    out.append(snake)
    edge = np.zeros((30, 30), dtype=bool)
    edge[0, :] = edge[:, -1] = True
    edge[10:20, 10:12] = True
    out.append(edge)
    return out


def curve_mask(shape, seed, width=3):
    """One thin curved piece, sometimes cut by the frame edge."""
    rng = np.random.default_rng(seed)
    height, wide = shape
    t = np.linspace(0, 1, 8 * max(shape))
    ys = height * (0.1 + 0.8 * t) + 6 * np.sin(2 * np.pi * (t * rng.uniform(0.5, 2) + rng.random()))
    xs = rng.uniform(-5, wide) + rng.uniform(-30, 30) * t + 8 * np.cos(3 * t + rng.random())
    mask = np.zeros(shape, dtype=bool)
    keep = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < wide)
    mask[ys[keep].astype(int), xs[keep].astype(int)] = True
    mask = ndimage.maximum_filter(mask, size=width)
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    return labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:])) if count else mask


def assertDetectionsEqual(case, actual, expected):
    for field in ("detector", "tip_xy", "centroid_xy", "resolved_xy", "missing_tip", "fallback",
                  "tip_kind", "flags"):
        case.assertEqual(getattr(actual, field), getattr(expected, field), field)
    np.testing.assert_array_equal(actual.mask, expected.mask)
    case.assertEqual(actual.mask.dtype, expected.mask.dtype)


def histories():
    return [
        ("wire", invented_history(0), None),
        ("wire+static", invented_history(11), static_overlay()),
        ("no wire", invented_history(20, wire=False), None),
        ("decoy", invented_history(22, decoy=True), None),
        ("four frames", invented_history(26, frames=4), None),
        ("one frame", invented_history(24, frames=1), None),
    ]


class GeodesicTests(unittest.TestCase):
    def test_graph_search_matches_heap_bitwise(self):
        rng = np.random.default_rng(3)
        for seed in range(3):
            for index, region in enumerate(regions(seed)):
                ys, xs = np.nonzero(region)
                seeds = []
                for count in (1, 3):
                    pick = rng.choice(len(ys), count, replace=False)
                    sources = np.zeros_like(region)
                    sources[ys[pick], xs[pick]] = True
                    seeds.append(sources)
                seeds.append(~region)  # Sources outside the region only.
                seeds.append(np.ones_like(region))
                graph = wire.region_graph(region)
                for number, sources in enumerate(seeds):
                    with self.subTest(seed=seed, region=index, sources=number):
                        expected = wire.geodesic_distance(region, sources, impl="heap")
                        np.testing.assert_array_equal(wire.geodesic_distance(region, sources), expected)
                        np.testing.assert_array_equal(
                            wire.geodesic_distance(region, sources, graph=graph), expected)

    def test_empty_region(self):
        region = np.zeros((4, 5), dtype=bool)
        self.assertTrue(np.isinf(wire.geodesic_distance(region, ~region)).all())

    def test_detect_matches_heap_search(self):
        for seed in range(6):
            shape = (90, 120) if seed % 2 else (64, 40)
            mask = curve_mask(shape, seed, width=3 if seed < 3 else 5)
            with self.subTest(seed=seed):
                actual = _wire.detect(mask)
                expected = _wire.detect(mask, impl="heap")
                assertDetectionsEqual(self, actual[0], expected[0])
                np.testing.assert_array_equal(actual[1], expected[1])
                self.assertEqual(actual[2], expected[2])
        empty = _wire.detect(np.zeros((10, 12), dtype=bool))
        self.assertEqual(empty[2], (6, 5))


class PieceTests(unittest.TestCase):
    def test_windowed_dilation_matches_dilate(self):
        rng = np.random.default_rng(5)
        for shape in ((60, 80), (5, 40), (33, 7)):
            for radius in (0, 1, 3, 8):
                mask = rng.random(shape) < 0.01
                mask[0, 0] = mask[-1, -1] = True
                with self.subTest(shape=shape, radius=radius):
                    np.testing.assert_array_equal(wire._near(mask, radius), wire.dilate(mask, radius).ravel())
                    self.assertFalse(wire._near(np.zeros(shape, dtype=bool), radius).any())

    def test_frame_pieces_match_coded_pieces_with_and_without_crests(self):
        codes = np.zeros((3, 96, 128), np.uint8)
        codes[:, 45:48, 10:83] = 2
        codes[:, 60:62, 5:60] = 1
        codes[:, 61, 30] = 2
        codes[1, 50:78, 92:115] = 2  # Too wide for the crest search.
        codes[2, 0:3, 20:90] = 2  # On the frame edge.
        crests = wire.code_crests(torch.from_numpy(codes[:, None]))[:, 0].numpy()
        options = {key: wire.RELATIVE_WIRE[key] for key in SHAPE}
        for index, (code, crest) in enumerate(zip(codes, crests)):
            with self.subTest(frame=index):
                mask, (ys, xs, piece) = wire._frame_pieces(code, crest, **options)
                np.testing.assert_array_equal(mask, wire._coded_pieces(code, **options))
                np.testing.assert_array_equal(np.flatnonzero(mask), ys * code.shape[1] + xs)
                labels, _ = wire.label_pieces(mask)
                # One number per connected piece, increasing in raster order.
                _, first = np.unique(piece, return_index=True)
                np.testing.assert_array_equal(np.sort(first), first)
                np.testing.assert_array_equal(np.unique(labels[ys, xs], return_inverse=True)[1],
                                              np.unique(piece, return_inverse=True)[1])

    def test_crest_stages_match_scipy_stages(self):
        for name, history, static, _ in cases():
            with self.subTest(case=name):
                grays, ignores = frame_inputs(history, static)
                expected = wire.batched_stages(grays, ignores, impl="scipy")
                actual = wire.batched_stages(grays, ignores)
                self.assertEqual(len(actual), len(expected))
                for stage, reference in zip(actual, expected):
                    self.assertEqual(set(stage), set(reference) | {"thin_pixels", "recurring_pixels"})
                    for key in reference:
                        np.testing.assert_array_equal(stage[key], reference[key], key)
                        self.assertEqual(stage[key].dtype, reference[key].dtype)


class HeuristicTests(unittest.TestCase):
    def setUp(self):
        detect._LAST_PIECES = None

    def assertHeuristicsMatchReference(self, device):
        for name, history, static in histories():
            with self.subTest(case=name, device=device):
                depths = DEPTHS[-len(history):]
                expected = detect.heuristic_detection(history, depths, static_mask=static, device=device,
                                                      impl="reference")
                actual = detect.heuristic_detection(history, depths, static_mask=static, device=device)
                assertDetectionsEqual(self, actual, expected)
                expected = detect.heuristic_history_masks(history, static_mask=static, device=device,
                                                          impl="reference")
                actual = detect.heuristic_history_masks(history, static_mask=static, device=device)
                self.assertEqual(len(actual), len(expected))
                for mask, reference in zip(actual, expected):
                    np.testing.assert_array_equal(mask, reference)
                    self.assertEqual(mask.dtype, reference.dtype)

    def test_fast_heuristics_match_reference(self):
        self.assertHeuristicsMatchReference("cpu")
        self.assertTrue(any(name.startswith("wire") for name, _, _ in histories()))
        found = detect.heuristic_detection(invented_history(0), DEPTHS)
        self.assertIsNotNone(found.tip_xy)

    def test_reuse_follows_frame_content(self):
        history = invented_history(0)
        first = detect.heuristic_history_masks(history)
        self.assertIs(detect._history_pieces(history, None, "cpu"), detect._LAST_PIECES[3])
        other = invented_history(1)
        changed = detect.heuristic_history_masks(other)
        expected = detect.heuristic_history_masks(other, impl="reference")
        for mask, reference in zip(changed, expected):
            np.testing.assert_array_equal(mask, reference)
        static = static_overlay()
        masked = detect.heuristic_history_masks(history, static_mask=static)
        for mask, reference in zip(masked, detect.heuristic_history_masks(history, static_mask=static,
                                                                          impl="reference")):
            np.testing.assert_array_equal(mask, reference)
        for mask, reference in zip(detect.heuristic_history_masks(history), first):
            np.testing.assert_array_equal(mask, reference)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_heuristics_and_stages_match_reference(self):
        self.assertHeuristicsMatchReference("cuda")
        for name, history, static, _ in cases():
            with self.subTest(case=name):
                grays, ignores = frame_inputs(history, static)
                expected = wire.batched_stages(grays, ignores, device="cuda", impl="scipy")
                for stage, reference in zip(wire.batched_stages(grays, ignores, device="cuda"), expected):
                    for key in reference:
                        np.testing.assert_array_equal(stage[key], reference[key], key)


class CrestTests(unittest.TestCase):
    @staticmethod
    def codes(seed, shape=(3, 2, 61, 101)):
        rng = np.random.default_rng(seed)
        noise = ndimage.gaussian_filter(rng.normal(size=shape), (0, 0, 2, 2))
        codes = (noise > 0.05).astype(np.uint8) + (noise > 0.15).astype(np.uint8)
        codes[0, 0, 10:40, 20:60] = 2  # Wider than the crest search.
        codes[1, 1, :, :3] = 1  # Along the frame edge.
        return codes

    def test_cpu_auto_is_torch(self):
        codes = torch.from_numpy(self.codes(0))
        self.assertTrue(torch.equal(wire.code_crests(codes), wire.code_crests(codes, impl="torch")))
        with self.assertRaises(ValueError):
            wire.code_crests(codes, impl="cuda")

    @unittest.skipUnless(torch.cuda.is_available() and crest_kernels.triton is not None,
                         "CUDA Triton unavailable")
    def test_triton_matches_torch(self):
        for seed, shape in ((0, (3, 2, 61, 101)), (1, (1, 1, 1050, 1065)), (2, (6, 1, 17, 5)), (3, (1, 1, 1, 9))):
            with self.subTest(seed=seed, shape=shape):
                codes = torch.from_numpy(self.codes(seed, shape) if shape[2] > 40 else
                                         np.random.default_rng(seed).integers(0, 3, shape, dtype=np.uint8))
                codes = codes.cuda()
                expected = wire.code_crests(codes, impl="torch")
                actual = wire.code_crests(codes, impl="triton")
                self.assertEqual(actual.dtype, torch.uint8)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(wire.code_crests(codes), expected))


if __name__ == "__main__":
    unittest.main()

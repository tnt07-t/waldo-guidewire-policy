"""The bounded strict route must equal the original full search on invented maps."""

import unittest
from unittest import mock

import numpy as np
from scipy import ndimage

from guidewire.data import wire_localization as wire
from guidewire.diagnostics import single_frame_geometry as geo
from guidewire.pipeline.detect import (
    Detection, detection_heading, geometry_from_response, heading_from_distances,
    largest_component,
)


def curve(rng, shape, samples=400):
    height, width = shape
    t = np.linspace(0, 1, samples)
    start = rng.uniform([0.05, 0.1], [0.3, 0.9]) * (width, height)
    stop = rng.uniform([0.7, 0.1], [0.95, 0.9]) * (width, height)
    bend = rng.uniform(0.05, 0.2) * height * np.sin(2 * np.pi * rng.uniform(0.5, 2) * t)
    return np.stack([start[0] + (stop[0] - start[0]) * t,
                     start[1] + (stop[1] - start[1]) * t + bend], axis=1)


def vessel_map(seed, shape=(150, 180), vessels=3):
    """Continuous float32 response of curvy dark vessels, with masked boxes and an edge margin."""
    rng = np.random.default_rng(seed)
    centerline = np.zeros(shape, dtype=bool)
    paths = []
    for _ in range(vessels):
        path = curve(rng, shape)
        paths.append(path)
        x, y = np.clip(np.rint(path).astype(int), 0, (shape[1] - 1, shape[0] - 1)).T
        centerline[y, x] = True
    distance = ndimage.distance_transform_edt(~centerline)
    amplitude = ndimage.gaussian_filter(rng.uniform(size=shape), 6)
    amplitude = 0.35 + 0.6 * (amplitude - amplitude.min()) / np.ptp(amplitude)
    response = amplitude * np.exp(-distance ** 2 / 8) + rng.uniform(0, 0.05, shape)
    ignore = np.zeros(shape, dtype=bool)
    ignore[:4], ignore[-4:], ignore[:, :4], ignore[:, -4:] = True, True, True, True
    top, left = rng.integers(20, shape[0] - 30), rng.integers(20, shape[1] - 30)
    ignore[top:top + 12, left:left + 18] = True
    response[ignore] = 0
    return response.astype(np.float32), ignore, paths


def both(function, *args, **kwargs):
    fast = function(*args, **kwargs)
    with mock.patch.object(geo, "FAST_ROUTE", False):
        reference = function(*args, **kwargs)
    return fast, reference


def find(response, ignore, tip, goal):
    flags = []
    route, direction = geo._find_route(response, ignore, tip, goal, flags)
    return route, direction, flags


class RouteSpeedTests(unittest.TestCase):
    def assert_same_route(self, fast, reference):
        np.testing.assert_array_equal(fast[0], reference[0])
        if reference[1] is None:
            self.assertIsNone(fast[1])
        else:
            np.testing.assert_array_equal(fast[1], reference[1])
        self.assertEqual(fast[2], reference[2])

    def test_grid_and_snap_match_reference(self):
        for shape in [(150, 180), (97, 101), (5, 4)]:
            rng = np.random.default_rng(sum(shape))
            response = rng.uniform(size=shape).astype(np.float32)
            ignore = rng.uniform(size=shape) < 0.1
            fast, reference = both(geo._route_grid, response, ignore)
            for got, want in zip(fast, reference):
                np.testing.assert_array_equal(got, want)
                self.assertEqual(got.dtype, want.dtype)
            strength, blocked, centers = reference
            nodes = ~blocked & (strength >= 0.5)
            for point in rng.uniform(-20, max(shape) + 20, size=(200, 2)):
                self.assertEqual(*both(geo._snap, point, nodes, centers))
            self.assertEqual(*both(geo._snap, (2, 3), nodes, centers))

    def test_routes_and_flags_match_full_search(self):
        for seed in range(12):
            response, ignore, paths = vessel_map(seed)
            rng = np.random.default_rng(100 + seed)
            for _ in range(4):
                first, second = rng.choice(len(paths), 2)
                tip = tuple(np.rint(paths[first][rng.integers(400)]).astype(int))
                goal = tuple(paths[second][rng.integers(400)])
                with self.subTest(seed=seed, tip=tip, goal=goal):
                    self.assert_same_route(*both(find, response, ignore, tip, goal))

    def test_disconnected_and_same_cell(self):
        response = np.zeros((90, 120), np.float32)
        response[20, 5:110] = 0.9
        response[70, 5:110] = 0.7
        ignore = np.zeros(response.shape, bool)
        for tip, goal in [((8, 20), (100, 70)), ((8, 20), (100, 20)), ((8, 20), (9, 20))]:
            with self.subTest(tip=tip, goal=goal):
                self.assert_same_route(*both(find, response, ignore, tip, goal))
        strength, blocked, centers = geo._route_grid(response, ignore)
        nodes = ~blocked & (strength >= geo.VESSEL_MIN)
        source, target = geo._snap((8, 20), nodes, centers), geo._snap((100, 70), nodes, centers)
        weights = geo._RouteWeights(strength, blocked, centers)
        self.assertEqual(weights.search(nodes, source, target), (None, True))

    def test_tie_falls_back_to_full_search(self):
        # Two mirror-image routes of equal float cost around an unsupported centre cell.
        strength = np.zeros((3, 3), np.float32)
        for cell in [(1, 0), (0, 1), (2, 1), (1, 2)]:
            strength[cell] = 1
        blocked = np.zeros((3, 3), bool)
        centers = geo._grid_centers((9, 9))
        nodes = strength >= geo.VESSEL_MIN
        source, target = 3, 5
        weights = geo._RouteWeights(strength, blocked, centers)
        self.assertEqual(weights.search(nodes, source, target), (None, False))
        fast, reference = both(geo._trace, strength, nodes, blocked, centers, source, target)
        np.testing.assert_array_equal(fast, reference)
        self.assertEqual(len(fast), 3)

    def test_certified_route_matches_reference_ids(self):
        response, ignore, paths = vessel_map(7)
        strength, blocked, centers = geo._route_grid(response, ignore)
        for threshold in (geo.VESSEL_MIN, geo.VESSEL_STRONG):
            nodes = ~blocked & (strength >= threshold)
            source = geo._snap(paths[0][10], nodes, centers)
            target = geo._snap(paths[0][390], nodes, centers)
            if source is None or target is None:
                continue
            route, ids = geo._traced(strength, nodes, blocked, centers, source, target)
            with mock.patch.object(geo, "FAST_ROUTE", False):
                reference = geo._trace(strength, nodes, blocked, centers, source, target)
            np.testing.assert_array_equal(route, reference)
            if ids is not None:
                np.testing.assert_array_equal(centers.reshape(-1, 2)[ids], reference)

    def test_geometry_from_response_matches(self):
        for seed in range(4):
            response, ignore, paths = vessel_map(seed)
            mask = np.zeros(response.shape, bool)
            x, y = np.clip(np.rint(paths[0][:120]).astype(int), 0, (179, 149)).T
            mask[y, x] = True
            tip = (int(x[-1]), int(y[-1]))
            detection = Detection("heuristic", mask, tip, (float(x.mean()), float(y.mean())),
                                  tuple(map(float, tip)), False, "tip", "border", ())
            heading = detection_heading(detection, mask.shape)
            goal = tuple(paths[0][300])
            fast, reference = both(geometry_from_response, goal, detection, ignore, response,
                                   heading)
            self.assertEqual(fast, reference)

    def test_detection_heading_matches_full_frame(self):
        rng = np.random.default_rng(3)
        for seed in range(6):
            mask = np.zeros((120, 160), bool)
            path = curve(np.random.default_rng(seed), mask.shape, 200)[: rng.integers(30, 200)]
            x, y = np.clip(np.rint(path).astype(int), 0, (159, 119)).T
            mask[y, x] = True
            if seed % 2:
                mask = ndimage.binary_dilation(mask)
            mask[5:8, 150:153] = True  # a second, smaller component
            ends, first, second = wire.end_distances(largest_component(mask))
            for tip in ends:
                detection = Detection("heuristic", mask, tip, None, tuple(map(float, tip)),
                                      False, "tip", "border", ())
                distance = first if ends[0] == tip else second
                want = heading_from_distances(mask, distance, tip)
                fast, reference = both(detection_heading, detection, mask.shape)
                for got in (fast, reference):
                    if want is None:
                        self.assertIsNone(got)
                    else:
                        np.testing.assert_array_equal(got, want)


if __name__ == "__main__":
    unittest.main()

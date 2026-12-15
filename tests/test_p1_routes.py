import unittest

import numpy as np

from guidewire.diagnostics import single_frame_geometry as geo
from guidewire.diagnostics.vessel_routes import RouteGrid, closest_reachable, strict
from guidewire.pipeline.p1 import map_evidence, route_details


class P1Routes(unittest.TestCase):
    def setUp(self):
        response = np.zeros((96, 96))
        response[20, 8:67] = 1
        response[70, 8:67] = 1
        self.ignore = np.zeros_like(response, dtype=bool)
        self.grid = RouteGrid(response, self.ignore)
        self.tip = (12, 20)
        self.heading = np.array([1., 0.])

    def paired(self, goal, tip):
        route, search = strict(self.grid, self.ignore, tip, goal, self.heading)
        return route, closest_reachable(self.grid, route, search, goal, self.heading)

    def test_disconnected_goal_uses_tip_component(self):
        goal = np.array([65, 70])
        original, partial = self.paired(goal, self.tip)
        self.assertEqual(original.status, "disconnected graph")
        self.assertEqual(partial.status, "partial")
        self.assertLess(partial.path[:, 1].max(), 25)
        values = route_details(partial, goal, (96, 96))
        self.assertEqual(values[0], 1)
        self.assertGreater(values[1], 0.3)
        self.assertGreater(values[2], 0)
        np.testing.assert_allclose(values[3:], [0, 1, 1])

    def test_stationary_no_tip_and_complete(self):
        goal = np.array([0, 44])
        _, partial = self.paired(goal, (8, 20))
        self.assertEqual(partial.status, "partial")
        self.assertEqual(partial.length, 0)
        self.assertIsNone(partial.angle)
        self.assertEqual(route_details(partial, goal, (96, 96))[4], 0)
        for tip, target in [(None, goal), (self.tip, (55, 20)), (self.tip, self.tip)]:
            route, closest = self.paired(target, tip)
            self.assertIs(route, closest)

    def test_map_evidence_survives_missing_route(self):
        goal = (65, 70)
        failed, partial = self.paired(goal, self.tip)
        np.testing.assert_array_equal(map_evidence(self.grid, self.tip, goal, failed),
                                      [1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(map_evidence(self.grid, self.tip, goal, partial),
                                      [1, 1, 1, 1, 1, 1])
        self.grid.blocked[tuple(np.asarray(goal[::-1]) // geo.GRID_STEP)] = True
        np.testing.assert_array_equal(map_evidence(self.grid, None, goal, failed),
                                      [0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(map_evidence(self.grid, None, (40, 44), failed),
                                      [0, 0, 0, 1, 0, 0])

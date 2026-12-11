"""Synthetic checks for native coordinates and supported routes."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from guidewire.diagnostics.review_single_frame import review_panel
from guidewire.diagnostics.single_frame_geometry import _find_route, analyze_frame


class SingleFrameGeometryTests(unittest.TestCase):
    def test_follow_bent_vessel_from_tip(self):
        frame = Image.new("L", (420, 360), 190)
        draw = ImageDraw.Draw(frame)
        draw.line([(0, 105), (108, 105)], fill=35, width=3)
        draw.line([(109, 105), (245, 105), (270, 164), (360, 164)],
                  fill=100, width=12, joint="curve")
        goal = (355.5, 164.5)
        result = analyze_frame(frame, goal)

        self.assertEqual(result.goal_xy, goal)
        self.assertEqual(result.cleaned.shape, (360, 420))
        self.assertLess(np.linalg.norm(np.array(result.tip_xy) - [108, 105]), 4)
        self.assertLess(result.angle_degrees, 10)
        self.assertLess(np.linalg.norm(result.route_xy[-1] - goal), 6)
        self.assertTrue(((result.route_xy[:, 0] > 238) & (result.route_xy[:, 1] < 115)).any())
        self.assertFalse(result.flags)
        self.assertEqual(review_panel(frame, result).width, 2 * frame.width)

    def test_disconnected_response_and_mask_do_not_create_routes(self):
        response = np.zeros((60, 90), dtype=np.float32)
        response[30:33, 9:81] = 0.8
        for block_signal in (True, False):
            with self.subTest(block_signal=block_signal):
                vessels = response.copy()
                ignore = np.zeros(vessels.shape, dtype=bool)
                if block_signal:
                    vessels[:, 39:51] = 0
                else:
                    ignore[:, 39:51] = True
                flags = []
                route, direction = _find_route(vessels, ignore, (10, 31), (79, 31), flags)

                self.assertEqual(len(route), 0)
                self.assertIsNone(direction)
                self.assertIn("No connected vessel response between tip and goal", flags)

    def test_uniform_frame_has_no_tip_or_angle(self):
        frame = Image.new("L", (140, 120), 150)
        result = analyze_frame(frame, (65.5, 65))

        self.assertIsNone(result.tip_xy)
        self.assertIsNone(result.angle_degrees)
        self.assertEqual(len(result.route_xy), 0)
        self.assertIn("No thin wire candidate", result.flags)

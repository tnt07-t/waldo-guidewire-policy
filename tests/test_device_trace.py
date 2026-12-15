"""Invented-frame checks for following the device to its distal end."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from guidewire.diagnostics.device_trace import border_distance, follow_device, trace_ridge
from guidewire.diagnostics.review_single_frame import traced_panel
from guidewire.diagnostics.single_frame_geometry import _prepare_frame, _wire_geometry


CATHETER_END = (250, 196)
GOAL = (300.5, 150.5)


def _loop():
    """Dense (x, y) points and arc length of a catheter that enters at the bottom border,
    arches over the top, loops down and back up, and ends at a dark ostium."""
    def arc(cx, cy, radius, start, stop):
        count = int(abs(stop - start) * radius) + 1
        theta = np.linspace(start, stop, count)
        return np.column_stack((cx + radius * np.cos(theta), cy + radius * np.sin(theta)))

    def line(x, first, last):
        ys = np.linspace(first, last, abs(last - first) + 1)
        return np.column_stack((np.full(len(ys), x), ys))

    points = np.concatenate([line(330, 359, 100), arc(250, 100, 80, 0, -np.pi), line(170, 100, 260),
                             arc(210, 260, 40, np.pi, 0), line(250, 260, CATHETER_END[1])])
    return points, np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]


def loop_frame():
    """The catheter loop, cut at two crossings. The darkest stretch runs up the right limb
    to the top of the arch, so its end farther from the border points back down the catheter."""
    frame = Image.new("L", (420, 360), 190)
    draw = ImageDraw.Draw(frame)
    points, length = _loop()
    for first, last, shade in ((0, 105, 130), (117, 385, 60), (397, length[-1], 130)):
        keep = (length >= first) & (length <= last)
        draw.line([tuple(point) for point in points[keep]], fill=shade, width=4)
    x, y = CATHETER_END
    draw.ellipse([x - 12, y - 24, x + 12, y], fill=60)
    return frame


def exited_wire_frame():
    """One line from the bottom border to a clear tip, with a faint vessel beyond it."""
    frame = Image.new("L", (420, 360), 190)
    draw = ImageDraw.Draw(frame)
    draw.line([(200, 359), (200, 120)], fill=130, width=4)
    draw.line([(200, 117), (200, 40)], fill=182, width=4)
    return frame


def _distance(point, target):
    return float(np.hypot(point[0] - target[0], point[1] - target[1]))


class TraceRidgeTests(unittest.TestCase):
    def ridge(self, gap):
        strength = np.zeros((100, 200), dtype=np.float32)
        strength[50, 10:191] = 1.0
        strength[50, 80:80 + gap] = 0.0
        return trace_ridge(strength, np.zeros(strength.shape, dtype=bool), (10, 50), (1, 0), 0.5)

    def test_coasts_over_a_short_gap(self):
        path = self.ridge(16)
        self.assertGreaterEqual(path[-1][0], 185)
        np.testing.assert_allclose(path[:, 1], 50, atol=1)

    def test_stops_before_a_long_gap(self):
        end = self.ridge(50)[-1]
        self.assertTrue(75 <= end[0] < 82)


class BorderDistanceTests(unittest.TestCase):
    def test_masked_region_counts_only_when_joined_to_the_border(self):
        ignore = np.zeros((100, 100), dtype=bool)
        ignore[40:50, :30] = True
        ignore[60:70, 60:70] = True
        distance = border_distance(ignore, 5)
        self.assertEqual(distance[45, 20], 0)
        self.assertEqual(distance[45, 33], 4)
        self.assertGreater(distance[65, 65], 20)


class FollowDeviceTests(unittest.TestCase):
    def test_reproduces_the_catheter_stretch_failure_and_moves_the_tip_to_the_catheter_end(self):
        clean, ignore, margin = _prepare_frame(loop_frame())
        flags = []
        piece, tip, _ = _wire_geometry(clean, ignore, margin, flags)
        # The current heuristic takes the lower end of the dark stretch, on the right limb.
        self.assertLess(_distance(tip, (330, 242)), 10)

        result = follow_device(clean, ignore, margin, piece, tip)
        self.assertTrue(result.moved)
        self.assertIn("back to the border", result.status)
        self.assertEqual(sorted(result.reached), [False, True])
        self.assertLess(_distance(result.tip_xy, CATHETER_END), 15)
        # Leaving the loop's last straight run upward.
        np.testing.assert_allclose(result.tangent, [0, -1], atol=0.2)
        self.assertTrue(result.wire_mask[piece].all())
        self.assertTrue(result.wire_mask[150:250, 168:173].any(axis=1).all())

    def test_heuristic_with_trace_returns_the_moved_tip_and_says_so(self):
        clean, ignore, margin = _prepare_frame(loop_frame())
        flags = []
        _, tip, direction = _wire_geometry(clean, ignore, margin, flags, trace=True)
        self.assertLess(_distance(tip, CATHETER_END), 15)
        self.assertIsNotNone(direction)
        self.assertTrue(any("back to the border" in flag for flag in flags))

    def test_keeps_a_wire_that_already_left_the_catheter(self):
        clean, ignore, margin = _prepare_frame(exited_wire_frame())
        piece, tip, direction = _wire_geometry(clean, ignore, margin, [])
        self.assertLess(_distance(tip, (200, 120)), 5)

        result = follow_device(clean, ignore, margin, piece, tip)
        self.assertFalse(result.moved)
        self.assertIn("confirms", result.status)
        self.assertEqual(result.tip_xy, tuple(tip))
        flags = []
        self.assertEqual(_wire_geometry(clean, ignore, margin, flags, trace=True)[1], tip)
        self.assertFalse(any("Device" in flag for flag in flags))


class PanelTests(unittest.TestCase):
    def test_panel_shows_four_tiles(self):
        frame = loop_frame()
        panel, seconds = traced_panel(frame.convert("RGB"), GOAL)
        self.assertEqual(panel.width, 4 * frame.width)
        self.assertGreaterEqual(seconds, 0)


if __name__ == "__main__":
    unittest.main()

"""Invented-frame checks for the catheter-anchored wire detector."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from guidewire.data import wire_localization as wire
from guidewire.diagnostics.anchored_wire import (
    ANCHORED, anchored_wire, catheter_mask, relative_tophat, ridge_normals,
)
from guidewire.diagnostics.review_single_frame import anchored_panel
from guidewire.diagnostics.single_frame_geometry import _prepare_frame


WIRE_TIP = (260, 170)
GOAL = (375.5, 125.5)


def catheter_frame():
    """Hollow catheter from the bottom edge, a dark catheter tip, a dye vessel holding the wire,
    and a long decoy line on bright background."""
    frame = Image.new("L", (420, 360), 190)
    draw = ImageDraw.Draw(frame)
    for x in (96, 104):
        draw.line([(x, 200), (x, 359)], fill=120, width=2)
    draw.rectangle([96, 170, 104, 200], fill=50)
    draw.line([(100, 170), (330, 170), (380, 120)], fill=110, width=12, joint="curve")
    draw.line([(106, 170), WIRE_TIP], fill=60, width=3)
    draw.line([(200, 300), (400, 300)], fill=120, width=3)
    return frame


class RelativeTophatTests(unittest.TestCase):
    def test_same_fractional_darkness_scores_alike_on_bright_and_dark_background(self):
        gray = np.full((60, 120), 0.8, dtype=np.float32)
        gray[:, 60:] = 0.4
        gray[28:31, 10:50] = 0.6
        gray[28:31, 70:110] = 0.3
        relative = relative_tophat(gray, blur=0)
        plain = wire.black_tophat(gray, 7)
        np.testing.assert_allclose(relative[29, 30], relative[29, 90], rtol=0.05)
        self.assertAlmostEqual(relative[29, 30], 0.25, places=2)
        self.assertGreater(plain[29, 30], 1.8 * plain[29, 90])


class CatheterTests(unittest.TestCase):
    def test_paired_walls_are_catheter_but_a_single_line_is_not(self):
        frame = Image.new("L", (200, 160), 190)
        draw = ImageDraw.Draw(frame)
        for y in (56, 64):
            draw.line([(20, y), (180, y)], fill=120, width=2)
        draw.line([(20, 120), (180, 120)], fill=120, width=2)
        clean = np.asarray(frame, dtype=np.float32) / 255
        response = relative_tophat(clean)
        loose = wire.hysteresis(response, 0.2 * response.max(), 0.45 * response.max())
        mask = catheter_mask(loose, wire.gaussian(clean, 1.0), ridge_normals(clean, 1.5), ANCHORED)
        self.assertTrue(mask[56, 40:160].all() and mask[64, 40:160].all() and mask[60, 40:160].all())
        self.assertFalse(mask[115:126].any())


class AnchoredWireTests(unittest.TestCase):
    def test_follows_wire_out_of_catheter_through_dye(self):
        frame = catheter_frame()
        clean, ignore, margin = _prepare_frame(frame)
        result = anchored_wire(clean, ignore, GOAL, margin=margin)

        self.assertIn("Wire followed from catheter end", result.status)
        self.assertLess(np.hypot(result.catheter_tip[0] - 100, result.catheter_tip[1] - 200), 12)
        self.assertLess(np.hypot(result.tip_xy[0] - WIRE_TIP[0], result.tip_xy[1] - WIRE_TIP[1]), 5)
        np.testing.assert_allclose(result.tangent, [1, 0], atol=0.1)
        self.assertTrue(result.catheter[250:340, 96:105].all())
        # Neither a catheter wall nor the decoy line below it is taken as wire.
        self.assertFalse(result.wire_mask[220:].any())
        self.assertGreater(result.wire_mask[165:176, 130:250].any(axis=0).mean(), 0.95)

    def test_without_goal_falls_back_to_catheter_proximity(self):
        clean, ignore, margin = _prepare_frame(catheter_frame())
        result = anchored_wire(clean, ignore, None, margin=margin)
        self.assertIn("catheter proximity", result.status)
        self.assertLess(np.hypot(result.tip_xy[0] - WIRE_TIP[0], result.tip_xy[1] - WIRE_TIP[1]), 5)

    def test_panel_shows_four_tiles(self):
        frame = catheter_frame()
        panel, seconds = anchored_panel(frame.convert("RGB"), GOAL)
        self.assertEqual(panel.width, 4 * frame.width)
        self.assertGreaterEqual(seconds, 0)


if __name__ == "__main__":
    unittest.main()

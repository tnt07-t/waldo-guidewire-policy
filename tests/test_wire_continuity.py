"""Invented-mask checks for the optional direction-aware comparison."""

import unittest

import numpy as np

from guidewire.diagnostics.wire_continuity import prune_wire_links


class WireContinuityTests(unittest.TestCase):
    def test_keeps_forward_links_and_a_gentle_bend_but_drops_sideways_links(self):
        anchor = np.zeros((100, 110), dtype=bool)
        anchor[50:53, 15:40] = True
        forward = np.zeros_like(anchor)
        forward[51:54, 46:72] = True
        bend = np.zeros_like(anchor)
        for x in range(78, 101):
            y = 53 + (x - 78) // 3
            bend[y - 1:y + 2, x] = True
        sideways = np.zeros_like(anchor)
        sideways[59:62, 18:39] = True
        mask = anchor | forward | bend | sideways

        for rotations in (0, 1, 2, 3):
            with self.subTest(rotations=rotations):
                kept = prune_wire_links(
                    np.rot90(mask, rotations), np.rot90(anchor, rotations),
                    anchor_is_catheter=False, max_gap=12, max_angle_deg=55,
                )
                expected = np.rot90(anchor | forward | bend, rotations)
                self.assertTrue(np.array_equal(kept, expected))

    def test_catheter_can_seed_a_nearby_piece(self):
        catheter = np.zeros((50, 60), dtype=bool)
        catheter[15:23, 5:24] = True
        wire = np.zeros_like(catheter)
        wire[19:22, 28:48] = True
        kept = prune_wire_links(wire, catheter, anchor_is_catheter=True,
                                max_gap=12, max_angle_deg=55)
        self.assertTrue(np.array_equal(kept, wire))

    def test_no_anchor_leaves_no_direction_aware_estimate(self):
        wire = np.ones((20, 40), dtype=bool)
        kept = prune_wire_links(wire, np.zeros_like(wire), anchor_is_catheter=False,
                                max_gap=12, max_angle_deg=55)
        self.assertFalse(kept.any())


if __name__ == "__main__":
    unittest.main()

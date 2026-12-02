"""Invented-input checks for guidewire/diagnostics/wire_segmenter.py (no real images)."""

import unittest

import numpy as np
import torch

from guidewire.diagnostics.wire_segmenter import (
    WireNet, mark_targets, predict, sample_batch, segmentation_loss, train_wire_net,
)


class TargetTests(unittest.TestCase):
    def test_polyline_and_tip(self):
        targets, known = mark_targets([(30, 20), (10, 20)], (40, 50))
        self.assertTrue(known)
        self.assertEqual(targets.shape, (2, 40, 50))
        self.assertTrue((targets[0, 20, 12:29] == 1).all())
        self.assertEqual(np.unravel_index(int(targets[1].argmax()), (40, 50)), (20, 30))

    def test_tip_only_has_unknown_wire(self):
        targets, known = mark_targets([(5, 6)], (20, 20))
        self.assertFalse(known)
        self.assertEqual(float(targets[0].max()), 0.0)
        with self.assertRaises(ValueError):
            mark_targets([], (20, 20))


class NetTests(unittest.TestCase):
    def test_output_matches_odd_input_size(self):
        with torch.inference_mode():
            self.assertEqual(WireNet(width=4)(torch.zeros(1, 3, 45, 51)).shape, (1, 2, 45, 51))

    def test_unknown_wire_does_not_affect_the_loss(self):
        targets, known = torch.zeros(1, 2, 8, 8), torch.tensor([0.0])
        first, second = torch.zeros(1, 2, 8, 8), torch.zeros(1, 2, 8, 8)
        second[:, 0] = 5.0
        self.assertEqual(float(segmentation_loss(first, targets, known)),
                         float(segmentation_loss(second, targets, known)))

    def test_short_training_run(self):
        image = np.full((3, 64, 72), 0.7, dtype=np.float32)
        image[:, 30:33, 10:50] = 0.2
        targets, known = mark_targets([(49, 31), (10, 31)], (64, 72))
        images, labels, flags = sample_batch([image], [targets], [known],
                                             np.random.default_rng(0), patch=32, batch=4)
        self.assertEqual((images.shape, labels.shape, flags.shape),
                         ((4, 3, 32, 32), (4, 2, 32, 32), (4,)))
        net, losses = train_wire_net([image], [targets], [known], steps=12, device="cpu",
                                     patch=32, batch=4)
        self.assertTrue(np.isfinite(losses).all())
        wire, tip, (x, y) = predict(net, image, np.zeros((64, 72), dtype=bool))
        self.assertEqual(wire.shape, (64, 72))
        self.assertTrue(0 <= x < 72 and 0 <= y < 64)


if __name__ == "__main__":
    unittest.main()

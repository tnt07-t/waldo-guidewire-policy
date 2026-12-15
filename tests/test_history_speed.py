"""The fast history geometry (cached graph, bounded goal search, sparse masks) equals the original."""

import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch

from guidewire.geometry import descriptors, fields
from guidewire.geometry.descriptors import GOAL_FACTOR, fill_missing, frame_maps, frame_series, wire_maps
from guidewire.geometry.fields import (
    GoalField, along_vessel, coarse_cost, coarse_node, grid_graph, grid_topology, sample_coarse,
    search_field, symmetric_grid_graph,
)


def original_frame_series(wire, roadmap, recurring, goal_field, goal_xy, depth, time):
    """The series before the bounded search, kept verbatim as the reference."""
    route, distance, found = [], [], []
    for mask in recurring[1:]:
        ys, xs = np.nonzero(mask)
        found.append(len(ys) > 0)
        if len(ys):
            points = np.stack((xs, ys), 1)
            route.append(sample_coarse(goal_field, points, GOAL_FACTOR).min())
            distance.append(np.hypot(xs - goal_xy[0], ys - goal_xy[1]).min())
        else:
            route.append(np.nan)
            distance.append(np.nan)
    found = np.asarray(found)
    far = float(np.quantile(goal_field[np.isfinite(goal_field)], 0.95))
    diagonal = float(np.hypot(*recurring.shape[1:]))
    history = wire[1:]
    on_vessel = ((history * roadmap).sum((1, 2)) / history.sum((1, 2)).clamp_min(1e-6)).cpu().numpy()
    return np.stack((
        np.asarray(depth, dtype=np.float64), np.asarray(time, dtype=np.float64),
        fill_missing(route, found, far), fill_missing(distance, found, diagonal),
        on_vessel, found.astype(np.float64),
    ), 1).astype(np.float32)


def vessel_roadmap(shape, seed=0):
    """Two curved bright vessels with a little background, 0-1."""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[:shape[0], :shape[1]].astype(np.float64)
    centre = shape[0] / 2 + shape[0] / 5 * np.sin(xs / shape[1] * 5)
    branch = shape[1] / 3 + shape[1] / 6 * np.cos(ys / shape[0] * 4)
    roadmap = np.maximum(np.exp(-(ys - centre) ** 2 / 18), np.exp(-(xs - branch) ** 2 / 12))
    roadmap = np.clip(roadmap + rng.uniform(0, 0.08, shape), 0, 1)
    return torch.tensor(roadmap, dtype=torch.float32)


def masks_along(roadmap, counts, seed=0):
    """Boolean [1 + F, H, W]: frame 0 empty, then ``counts[i]`` vessel pixels per frame."""
    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(roadmap.numpy().reshape(-1) > 0.5)
    masks = np.zeros((1 + len(counts), *roadmap.shape), dtype=bool)
    for frame, count in enumerate(counts, start=1):
        masks[frame].reshape(-1)[rng.choice(candidates, count, replace=False)] = True
    return masks


class GraphTests(unittest.TestCase):
    def test_symmetric_graph_stores_each_reference_edge_both_ways(self):
        rng = np.random.default_rng(0)
        for shape in ((1, 7), (6, 1), (5, 9), (13, 11)):
            for step in (4, 8):
                cost = rng.uniform(1, 21, shape)
                reference = grid_graph(cost, step)
                both = (reference + reference.T).toarray()
                np.testing.assert_array_equal(symmetric_grid_graph(cost, step).toarray(), both)

    def test_topology_is_cached_per_shape(self):
        self.assertIs(grid_topology((9, 12)), grid_topology((9, 12)))
        indptr, indices = grid_topology((9, 12))[:2]
        for row in range(9 * 12):
            self.assertTrue(np.all(np.diff(indices[indptr[row]:indptr[row + 1]]) > 0))

    def test_fast_search_is_bitwise_equal_to_reference(self):
        rng = np.random.default_rng(1)
        for shape in ((1, 9), (17, 23), (40, 31)):
            cost = 1.05 / (rng.uniform(0, 1, shape) + 0.05)
            nodes = rng.choice(shape[0] * shape[1], 3, replace=False)
            np.testing.assert_array_equal(search_field(cost, nodes, 4),
                                          search_field(cost, nodes, 4, exact=True))

    def test_along_vessel_default_equals_exact(self):
        roadmap = vessel_roadmap((130, 170))
        sources = np.array([[20.0, 64.0], [150.0, 30.0], [0.0, 129.0]])
        for factor in (4, 8):
            np.testing.assert_array_equal(along_vessel(roadmap, sources, factor),
                                          along_vessel(roadmap, sources, factor, exact=True))

    def test_non_finite_cost_uses_the_reference_graph(self):
        cost = np.ones((5, 6))
        cost[2, 3] = np.nan
        with mock.patch.object(fields, "grid_graph", wraps=grid_graph) as reference:
            search_field(cost, [0], 4)
        reference.assert_called_once()


class GoalFieldTests(unittest.TestCase):
    def setUp(self):
        self.cost = coarse_cost(vessel_roadmap((200, 260)), GOAL_FACTOR)
        self.goal = np.array([30.0, 100.0])
        self.full = along_vessel(vessel_roadmap((200, 260)), self.goal[None], GOAL_FACTOR,
                                 exact=True)[0].reshape(-1)

    def node_sets(self):
        rng = np.random.default_rng(2)
        count = self.cost.size
        source = int(coarse_node(self.goal, GOAL_FACTOR, self.cost.shape)[0])
        return [rng.choice(count, 5), np.array([source]), np.array([], dtype=np.int64),
                np.array([count - 1]), rng.choice(count, 40)]

    def expected(self, sets):
        return np.array([self.full[nodes].min() if len(nodes) else np.nan for nodes in sets])

    def test_nearest_equals_full_field_minima(self):
        sets = self.node_sets()
        np.testing.assert_array_equal(GoalField(self.cost, self.goal, GOAL_FACTOR).nearest(sets),
                                      self.expected(sets))

    def test_growing_and_falling_back_to_a_full_search(self):
        sets = self.node_sets()

        class Tight(GoalField):
            SLACK, MARGIN, GROWTH, ATTEMPTS = 0.0, 1, 1.5, 2

        tight = Tight(self.cost, self.goal, GOAL_FACTOR)
        np.testing.assert_array_equal(tight.nearest(sets), self.expected(sets))
        self.assertEqual(tight.limit, np.inf)
        near = Tight(self.cost, self.goal, GOAL_FACTOR)
        np.testing.assert_array_equal(near.nearest(sets[1:3]), self.expected(sets[1:3]))
        self.assertLess(near.limit, np.inf)
        np.testing.assert_array_equal(near.nearest(sets), self.expected(sets))
        np.testing.assert_array_equal(near.full().reshape(-1), self.full)

    def test_wrapped_full_field(self):
        sets = self.node_sets()
        wrapped = GoalField.from_field(self.full.reshape(self.cost.shape), GOAL_FACTOR)
        np.testing.assert_array_equal(wrapped.nearest(sets), self.expected(sets))


class SeriesTests(unittest.TestCase):
    def check(self, counts):
        roadmap = vessel_roadmap((150, 190), seed=3)
        recurring = masks_along(roadmap, counts, seed=4)
        wire = torch.from_numpy(recurring).float()
        goal = np.array([170.0, 75.0])
        depth, time = list(np.linspace(-5, 0, len(counts))), list(np.linspace(-2, 0, len(counts)))
        field = along_vessel(roadmap, goal[None], GOAL_FACTOR, exact=True)[0]
        expected = original_frame_series(wire, roadmap, recurring, field, goal, depth, time)
        pixels = [np.divmod(np.flatnonzero(mask), mask.shape[1]) for mask in recurring[1:]]
        search = GoalField(coarse_cost(roadmap, GOAL_FACTOR), goal, GOAL_FACTOR)
        for actual in (
            frame_series(wire, roadmap, recurring, field, goal, depth, time),
            frame_series(wire, roadmap, recurring, search, goal, depth, time),
            frame_series(wire, roadmap, None, GoalField(coarse_cost(roadmap, GOAL_FACTOR), goal,
                                                        GOAL_FACTOR), goal, depth, time, pixels=pixels),
            frame_series(wire_maps(pixels, roadmap.shape, "cpu"), roadmap, None, search, goal, depth,
                         time, pixels=pixels),
        ):
            np.testing.assert_array_equal(actual, expected)

    def test_six_frames_with_gaps(self):
        self.check([30, 0, 12, 1, 0, 25])

    def test_four_and_three_frames(self):
        self.check([0, 9, 4, 0])
        self.check([5, 5, 5])

    def test_no_wire_uses_the_full_field_quantile(self):
        self.check([0, 0, 0, 0, 0, 0])

    def test_wire_maps_equal_uploaded_masks(self):
        recurring = masks_along(vessel_roadmap((40, 50)), [7, 0, 3], seed=5)
        pixels = [np.nonzero(mask) for mask in recurring[1:]]
        torch.testing.assert_close(wire_maps(pixels, (40, 50), "cpu"),
                                   torch.from_numpy(recurring).float(), rtol=0, atol=0)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA only")
    def test_cuda_series_matches_dense_upload(self):
        roadmap = vessel_roadmap((1050, 1065), seed=6).cuda()
        recurring = masks_along(roadmap.cpu(), [400, 0, 380, 390, 0, 410], seed=7)
        goal = np.array([900.0, 300.0])
        depth, time = list(np.linspace(-5, 0, 6)), list(np.linspace(-2, 0, 6))
        field = along_vessel(roadmap, goal[None], GOAL_FACTOR, exact=True)[0]
        dense = torch.from_numpy(recurring).cuda().float()
        expected = original_frame_series(dense, roadmap, recurring, field, goal, depth, time)
        pixels = [np.divmod(np.flatnonzero(mask), mask.shape[1]) for mask in recurring[1:]]
        maps = wire_maps(pixels, recurring.shape[1:], "cuda")
        self.assertTrue(torch.equal(maps, dense))
        search = GoalField(coarse_cost(roadmap, GOAL_FACTOR), goal, GOAL_FACTOR)
        actual = frame_series(maps, roadmap, None, search, goal, depth, time, pixels=pixels)
        np.testing.assert_array_equal(actual, expected)


class FrameMapsTests(unittest.TestCase):
    def test_supplied_masks_skip_the_unused_wire_response(self):
        rng = np.random.default_rng(8)
        images = [Image.fromarray(rng.integers(60, 200, (96, 128), dtype=np.uint8)).convert("RGB")
                  for _ in range(7)]
        masks = masks_along(torch.ones(96, 128), [5, 6, 0, 7, 8, 9], seed=9)
        kept = frame_maps(images, None, "cpu", wire_masks=list(masks), preserve_wire_response=True)
        with mock.patch.object(descriptors.wire_enhancement, "_respond") as respond:
            wire, vessel, ignore, recurring = frame_maps(images, None, "cpu", wire_masks=list(masks))
        respond.assert_not_called()
        self.assertTrue(torch.equal(wire, torch.from_numpy(masks.astype(np.float32))))
        self.assertTrue(torch.equal(vessel, kept[1]))
        self.assertTrue(torch.equal(ignore, kept[2]))
        np.testing.assert_array_equal(recurring, kept[3])


if __name__ == "__main__":
    unittest.main()

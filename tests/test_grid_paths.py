"""Device grid shortest paths against scipy's Dijkstra on the same graphs."""

import unittest

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

from guidewire.geometry import grid_paths


def scipy_graph(weights):
    """The undirected scipy graph of ``grid_paths`` edge-cost maps."""
    height, width = weights[0].shape
    ids = np.arange(height * width).reshape(height, width)
    tails, heads, costs = [], [], []
    for weight, (dy, dx) in zip(weights, grid_paths.STEPS):
        rows, cols = np.nonzero(np.isfinite(weight))
        tails.append(ids[rows, cols])
        heads.append(ids[rows + dy, cols + dx])
        costs.append(weight[rows, cols])
    return csr_matrix((np.concatenate(costs), (np.concatenate(tails), np.concatenate(heads))),
                      shape=(ids.size, ids.size))


def random_weights(height, width, rng, *, missing=0.0):
    """Edge-cost maps with inf off the grid and, at rate ``missing``, on cut edges."""
    weights = []
    for dy, dx in grid_paths.STEPS:
        weight = rng.uniform(0.5, 20.0, (height, width))
        rows, cols = np.mgrid[0:height, 0:width]
        outside = (rows + dy >= height) | (cols + dx < 0) | (cols + dx >= width)
        weight[outside | (rng.random((height, width)) < missing)] = np.inf
        weights.append(weight)
    return weights


class GridPathTests(unittest.TestCase):
    def test_distances_match_dijkstra_with_and_without_cut_edges(self):
        rng = np.random.default_rng(0)
        for height, width, missing in ((1, 1, 0.0), (1, 9, 0.0), (7, 1, 0.3), (23, 31, 0.0),
                                       (31, 23, 0.35), (40, 40, 0.55)):
            weights = random_weights(height, width, rng, missing=missing)
            sources = rng.integers(0, height * width, size=3)
            expected = dijkstra(scipy_graph(weights), directed=False, indices=sources)
            found = grid_paths.shortest_distances([torch.from_numpy(w) for w in weights], sources)
            with self.subTest(height=height, width=width, missing=missing):
                self.assertEqual(found.shape, (3, height, width))
                np.testing.assert_array_equal(np.isinf(found.numpy()), np.isinf(expected.reshape(3, height, width)))
                np.testing.assert_allclose(found.numpy(), expected.reshape(3, height, width),
                                           rtol=1e-9, atol=1e-6)

    def test_winding_corridor_needs_many_turns(self):
        # A serpentine corridor: the shortest path turns at every row.
        height, width = 21, 15
        open_ = np.zeros((height, width), dtype=bool)
        open_[::2] = True
        for row in range(1, height, 2):
            open_[row, width - 1 if row % 4 == 1 else 0] = True
        weights = []
        for dy, dx in grid_paths.STEPS:
            weight = np.full((height, width), np.inf)
            rows, cols = np.nonzero(open_)
            inside = (rows + dy < height) & (cols + dx >= 0) & (cols + dx < width)
            rows, cols = rows[inside], cols[inside]
            joined = open_[rows + dy, cols + dx]
            weight[rows[joined], cols[joined]] = np.hypot(dy, dx)
            weights.append(weight)
        expected = dijkstra(scipy_graph(weights), directed=False, indices=[0])
        found = grid_paths.shortest_distances([torch.from_numpy(w) for w in weights], [0])
        np.testing.assert_allclose(found.numpy().ravel(), expected.ravel(), rtol=1e-9, atol=1e-6)

    def test_traced_path_is_a_shortest_path(self):
        rng = np.random.default_rng(3)
        height, width = 30, 26
        weights = random_weights(height, width, rng, missing=0.3)
        tensors = [torch.from_numpy(w) for w in weights]
        source = 5 * width + 4
        distance = grid_paths.shortest_distances(tensors, [source])[0]
        previous = grid_paths.predecessors(distance, tensors).numpy()
        reachable = np.flatnonzero(np.isfinite(distance.numpy().ravel()))
        self.assertGreater(len(reachable), 1)
        graph = scipy_graph(weights).toarray()
        graph = np.where(graph > 0, graph, graph.T)
        for target in rng.choice(reachable, size=10, replace=False):
            path = grid_paths.trace_path(previous, source, int(target))
            with self.subTest(target=int(target)):
                self.assertEqual((path[0], path[-1]), (source, int(target)))
                length = sum(graph[a, b] for a, b in zip(path, path[1:]))
                self.assertAlmostEqual(length, float(distance.reshape(-1)[target]), delta=1e-6)

    def test_unreachable_target_has_no_path(self):
        weights = [np.full((3, 3), np.inf) for _ in grid_paths.STEPS]
        tensors = [torch.from_numpy(w) for w in weights]
        distance = grid_paths.shortest_distances(tensors, [0])[0]
        self.assertTrue(np.isinf(distance.numpy().ravel()[1:]).all())
        self.assertIsNone(grid_paths.trace_path(grid_paths.predecessors(distance, tensors).numpy(), 0, 8))

    def test_vessel_route_is_as_short_as_scipys(self):
        from guidewire.diagnostics import single_frame_geometry as geo

        rng = np.random.default_rng(11)
        response = np.clip(ndimage.gaussian_filter(rng.random((120, 150)), 4) * 4 - 1.4, 0, 1).astype(np.float32)
        ignore = np.zeros(response.shape, dtype=bool)
        ignore[40:80, 60:66] = True
        strength, blocked, centers = geo._route_grid(response, ignore)
        nodes = ~blocked & (strength >= geo.VESSEL_MIN)
        starts, stops, costs = geo._route_edges(strength.numpy(), nodes.numpy(), blocked.numpy(), centers)
        graph = csr_matrix((costs, (starts, stops)), shape=(nodes.numel(), nodes.numel()))
        cells = np.flatnonzero(nodes.numpy())
        self.assertGreater(len(cells), 50)
        source = int(cells[0])
        expected = dijkstra(graph, directed=False, indices=source)
        dense = graph.toarray()
        dense = np.where(dense > 0, dense, dense.T)
        lookup = {tuple(center): index for index, center in enumerate(centers.reshape(-1, 2))}
        for target in rng.choice(cells, size=8, replace=False):
            route = geo._trace(strength, nodes, blocked, centers, source, int(target))
            with self.subTest(target=int(target)):
                if not np.isfinite(expected[target]):
                    self.assertIsNone(route)
                    continue
                path = [lookup[tuple(point)] for point in route]
                self.assertEqual((path[0], path[-1]), (source, int(target)))
                length = sum(dense[a, b] for a, b in zip(path, path[1:]))
                self.assertAlmostEqual(length, expected[target], delta=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_dijkstra(self):
        rng = np.random.default_rng(7)
        weights = random_weights(90, 110, rng, missing=0.2)
        sources = rng.integers(0, 90 * 110, size=16)
        expected = dijkstra(scipy_graph(weights), directed=False, indices=sources)
        found = grid_paths.shortest_distances([torch.from_numpy(w).cuda() for w in weights], sources)
        np.testing.assert_allclose(found.cpu().numpy(), expected.reshape(16, 90, 110), rtol=1e-9, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

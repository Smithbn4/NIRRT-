"""Probability eligibility, source mixture, and RRT* target/edge semantics."""
import unittest
from unittest.mock import patch

import numpy as np

from datasets.grid_map import GridMap
from path_planning_classes.nrrt_star_gng_2d import NRRTStarGNG2D
from plan import prepare_planner, run_planner


class HeatmapNetwork:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def classify_path_points(self, mask, start, goal):
        self.calls += 1
        # Match the real wrapper's class decision. The planner must still be
        # able to admit pixels below 0.5 if its configurable threshold is lower.
        positive = self.scores > 0.5
        return np.flip(np.argwhere(positive), axis=1), positive, self.scores


class NeuralSamplingTests(unittest.TestCase):
    def setUp(self):
        self.grid = GridMap(np.ones((12, 35)))

    def planner(self, scores, rate=1, threshold=0.5):
        return NRRTStarGNG2D((2, 6), (32, 6), 10, 100, self.grid,
                             HeatmapNetwork(scores), rate, threshold)

    def test_probability_threshold_is_inclusive_and_can_be_below_argmax_cutoff(self):
        scores = np.zeros_like(self.grid.binary_mask)
        scores[6, 2:8] = [0.25, 0.5, 0.75, 0.9, 1, 0.5]
        for threshold in (0, 0.25, 0.5, 0.75, 1):
            with self.subTest(threshold=threshold):
                planner = self.planner(scores, threshold=threshold)
                expected = (scores >= threshold) & self.grid.valid_mask
                np.testing.assert_array_equal(planner.neural_mask, expected)
                self.assertEqual(set(map(tuple, planner.guidance)),
                                 set(map(tuple, np.flip(np.argwhere(expected), axis=1))))
                self.assertIs(planner.path_score, scores)

    def test_threshold_never_admits_obstacles_or_clearance_pixels(self):
        mask = np.ones((12, 35))
        mask[5, 18] = 0
        self.grid = GridMap(mask, clearance=1)
        scores = np.ones_like(mask)
        planner = self.planner(scores, threshold=1)
        np.testing.assert_array_equal(planner.neural_mask, self.grid.valid_mask)
        for _ in range(100):
            self.assertTrue(self.grid.is_valid(planner.generate_random_node()))

    def test_rate_one_samples_only_pixels_meeting_the_probability_threshold(self):
        scores = np.full_like(self.grid.binary_mask, 0.2)
        scores[6, 8:20] = 0.9
        planner = self.planner(scores, threshold=0.8)
        with patch.object(self.grid, 'sample_free', side_effect=AssertionError('Uniform sampling is forbidden')):
            for _ in range(100):
                x, y = planner.generate_random_node().astype(int)
                self.assertGreaterEqual(scores[y, x], 0.8)
        self.assertEqual(planner.neural_samples, 100)
        self.assertEqual(planner.uniform_samples, 0)
        self.assertEqual(planner.skipped_neural_samples, 0)

    def test_empty_neural_selections_do_not_change_the_requested_source_mixture(self):
        planner = self.planner(np.zeros_like(self.grid.binary_mask), rate=0.5)
        with patch('numpy.random.random', side_effect=[0.1, 0.9, 0.49, 0.5]):
            targets = [planner.generate_random_node() for _ in range(4)]
        self.assertIsNone(targets[0])
        self.assertIsNone(targets[2])
        self.assertTrue(self.grid.is_valid(targets[1]))
        self.assertTrue(self.grid.is_valid(targets[3]))
        self.assertEqual(planner.neural_samples, 0)
        self.assertEqual(planner.uniform_samples, 2)
        self.assertEqual(planner.skipped_neural_samples, 2)

    def test_nonempty_neural_and_uniform_choices_follow_sampling_rate(self):
        planner = self.planner(np.full_like(self.grid.binary_mask, 0.9), rate=0.5, threshold=0.8)
        with patch('numpy.random.random', side_effect=[0.49, 0.5, 0, 0.99]):
            for _ in range(4):
                self.assertTrue(self.grid.is_valid(planner.generate_random_node()))
        self.assertEqual(planner.neural_samples, 2)
        self.assertEqual(planner.uniform_samples, 2)
        self.assertEqual(planner.skipped_neural_samples, 0)

    def test_rate_one_and_empty_heatmap_cannot_expand_using_uniform_targets(self):
        planner = self.planner(np.full_like(self.grid.binary_mask, 0.7), threshold=0.8)
        with patch.object(self.grid, 'sample_free', side_effect=AssertionError('Uniform sampling is forbidden')):
            path = run_planner(planner)
        self.assertEqual(len(path), 0)
        self.assertEqual(planner.num_vertices, 1)
        self.assertEqual(planner.neural_samples, 0)
        self.assertEqual(planner.uniform_samples, 0)
        self.assertEqual(planner.skipped_neural_samples, planner.iterations_run)

    def test_mixed_mode_can_connect_neural_targets_across_low_probability_free_space(self):
        scores = np.zeros_like(self.grid.binary_mask)
        scores[6, 2:6] = scores[6, 29:33] = 0.9
        planner = self.planner(scores, rate=0.99, threshold=0.8)
        np.random.seed(3)
        with patch('numpy.random.random', return_value=0):
            path = run_planner(planner)
        self.assertGreater(len(path), 0)
        self.assertEqual(planner.uniform_samples, 0)
        cells = {cell for a, b in zip(path[:-1], path[1:]) for cell in self.grid.segment_cells(a, b)}
        self.assertTrue(any(scores[y, x] < 0.8 for x, y in cells))

    def test_rate_one_cannot_bridge_disconnected_neural_islands(self):
        scores = np.zeros_like(self.grid.binary_mask)
        scores[6, 2:6] = scores[6, 29:33] = 0.9
        planner = self.planner(scores, threshold=0.8)
        np.random.seed(3)
        path = run_planner(planner)
        self.assertEqual(len(path), 0)
        self.assertEqual(planner.uniform_samples, 0)
        for index in range(1, planner.num_vertices):
            parent = planner.vertex_parents[index]
            self.assertFalse(planner.is_collision(planner.vertices[parent], planner.vertices[index]))

    def test_strict_path_and_all_retained_edges_meet_threshold_in_a_connected_corridor(self):
        scores = np.zeros_like(self.grid.binary_mask)
        for rows, columns in [(slice(5, 8), slice(1, 9)), (slice(2, 8), slice(6, 9)),
                              (slice(2, 5), slice(6, 29)), (slice(2, 8), slice(26, 29)),
                              (slice(5, 8), slice(26, 34))]:
            scores[rows, columns] = 0.9
        planner = NRRTStarGNG2D((2, 6), (32, 6), 6, 600, self.grid, HeatmapNetwork(scores), 1, 0.8)
        np.random.seed(3)
        path = run_planner(planner)
        self.assertGreater(len(path), 0)
        for a, b in zip(path[:-1], path[1:]):
            self.assertTrue(all(scores[y, x] >= 0.8 for x, y in self.grid.segment_cells(a, b)))
        for index in range(1, planner.num_vertices):
            parent = planner.vertex_parents[index]
            self.assertFalse(planner.is_collision(planner.vertices[parent], planner.vertices[index]))
        self.assertEqual(planner.uniform_samples, 0)

    def test_pruning_preserves_rewired_parents_with_higher_indices(self):
        network = HeatmapNetwork(np.full_like(self.grid.binary_mask, 0.9))
        planner = NRRTStarGNG2D((2, 6), (32, 6), 10, 100, self.grid, network, 1, 0.8)
        planner.vertices[:5] = [(2, 6), (12, 6), (22, 6), (12, 9), (7, 6)]
        planner.vertex_parents[:5] = [0, 4, 1, 0, 0]
        planner.num_vertices = 5
        planner.goal_candidates = {2}
        self.assertAlmostEqual(planner.cost(1), 10)
        network.scores = network.scores.copy()
        network.scores[:, 17] = 0.1
        planner.update_guidance(self.grid)
        np.testing.assert_array_equal(planner.vertices[:4], [(2, 6), (12, 6), (12, 9), (7, 6)])
        np.testing.assert_array_equal(planner.vertex_parents[:4], [0, 3, 0, 0])
        self.assertEqual(planner.num_vertices, 4)
        self.assertEqual(planner.pruned_vertices, 1)
        self.assertEqual(planner.invalidated_solutions, 1)
        self.assertAlmostEqual(planner.cost(1), 10)
        self.assertIsNone(planner.search_goal_parent())

    def test_start_and_goal_must_both_meet_probability_threshold(self):
        for point in ((2, 6), (32, 6)):
            with self.subTest(point=point):
                scores = np.full_like(self.grid.binary_mask, 0.9)
                scores[point[1], point[0]] = 0.1
                planner = self.planner(scores, threshold=0.8)
                self.assertEqual(len(run_planner(planner)), 0)

    def test_direct_goal_connection_does_not_require_a_sample(self):
        scores = np.zeros_like(self.grid.binary_mask)
        scores[6, 2:9] = 0.9
        planner = NRRTStarGNG2D((2, 6), (8, 6), 10, 100, self.grid,
                                HeatmapNetwork(scores), 1, 0.8)
        path = run_planner(planner, stop_on_first=True)
        np.testing.assert_array_equal(path, [[2, 6], [8, 6]])
        self.assertEqual(planner.neural_samples+planner.uniform_samples+planner.skipped_neural_samples, 0)

    def test_direct_goal_connection_cannot_cross_a_low_probability_gap(self):
        scores = np.zeros_like(self.grid.binary_mask)
        scores[6, 2] = scores[6, 8] = 0.9
        planner = NRRTStarGNG2D((2, 6), (8, 6), 10, 100, self.grid,
                                HeatmapNetwork(scores), 1, 0.8)
        self.assertIsNone(planner.search_goal_parent())
        self.assertEqual(len(run_planner(planner)), 0)

    def test_invalid_threshold_is_rejected_before_network_inference(self):
        for threshold in (-0.1, 1.1, float('nan'), float('inf')):
            with self.subTest(threshold=threshold):
                network = HeatmapNetwork(np.ones_like(self.grid.binary_mask))
                with self.assertRaises(ValueError):
                    prepare_planner(self.grid, (2, 6), (32, 6), wrapper=network,
                                    neural_probability_threshold=threshold, device='cpu')
                self.assertEqual(network.calls, 0)


if __name__ == '__main__':
    unittest.main()

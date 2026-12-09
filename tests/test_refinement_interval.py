"""Iteration checkpoints for expensive ellipse masking and neural inference."""
import queue
import threading
import unittest
from unittest.mock import patch

import numpy as np

from datasets.grid_map import GridMap
from gui import PlanningApp
from path_planning_classes.nirrt_star_gng_2d import NIRRTStarGNG2D
from path_planning_utils.custom_map import MapSpec
from plan import prepare_planner, run_planner


class Network:
    def __init__(self):
        self.masks = []

    def classify_path_points(self, mask, start, goal):
        self.masks.append(mask.copy())
        scores = np.full_like(mask, 0.9)
        return np.flip(np.argwhere(mask), axis=1), scores > 0.5, scores


class RefinementIntervalTests(unittest.TestCase):
    # Real RRT* expansions find the first path at iteration 4. Rewiring shortens
    # it at 6 and 7, then a direct corridor reaches the optimal length at 8.
    targets = [(2, 9), (12, 9), (22, 9), (30, 9), (30, 9), (11, 6), (21, 6), (22, 6)]

    def controlled_run(self, interval=5, iterations=12, *, targets=None, cancel_at=None):
        grid = GridMap(np.ones((12, 35)))
        network = Network()
        updates = []

        def refinement(current, stage):
            updates.append((stage, current.iterations_run, current.informed_env.best_length))

        planner = NIRRTStarGNG2D((2, 6), (32, 6), 10, iterations, grid, network,
                                 refinement_interval=interval, refinement_callback=refinement)
        sequence = list(self.targets if targets is None else targets)
        sequence += [sequence[-1]]*max(0, iterations-len(sequence))
        samples = [np.array(point, dtype=float) for point in sequence[:iterations]]
        with patch.object(planner, 'generate_random_node', side_effect=samples):
            path = run_planner(planner, cancel_check=(lambda: planner.iterations_run >= cancel_at)
                                if cancel_at is not None else None)
        return planner, network, updates, path

    def test_first_refresh_is_immediate_and_later_improvements_are_batched(self):
        planner, network, updates, path = self.controlled_run(interval=5)
        self.assertEqual([row[0] for row in planner.convergence_history], [4, 6, 7, 8])
        self.assertEqual(planner.refinement_iterations, [4, 9])
        self.assertEqual([(stage, iteration) for stage, iteration, _ in updates],
                         [('mask', 4), ('guidance', 4), ('mask', 9), ('guidance', 9)])
        self.assertEqual(len(network.masks), 3)  # Initial map plus two refreshes.
        self.assertAlmostEqual(updates[-1][2], 30)
        self.assertAlmostEqual(planner.get_path_len(path), 30)
        self.assertTrue(all(not planner.env.is_collision(a, b) for a, b in zip(path[:-1], path[1:])))

    def test_interval_one_restores_refresh_on_every_improvement(self):
        planner, network, _, path = self.controlled_run(interval=1)
        self.assertEqual(planner.refinement_iterations, [4, 6, 7, 8])
        self.assertEqual(planner.refinement_updates, len(planner.convergence_history))
        self.assertEqual(len(network.masks), 5)
        self.assertAlmostEqual(planner.get_path_len(path), 30)

    def test_unchanged_path_does_not_repeat_inference_at_checkpoints(self):
        targets = self.targets[:4]+[self.targets[3]]*11
        planner, network, _, path = self.controlled_run(interval=5, iterations=15, targets=targets)
        self.assertEqual(planner.refinement_iterations, [4])
        self.assertEqual(len(network.masks), 2)
        self.assertGreater(len(path), 0)

    def test_checks_remain_on_schedule_after_an_unchanged_checkpoint(self):
        targets = self.targets[:4]+[self.targets[3]]*5+[(11, 6), (21, 6), (22, 6)]
        planner, network, _, path = self.controlled_run(interval=5, iterations=15, targets=targets)
        self.assertEqual(planner.refinement_iterations, [4, 14])
        self.assertEqual(len(network.masks), 3)
        self.assertAlmostEqual(planner.get_path_len(path), 30)

    def test_partial_final_interval_does_not_force_extra_inference(self):
        planner, network, _, path = self.controlled_run(interval=5, iterations=8)
        self.assertEqual(planner.refinement_iterations, [4])
        self.assertEqual(len(network.masks), 2)
        self.assertAlmostEqual(planner.get_path_len(path), 30)
        self.assertGreater(planner.informed_env.best_length, planner.get_path_len(path))
        self.assertTrue(all(not planner.env.is_collision(a, b) for a, b in zip(path[:-1], path[1:])))

    def test_cancel_before_checkpoint_retains_path_without_extra_inference(self):
        planner, network, _, path = self.controlled_run(interval=5, iterations=20, cancel_at=8)
        self.assertTrue(planner.cancelled)
        self.assertEqual(planner.iterations_run, 8)
        self.assertEqual(planner.refinement_iterations, [4])
        self.assertEqual(len(network.masks), 2)
        self.assertAlmostEqual(planner.get_path_len(path), 30)

    def test_root_solution_refreshes_at_iteration_zero(self):
        network = Network()
        planner = NIRRTStarGNG2D((2, 6), (8, 6), 10, 12, GridMap(np.ones((12, 35))), network)
        path = run_planner(planner)
        self.assertEqual(planner.refinement_iterations, [0])
        self.assertEqual(len(network.masks), 2)
        self.assertAlmostEqual(planner.get_path_len(path), 6)

    def test_delayed_refresh_still_prunes_paths_at_neural_rate_one(self):
        class ChangingNetwork(Network):
            def classify_path_points(self, mask, start, goal):
                coordinates, prediction, scores = super().classify_path_points(mask, start, goal)
                if len(self.masks) >= 3:
                    scores.fill(0.7)
                return coordinates, prediction, scores

        network = ChangingNetwork()
        planner = NIRRTStarGNG2D((2, 6), (32, 6), 10, 12, GridMap(np.ones((12, 35))), network,
                                 neural_sample_rate=1, neural_probability_threshold=0.8,
                                 refinement_interval=5)
        samples = [np.array(point, float) for point in self.targets+[(22, 6)]*4]
        with patch.object(planner, 'generate_random_node', side_effect=samples):
            path = run_planner(planner)
        self.assertEqual(planner.refinement_iterations, [4, 9])
        self.assertEqual(len(network.masks), 3)
        self.assertEqual(planner.invalidated_solutions, 1)
        self.assertGreater(planner.pruned_vertices, 0)
        self.assertEqual(len(path), 0)
        self.assertIsNotNone(planner.first_solution_seconds)

    def test_invalid_interval_is_rejected_before_network_inference(self):
        grid = GridMap(np.ones((12, 35)))
        for interval in (0, -1, 2.5, 'bad', float('nan'), float('inf')):
            with self.subTest(interval=interval):
                network = Network()
                with self.assertRaises(ValueError):
                    prepare_planner(grid, (2, 6), (32, 6), wrapper=network, device='cpu',
                                    ellipsoid_refinement=True, refinement_interval=interval)
                self.assertEqual(len(network.masks), 0)

    def test_interval_has_no_effect_when_refinement_is_off(self):
        grid = GridMap(np.ones((12, 35)))
        paths = []
        for interval in (1, 100):
            network = Network()
            planner = prepare_planner(grid, (2, 6), (32, 6), wrapper=network, device='cpu',
                                      iterations=40, seed=3, refinement_interval=interval).planner
            paths.append(run_planner(planner))
            self.assertEqual(len(network.masks), 1)
        np.testing.assert_array_equal(paths[0], paths[1])

    def test_worker_reports_interval_and_refresh_iteration_numbers(self):
        app = PlanningApp.__new__(PlanningApp)
        app.events, app.cancel_event = queue.Queue(), threading.Event()
        app._network = Network()
        spec = MapSpec(35, 19, (1, 1), (33, 17))
        app._worker(spec, 100, 8, 100, False, 0.5, True, 0.5, 5)
        events = []
        while not app.events.empty():
            events.append(app.events.get_nowait())
        self.assertFalse([data for event, data in events if event == 'error'])
        result = dict(data for event, data in events if event == 'result')['nrrt']
        self.assertEqual(result['refinement_interval'], 5)
        iterations = result['refinement_iterations']
        self.assertGreater(len(iterations), 0)
        self.assertEqual(iterations[0], result['history'][0][0])
        self.assertTrue(all((iteration-iterations[0]) % 5 == 0 for iteration in iterations))
        self.assertEqual(len(app._network.masks), len(iterations)+1)
        for event, data in events:
            if event == 'refinement':
                self.assertEqual(data['interval'], 5)
                self.assertIn(data['iteration'], iterations)


if __name__ == '__main__':
    unittest.main()

"""Checks for the independent traditional RRT* GUI comparison run."""
import queue
import threading
import unittest
from unittest.mock import patch

import numpy as np

from gui import PlanningApp
from path_planning_classes.rrt_star_2d import RRTStar2D
from path_planning_utils.custom_map import MapSpec, Obstacle


class Network:
    def __init__(self):
        self.calls = 0

    def classify_path_points(self, mask, start, goal):
        self.calls += 1
        return np.flip(np.argwhere(mask), axis=1), mask, np.full_like(mask, 0.8)


class ComparisonWorkerTests(unittest.TestCase):
    def setUp(self):
        self.spec = MapSpec(35, 25, (2, 2), (32, 22),
                            (Obstacle('Rectangle', 14, 6, 3, 11),), clearance=1)
        self.app = PlanningApp.__new__(PlanningApp)
        self.app.events = queue.Queue()
        self.app.cancel_event = threading.Event()
        self.app._network = Network()

    def run_worker(self, *, informed=False, stop_first=False):
        self.app._worker(self.spec, 220, 7, 3, stop_first, 0.5, informed)
        events = []
        while not self.app.events.empty():
            events.append(self.app.events.get_nowait())
        self.assertEqual(events[-1][0], 'done')
        self.assertFalse([data for event, data in events if event == 'error'])
        return events, dict(data for event, data in events if event == 'result')

    def test_traditional_rrt_matches_standalone_and_respects_clearance(self):
        events, results = self.run_worker(informed=True)
        self.assertEqual(set(results), {'astar', 'rrt', 'nrrt'})
        self.assertEqual([data[0] for event, data in events if event == 'result'],
                         ['astar', 'rrt', 'nrrt'])
        rrt = results['rrt']
        np.random.seed(3)
        baseline = RRTStar2D(self.spec.start, self.spec.goal, 7, 220, self.spec.build_grid())
        np.testing.assert_array_equal(rrt['path'], baseline.planning())
        self.assertGreater(len(rrt['path']), 0)
        grid = self.spec.build_grid()
        self.assertTrue(all(not grid.is_collision(a, b) for a, b in zip(rrt['path'][:-1], rrt['path'][1:])))
        self.assertEqual(rrt['iterations'], 220)
        self.assertEqual(rrt['neural_samples'], 0)
        self.assertEqual(rrt['uniform_samples'], 220)
        self.assertAlmostEqual(rrt['total_seconds'], rrt['setup_seconds']+rrt['seconds'])
        self.assertAlmostEqual(rrt['first_with_setup'], rrt['setup_seconds']+rrt['first'])
        self.assertAlmostEqual(rrt['history'][-1][2], rrt['length'])
        self.assertLessEqual(rrt['first'], rrt['best'])
        self.assertLessEqual(rrt['best'], rrt['seconds'])
        self.assertGreater(results['nrrt']['refinement_updates'], 0)
        # The standalone baseline never invoked the loaded neural wrapper.
        self.assertEqual(self.app._network.calls, 1+results['nrrt']['refinement_updates'])

    def test_stop_at_first_applies_to_both_tree_planners(self):
        _, results = self.run_worker(stop_first=True)
        for key in ('rrt', 'nrrt'):
            with self.subTest(planner=key):
                result = results[key]
                self.assertGreater(len(result['path']), 0)
                self.assertLess(result['iterations'], 220)
                self.assertEqual(len(result['history']), 1)
                self.assertEqual(result['first'], result['best'])
        self.assertEqual(self.app._network.calls, 1)

    def test_cancel_during_rrt_retains_baselines_without_starting_inference(self):
        original_draw = RRTStar2D.generate_random_node

        def draw_and_cancel(planner):
            self.app.cancel_event.set()
            return original_draw(planner)

        with patch.object(RRTStar2D, 'generate_random_node', draw_and_cancel):
            _, results = self.run_worker()
        self.assertEqual(set(results), {'astar', 'rrt'})
        self.assertTrue(results['rrt']['cancelled'])
        self.assertEqual(results['rrt']['iterations'], 1)
        self.assertEqual(self.app._network.calls, 0)

    def test_unreachable_map_exhausts_rrt_budget_without_a_solution(self):
        self.spec = MapSpec(35, 25, (2, 2), (32, 22),
                            (Obstacle('Rectangle', 17, 0, 1, 25),))
        _, results = self.run_worker(informed=True)
        for result in results.values():
            self.assertEqual(len(result['path']), 0)
        self.assertEqual(results['rrt']['iterations'], 220)
        self.assertIsNone(results['rrt']['first'])
        self.assertIsNone(results['rrt']['best'])
        self.assertIsNone(results['rrt']['first_with_setup'])
        self.assertEqual(results['nrrt']['refinement_updates'], 0)


if __name__ == '__main__':
    unittest.main()

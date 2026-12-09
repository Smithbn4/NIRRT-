"""Behavioral checks for the optional neural ellipsoid refinement loop."""
import queue
import threading
import unittest
from unittest.mock import patch

import numpy as np

from datasets.grid_map import GridMap
from gui import PlanningApp
from path_planning_classes.nirrt_star_gng_2d import NIRRTStarGNG2D
from path_planning_classes.nrrt_star_gng_2d import NRRTStarGNG2D
from path_planning_utils.custom_map import MapSpec, Obstacle
from path_planning_utils.informed import InformedGridMap
from plan import prepare_planner, run_planner


class RecordingNetwork:
    def __init__(self, empty_after_first=False):
        self.masks = []
        self.scores = []
        self.empty_after_first = empty_after_first

    def classify_path_points(self, mask, start, goal):
        self.masks.append(mask.copy())
        scores = np.full_like(mask, 0.6+0.001*len(self.masks))
        self.scores.append(scores)
        # Deliberately predict occupied and outside pixels too: the planner
        # must filter them using physical clearance and the current ellipse.
        yy, xx = np.indices(mask.shape)
        coordinates = np.column_stack((xx.ravel(), yy.ravel()))
        if self.empty_after_first and len(self.masks) > 1:
            coordinates = np.empty((0, 2))
            scores.fill(0)
        return coordinates, scores > 0.5, scores


class InformedMapTests(unittest.TestCase):
    def test_rotated_ellipse_masks_outside_and_preserves_obstacles_and_clearance(self):
        mask = np.ones((29, 43))
        mask[12, 21] = 0
        original = GridMap(mask, clearance=2)
        region = InformedGridMap(original, (5, 5), (36, 23), 40)
        yy, xx = np.indices(mask.shape)
        distances = np.hypot(xx-5, yy-5)+np.hypot(xx-36, yy-23)
        expected = distances <= 40+1e-8
        np.testing.assert_array_equal(region.binary_mask, mask*expected)
        np.testing.assert_array_equal(region.valid_mask, original.valid_mask & expected)
        np.testing.assert_array_equal(original.binary_mask, mask)
        self.assertFalse(region.is_valid((21, 12)))
        self.assertFalse(region.is_valid((22, 13)))
        self.assertFalse(region.is_valid((40, 2)))
        self.assertTrue(region.is_valid((5, 5)))
        self.assertTrue(region.is_valid((36, 23)))
        boundary = region.boundary_points()
        np.testing.assert_allclose(np.linalg.norm(boundary-region.start, axis=1) +
                                   np.linalg.norm(boundary-region.goal, axis=1), 40, atol=1e-10)
        for _ in range(100):
            sample = region.sample_free()
            self.assertTrue(region.contains(sample))
            self.assertTrue(original.is_valid(sample))
        self.assertTrue(region.is_collision((5, 5), (40, 2)))
        self.assertTrue(region.is_collision((18, 12), (24, 12)))

    def test_degenerate_ellipse_and_identical_endpoints(self):
        original = GridMap(np.ones((20, 25)), clearance=1)
        for start, goal in [((2, 2), (18, 13)), ((2, 2), (18, 2)), ((7, 8), (7, 8))]:
            with self.subTest(start=start, goal=goal):
                region = InformedGridMap(original, start, goal, np.linalg.norm(np.subtract(goal, start)))
                self.assertEqual(region.minor_radius, 0)
                self.assertFalse(region.is_collision(start, goal))
                self.assertTrue(region.is_valid(start))
                self.assertTrue(region.is_valid(goal))
                self.assertTrue(np.all(region.contains(region.free_pixels)))
                self.assertFalse(region.is_valid((0, 19)))


class InformedPlannerTests(unittest.TestCase):
    def setUp(self):
        self.spec = MapSpec(35, 25, (2, 2), (32, 22),
                            (Obstacle('Rectangle', 14, 6, 3, 11),), clearance=1)

    def prepare(self, network, refinement_interval=1, **kwargs):
        return prepare_planner(self.spec.build_grid(), self.spec.start, self.spec.goal,
                               wrapper=network, device='cpu', iterations=220,
                               step_len=7, seed=3, refinement_interval=refinement_interval, **kwargs).planner

    def test_off_uses_original_planner_and_identical_seeded_path(self):
        network = RecordingNetwork()
        planner = self.prepare(network, ellipsoid_refinement=False)
        self.assertIs(type(planner), NRRTStarGNG2D)
        path = run_planner(planner)
        self.assertEqual(len(network.masks), 1)
        np.random.seed(3)
        baseline = NRRTStarGNG2D(self.spec.start, self.spec.goal, 7, 220,
                                self.spec.build_grid(), RecordingNetwork())
        np.testing.assert_array_equal(path, baseline.planning())
        np.testing.assert_array_equal(planner.vertices[:planner.num_vertices],
                                      baseline.vertices[:baseline.num_vertices])
        self.assertEqual(planner.neural_samples, baseline.neural_samples)
        self.assertEqual(planner.uniform_samples, baseline.uniform_samples)

    def test_reruns_network_and_confines_samples_and_new_edges(self):
        network = RecordingNetwork()
        updates, informed_draws, new_vertices = [], [], []

        def refinement(current, stage):
            if stage == 'guidance':
                region = current.informed_env
                updates.append(region)
                self.assertIs(current.path_score, network.scores[-1])
                np.testing.assert_array_equal(network.masks[-1], region.binary_mask)
                self.assertTrue(np.all(region.valid_mask[current.guidance[:, 1].astype(int),
                                                            current.guidance[:, 0].astype(int)]))

        planner = self.prepare(network, ellipsoid_refinement=True, refinement_callback=refinement)
        self.assertIsInstance(planner, NIRRTStarGNG2D)
        generate, expand = planner.generate_random_node, planner.expand

        def draw():
            target = generate()
            if planner.informed_env is not None:
                self.assertTrue(planner.env.contains(target))
                self.assertTrue(planner.env.is_valid(target))
                informed_draws.append(target.copy())
            return target

        def grow(target):
            before = planner.num_vertices
            expand(target)
            if planner.informed_env is not None and planner.num_vertices > before:
                point = planner.vertices[before]
                parent = planner.vertices[planner.vertex_parents[before]]
                self.assertFalse(planner.informed_env.is_collision(parent, point))
                new_vertices.append(point.copy())

        with patch.object(planner, 'generate_random_node', side_effect=draw), \
                patch.object(planner, 'expand', side_effect=grow):
            path = run_planner(planner)
        self.assertGreater(len(path), 0)
        self.assertGreater(len(informed_draws), 0)
        self.assertGreater(len(new_vertices), 0)
        self.assertGreater(planner.refinement_updates, 1)
        self.assertEqual(planner.refinement_updates, len(planner.convergence_history))
        self.assertEqual(len(network.masks), 1+planner.refinement_updates)
        self.assertEqual(planner.iterations_run, 220)
        self.assertEqual(planner.neural_samples+planner.uniform_samples, 220)
        self.assertGreater(planner.refinement_seconds, 0)
        self.assertLessEqual(planner.refinement_seconds, planner.planning_seconds)
        for before, after in zip(updates[:-1], updates[1:]):
            self.assertLess(after.best_length, before.best_length)
            self.assertFalse(np.any(after.ellipse_mask & ~before.ellipse_mask))
        self.assertAlmostEqual(planner.env.best_length, planner.get_path_len(path))
        self.assertTrue(np.all(planner.env.contains(path)))
        original = self.spec.build_grid()
        self.assertTrue(all(not original.is_collision(a, b) for a, b in zip(path[:-1], path[1:])))

    def test_empty_refined_corridor_removes_incumbent_at_rate_one(self):
        planner = self.prepare(RecordingNetwork(empty_after_first=True), ellipsoid_refinement=True,
                               neural_sample_rate=1)
        path = run_planner(planner)
        self.assertEqual(len(path), 0)
        self.assertIsNotNone(planner.first_solution_seconds)
        self.assertEqual(planner.invalidated_solutions, 1)
        self.assertGreater(planner.pruned_vertices, 0)
        self.assertGreater(planner.refinement_updates, 0)
        self.assertEqual(len(planner.guidance), 0)
        self.assertEqual(planner.uniform_samples, 0)
        self.assertGreater(planner.skipped_neural_samples, 0)
        before = planner.skipped_neural_samples
        for _ in range(100):
            self.assertIsNone(planner.generate_random_node())
        self.assertEqual(planner.skipped_neural_samples, before+100)

    def test_nondefault_probability_threshold_is_reused_after_ellipse_inference(self):
        class ChangingNetwork:
            calls = 0

            def classify_path_points(self, mask, start, goal):
                self.calls += 1
                scores = np.full_like(mask, 0.9 if self.calls == 1 else 0.7)
                return np.flip(np.argwhere(scores > 0.5), axis=1), scores > 0.5, scores

        network = ChangingNetwork()
        planner = self.prepare(network, ellipsoid_refinement=True,
                               neural_sample_rate=1, neural_probability_threshold=0.8)
        path = run_planner(planner)
        self.assertEqual(len(path), 0)
        self.assertIsNotNone(planner.first_solution_seconds)
        self.assertEqual(planner.invalidated_solutions, 1)
        self.assertEqual(planner.refinement_updates, 1)
        self.assertEqual(network.calls, 2)
        self.assertEqual(len(planner.guidance), 0)
        self.assertEqual(planner.uniform_samples, 0)
        self.assertGreater(planner.skipped_neural_samples, 0)

    def test_no_solution_leaves_map_and_inference_unchanged(self):
        mask = np.ones((20, 35))
        mask[:, 17] = 0
        grid = GridMap(mask)
        network = RecordingNetwork()
        planner = prepare_planner(grid, (2, 10), (32, 10), wrapper=network, iterations=50,
                                  device='cpu', ellipsoid_refinement=True).planner
        self.assertEqual(len(run_planner(planner)), 0)
        self.assertIsNone(planner.informed_env)
        self.assertIs(planner.env, grid)
        self.assertEqual(len(network.masks), 1)

    def test_cancel_after_mask_retains_the_solution(self):
        cancelled = threading.Event()
        planner = self.prepare(RecordingNetwork(), ellipsoid_refinement=True,
                               refinement_callback=lambda current, stage: cancelled.set())
        path = run_planner(planner, cancel_check=cancelled.is_set)
        self.assertTrue(planner.cancelled)
        self.assertGreater(len(path), 0)
        self.assertEqual(planner.refinement_updates, 1)
        self.assertTrue(np.all(planner.env.contains(path)))

    def test_initial_straight_solution_can_collapse_ellipse_without_failure(self):
        for start, goal in [((2, 2), (8, 7)), ((7, 8), (7, 8))]:
            with self.subTest(start=start, goal=goal):
                network = RecordingNetwork()
                planner = prepare_planner(GridMap(np.ones((12, 15)), 1), start, goal,
                                          wrapper=network, step_len=12, iterations=10,
                                          device='cpu', ellipsoid_refinement=True).planner
                path = run_planner(planner)
                self.assertAlmostEqual(planner.get_path_len(path), np.linalg.norm(np.subtract(goal, start)))
                self.assertEqual(planner.refinement_updates, 1)
                self.assertEqual(len(network.masks), 2)


class InformedWorkerTests(unittest.TestCase):
    def test_gui_clears_live_path_when_refreshed_guidance_invalidates_it(self):
        class Network:
            calls = 0

            def classify_path_points(self, mask, start, goal):
                self.calls += 1
                scores = np.full_like(mask, 0.9 if self.calls == 1 else 0.7)
                return np.flip(np.argwhere(scores > 0.5), axis=1), scores > 0.5, scores

        app = PlanningApp.__new__(PlanningApp)
        app.events, app.cancel_event = queue.Queue(), threading.Event()
        app._network = Network()
        spec = MapSpec(35, 25, (2, 2), (32, 22),
                       (Obstacle('Rectangle', 14, 6, 3, 11),), clearance=1)
        app._worker(spec, 220, 7, 3, False, 1, True, 0.8)
        events = []
        while not app.events.empty():
            events.append(app.events.get_nowait())
        self.assertFalse([data for event, data in events if event == 'error'])
        updates = [data for event, data in events if event == 'refinement']
        self.assertGreater(len(updates[0]['path']), 0)
        self.assertEqual(updates[-1]['stage'], 'guidance')
        self.assertEqual(len(updates[-1]['path']), 0)
        self.assertEqual(updates[-1]['invalidated'], 1)
        nrrt = dict(data for event, data in events if event == 'result')['nrrt']
        self.assertEqual(len(nrrt['path']), 0)
        self.assertTrue(nrrt['strict_neural_path'])
        self.assertEqual(nrrt['uniform_samples'], 0)

    def test_gui_publishes_mask_then_matching_refreshed_heatmap(self):
        app = PlanningApp.__new__(PlanningApp)
        app.events, app.cancel_event = queue.Queue(), threading.Event()
        app._network = RecordingNetwork()
        spec = MapSpec(35, 25, (2, 2), (32, 22),
                       (Obstacle('Rectangle', 14, 6, 3, 11),), clearance=1)
        app._worker(spec, 180, 7, 3, False, 0.5, True)
        events = []
        while not app.events.empty():
            events.append(app.events.get_nowait())
        self.assertFalse([data for event, data in events if event == 'error'])
        refinements = [data for event, data in events if event == 'refinement']
        self.assertGreater(len(refinements), 0)
        for mask, guidance in zip(refinements[::2], refinements[1::2]):
            self.assertEqual((mask['stage'], guidance['stage']), ('mask', 'guidance'))
            self.assertIsNone(mask['scores'])
            self.assertIs(mask['grid'], guidance['grid'])
            self.assertIs(guidance['scores'], app._network.scores[guidance['updates']])
            self.assertTrue(np.all(mask['grid'].contains(mask['path'])))
        results = dict(data for event, data in events if event == 'result')
        self.assertEqual(set(results), {'astar', 'rrt', 'nrrt'})
        self.assertTrue(results['nrrt']['ellipsoid_refinement'])
        self.assertEqual(results['nrrt']['refinement_updates'], len(refinements)//2)
        self.assertEqual(results['nrrt']['iterations'], 180)
        self.assertGreater(len(results['nrrt']['path']), 0)


if __name__ == '__main__':
    unittest.main()

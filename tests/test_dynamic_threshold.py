"""One-time median threshold from initial probabilities strictly above 10%."""
import os
import queue
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np

from datasets.grid_map import GridMap
from gui import PlanningApp
from path_planning_classes.nrrt_star_gng_2d import NRRTStarGNG2D
from path_planning_classes.nirrt_star_gng_2d import NIRRTStarGNG2D
from path_planning_utils.custom_map import MapSpec
from plan import prepare_planner, run_planner


class Network:
    def __init__(self, *scores):
        self.scores = scores
        self.calls = 0

    def classify_path_points(self, mask, start, goal):
        scores = self.scores[min(self.calls, len(self.scores)-1)]
        self.calls += 1
        return np.flip(np.argwhere(scores > 0.5), axis=1), scores > 0.5, scores


class DynamicThresholdTests(unittest.TestCase):
    def setUp(self):
        self.grid = GridMap(np.ones((12, 35)))

    def planner(self, network, dynamic=True, manual=0.5):
        return NRRTStarGNG2D((2, 6), (32, 6), 10, 40, self.grid, network,
                             neural_probability_threshold=manual, dynamic_neural_threshold=dynamic)

    def test_median_excludes_background_and_exactly_ten_percent(self):
        scores = np.full((12, 35), 0.01)
        scores[5, 5:10] = [0.1, 0.2, 0.4, 0.8, 0.9]
        planner = self.planner(Network(scores))
        self.assertAlmostEqual(planner.neural_probability_threshold, 0.6)
        self.assertEqual(planner.dynamic_threshold_candidate_count, 4)
        self.assertEqual(planner.threshold_source, 'initial_median')
        self.assertEqual(set(map(tuple, planner.guidance)), {(8., 5.), (9., 5.)})

    def test_threshold_uses_all_initial_pixels_before_free_space_filtering(self):
        self.grid.binary_mask[5, 5] = 0
        self.grid = GridMap(self.grid.binary_mask)
        scores = np.zeros((12, 35))
        scores[5, 5:8] = [0.9, 0.2, 0.4]
        planner = self.planner(Network(scores))
        self.assertEqual(planner.neural_probability_threshold, 0.4)
        self.assertEqual(planner.dynamic_threshold_candidate_count, 3)
        self.assertEqual(set(map(tuple, planner.guidance)), {(7., 5.)})

    def test_manual_mode_retains_selected_threshold(self):
        planner = self.planner(Network(np.full((12, 35), 0.9)), dynamic=False, manual=0.3)
        self.assertEqual(planner.neural_probability_threshold, 0.3)
        self.assertEqual(planner.threshold_source, 'manual')

    def test_empty_candidate_set_falls_back_once(self):
        network = Network(np.full((12, 35), 0.1), np.full((12, 35), 0.9))
        planner = self.planner(network, manual=0.4)
        self.assertEqual(planner.threshold_source, 'manual_fallback')
        self.assertEqual(planner.dynamic_threshold_candidate_count, 0)
        planner.update_guidance(self.grid)
        self.assertEqual(planner.neural_probability_threshold, 0.4)
        self.assertEqual(planner.threshold_source, 'manual_fallback')
        self.assertEqual(planner.dynamic_threshold_candidate_count, 0)

    def test_ellipse_updates_reuse_initial_median(self):
        network = Network(np.full((12, 35), 0.6), np.full((12, 35), 0.9))
        planner = NIRRTStarGNG2D((2, 6), (8, 6), 10, 20, self.grid, network,
                                 neural_sample_rate=1, dynamic_neural_threshold=True)
        path = run_planner(planner)
        self.assertGreater(len(path), 0)
        self.assertEqual(network.calls, 2)
        self.assertEqual(planner.refinement_updates, 1)
        self.assertEqual(planner.neural_probability_threshold, 0.6)
        self.assertEqual(planner.dynamic_threshold_candidate_count, 12*35)
        self.assertEqual(planner.threshold_source, 'initial_median')

    def test_new_query_recalculates_even_when_wrapper_is_reused(self):
        network = Network(np.full((12, 35), 0.4), np.full((12, 35), 0.8))
        first = self.planner(network)
        second = self.planner(network)
        self.assertEqual(first.neural_probability_threshold, 0.4)
        self.assertEqual(second.neural_probability_threshold, 0.8)

    def test_zero_neural_rate_rejects_automatic_mode(self):
        with self.assertRaises(ValueError):
            prepare_planner(self.grid, (2, 6), (32, 6), neural_sample_rate=0,
                            dynamic_neural_threshold=True, device='cpu')

    def test_worker_reports_effective_threshold_and_candidate_count(self):
        app = PlanningApp.__new__(PlanningApp)
        app.events, app.cancel_event = queue.Queue(), threading.Event()
        app._network = Network(np.full((19, 35), 0.7))
        app._worker(MapSpec(35, 19, (1, 1), (33, 17)), 40, 8, 100, False, 0.5,
                    dynamic_neural_threshold=True)
        events = []
        while not app.events.empty():
            events.append(app.events.get_nowait())
        self.assertFalse([data for event, data in events if event == 'error'])
        initial = next(data for event, data in events if event == 'guidance')
        self.assertEqual(initial['threshold'], 0.7)
        self.assertEqual(initial['candidate_count'], 19*35)
        result = dict(data for event, data in events if event == 'result')['nrrt']
        self.assertTrue(result['dynamic_neural_threshold'])
        self.assertEqual(result['threshold_source'], 'initial_median')
        self.assertEqual(result['neural_probability_threshold'], 0.7)


@unittest.skipUnless(os.environ.get('DISPLAY'), 'GUI checks require a display')
class DynamicThresholdGuiTests(unittest.TestCase):
    def test_checkbox_preserves_manual_value_and_displays_automatic_minimum(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        root.withdraw()
        app = PlanningApp(root)
        try:
            for key, value in dict(width=35, height=19, sx=1, sy=1, gx=33, gy=17,
                                   iterations=40, step=8).items():
                app.inputs[key].set(str(value))
            app._network = Network(np.full((19, 35), 0.7))
            with patch.object(app, '_error') as error, patch('gui.np.savetxt'):
                for dynamic in (True, False):
                    app.dynamic_threshold_check.invoke()
                    self.assertEqual(app.dynamic_neural_threshold.get(), dynamic)
                    app.solve()
                    self.assertTrue(app.dynamic_threshold_check.instate(['disabled']))
                    deadline = time.monotonic()+15
                    while app.busy and time.monotonic() < deadline:
                        root.update()
                        time.sleep(0.01)
                    self.assertFalse(app.busy)
                    error.assert_not_called()
                    result = app.results['nrrt']
                    self.assertEqual(result['neural_probability_threshold'], 0.7 if dynamic else 0.5)
                    self.assertEqual(app.effective_neural_threshold, 0.7 if dynamic else 0.5)
                    self.assertEqual(app.inputs['neural_threshold'].get(), '0.5')
                    self.assertFalse(app.dynamic_threshold_check.instate(['disabled']))
        finally:
            app.close()


if __name__ == '__main__':
    unittest.main()

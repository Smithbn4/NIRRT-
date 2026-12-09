"""Export the selected GUI solver path without requiring a display."""
import os
from pathlib import Path
import tempfile
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from crazyflie.waypoint_csv import load_waypoints
from gui import PlanningApp, WAYPOINT_PLANNERS
from path_planning_utils.custom_map import MapSpec, Obstacle


def variable(value):
    return SimpleNamespace(get=lambda: value)


class GuiWaypointExportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.filename = Path(self.directory.name)/'map_waypoints.csv'
        self.app = PlanningApp.__new__(PlanningApp)
        self.app.root = None
        self.app.busy = False
        self.app.spec = MapSpec(35, 25, (2, 2), (32, 22),
                                (Obstacle('Rectangle', 14, 6, 3, 11),))
        self.app.grid = self.app.spec.build_grid()
        self.app.inputs = {'meters_per_pixel': variable('0.01'),
                           'start_heading_deg': variable('90')}
        self.app.results = {
            'astar': dict(path=np.array([(2, 2), (2, 22), (32, 22)])),
            'rrt': dict(path=np.array([(2, 2), (32, 2), (32, 22)])),
            'nrrt': dict(path=np.array([(2, 2), (10, 20), (32, 22)]))}
        self.app.waypoint_planner = variable('Neural (NRRT* / NIRRT*)')
        self.app.status = Mock()
        self.app._error = Mock()

    def test_each_planner_exports_its_own_path_and_map_start(self):
        for label, key in WAYPOINT_PLANNERS.items():
            with self.subTest(planner=key):
                self.app.waypoint_planner = variable(label)
                with patch('gui.filedialog.asksaveasfilename', return_value=str(self.filename)) as dialog:
                    self.app.export_waypoints()
                self.assertEqual(Path(dialog.call_args.kwargs['initialdir']),
                                 Path(__file__).resolve().parents[1]/'crazyflie')
                self.app._error.assert_not_called()
                plan = load_waypoints(self.filename)
                self.assertEqual(plan.points, tuple(map(tuple, self.app.results[key]['path'])))
                self.assertEqual(plan.start, self.app.spec.start)
                self.assertEqual(plan.meters_per_pixel, .01)
                self.assertEqual(plan.start_heading_deg, 90)
                self.assertIn('Exported 3 waypoints', self.app.status.set.call_args[0][0])

    def test_unsolved_empty_or_invalid_path_cannot_replace_export(self):
        self.filename.write_text('previous route')
        for result in (None, dict(path=[]), dict(path=[(2, 2), (32, 22)])):
            with self.subTest(result=result), patch('gui.filedialog.asksaveasfilename') as dialog:
                self.app.results = {'nrrt': result} if result is not None else {}
                self.app.export_waypoints()
                dialog.assert_not_called()
                self.assertEqual(self.filename.read_text(), 'previous route')
        self.assertEqual(self.app._error.call_count, 3)

    def test_invalid_scale_or_heading_is_reported_before_save_dialog(self):
        for key, value in [('meters_per_pixel', '0'), ('meters_per_pixel', 'nan'),
                           ('meters_per_pixel', 'bad'), ('meters_per_pixel', '1e308'),
                           ('start_heading_deg', 'inf')]:
            self.app.inputs = {'meters_per_pixel': variable('0.01'),
                               'start_heading_deg': variable('0')}
            self.app.inputs[key] = variable(value)
            with self.subTest(key=key, value=value), patch('gui.filedialog.asksaveasfilename') as dialog:
                self.app.export_waypoints()
                dialog.assert_not_called()
        self.assertEqual(self.app._error.call_count, 5)

    def test_cancel_busy_and_io_error_retain_existing_csv(self):
        self.filename.write_text('previous route')
        with patch('gui.filedialog.asksaveasfilename', return_value=''):
            self.app.export_waypoints()
        self.app.busy = True
        with patch('gui.filedialog.asksaveasfilename') as dialog:
            self.app.export_waypoints()
            dialog.assert_not_called()
        self.app.busy = False
        with patch('gui.filedialog.asksaveasfilename', return_value=str(self.filename)), \
                patch('gui.save_waypoints', side_effect=OSError('read only')):
            self.app.export_waypoints()
        self.app._error.assert_called_once()
        self.assertEqual(self.filename.read_text(), 'previous route')


@unittest.skipUnless(os.environ.get('DISPLAY'), 'Tk GUI checks need a display (or xvfb-run)')
class GuiWaypointFlowTests(unittest.TestCase):
    def test_worker_results_export_through_tk_controls(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        root.withdraw()
        app = PlanningApp(root)

        class Network:
            def classify_path_points(self, mask, start, goal):
                return np.flip(np.argwhere(mask), axis=1), mask, np.full_like(mask, .9)

        try:
            for key, value in dict(width=35, height=25, sx=2, sy=2, gx=32, gy=22).items():
                app.inputs[key].set(str(value))
            app.preview()
            app._network = Network()
            self.assertEqual(app.inputs['meters_per_pixel'].get(), '0.01')
            self.assertEqual(app.inputs['start_heading_deg'].get(), '0')
            app._set_busy(True)
            self.assertTrue(app.waypoint_planner_box.instate(['disabled']))
            with patch('gui.np.savetxt'), patch.object(app, '_error') as error:
                app._worker(app.spec, 200, 7, 3, True, .5)
                app._poll()
                self.assertFalse(app.busy)
                self.assertTrue(app.waypoint_planner_box.instate(['readonly']))
                with tempfile.TemporaryDirectory() as directory:
                    filename = Path(directory)/'map_waypoints.csv'
                    for label, key in WAYPOINT_PLANNERS.items():
                        app.waypoint_planner.set(label)
                        with patch('gui.filedialog.asksaveasfilename', return_value=str(filename)):
                            app.export_waypoints()
                        plan = load_waypoints(filename)
                        np.testing.assert_array_equal(plan.points, app.results[key]['path'])
                        self.assertEqual(plan.estimator_waypoints()[0], (0, 0))
                error.assert_not_called()
        finally:
            app.close()


if __name__ == '__main__':
    unittest.main()

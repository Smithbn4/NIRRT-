"""JSON schemas, occupancy geometry, and transactional GUI map imports."""
import json
import os
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np

from gui import PlanningApp
from path_planning_utils.custom_map import MapSpec, Obstacle
from path_planning_utils.map_json import load_map_json, parse_map_json


EXAMPLE = Path(__file__).resolve().parents[1]/'examples/map_import.json'


class JsonMapTests(unittest.TestCase):
    def test_full_map_matches_manual_geometry(self):
        spec = load_map_json(EXAMPLE)
        manual = MapSpec(224, 224, (15, 15), (208, 208),
                         (Obstacle('Rectangle', 70, 70, 55, 25), Obstacle('Circle', 150, 140, 20)))
        self.assertEqual(spec, manual)
        np.testing.assert_array_equal(spec.build_grid().binary_mask, manual.build_grid().binary_mask)

    def test_wall_example_matches_reported_map(self):
        spec = load_map_json(EXAMPLE.with_name('map_import_wall.json'))
        self.assertEqual((spec.start, spec.goal), ((20, 112), (204, 112)))
        self.assertEqual(spec.obstacles, (Obstacle('Rectangle', 112, 112, 64, 112),))
        grid = spec.build_grid()
        self.assertTrue(np.all(grid.binary_mask[112:224, 112:176] == 0))

    def test_empty_file_reports_filename_and_save_hint(self):
        for contents in ('', ' \n\t'):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as directory:
                filename = Path(directory)/'empty.json'
                filename.write_text(contents)
                with self.assertRaises(ValueError) as caught:
                    load_map_json(filename)
                self.assertIn(str(filename), str(caught.exception))
                self.assertIn('empty', str(caught.exception))
                self.assertIn('Save', str(caught.exception))

    def test_formatted_text_reports_filename_and_json_location(self):
        for contents in ('```json\n{}\n```', '{\\\n"width": 224\n}'):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as directory:
                filename = Path(directory)/'formatted.json'
                filename.write_text(contents)
                with self.assertRaises(ValueError) as caught:
                    load_map_json(filename)
                message = str(caught.exception)
                self.assertIn(str(filename), message)
                self.assertIn('line 1, column', message)
                if contents.startswith('```'):
                    self.assertIn('code fences', message)

    def test_uppercase_coordinates_and_nested_size(self):
        spec = parse_map_json({'WIDTH': 40, 'HEIGHT': 30, 'START': {'X': 1, 'Y': 1},
                               'GOAL': [38, 28], 'OBSTACLES': [
                                   {'Shape': 'RECTANGLE', 'X': 5, 'Y': 6, 'Size': {'Width': 7, 'Height': 3}},
                                   {'shape': 'Circle', 'x': 25, 'y': 12, 'size': {'radius': 4}}]})
        self.assertEqual(spec.obstacles, (Obstacle('Rectangle', 5, 6, 7, 3), Obstacle('Circle', 25, 12, 4)))
        grid = spec.build_grid()
        self.assertTrue(np.all(grid.binary_mask[6:9, 5:12] == 0))
        self.assertEqual(grid.binary_mask[12, 29], 0)
        self.assertEqual(grid.binary_mask[13, 29], 1)

    def test_obstacle_list_uses_current_map_and_does_not_mutate_input(self):
        values = [{'shape': 'rectangle', 'x': 5, 'y': 5, 'size': 4, 'width': 3},
                  {'shape': 'circle', 'x': 20, 'y': 15, 'size': 2}]
        defaults = dict(width='35', height='25', start=['1', '1'], goal=['33', '23'], clearance='1')
        original = json.dumps(values)
        spec = parse_map_json(values, defaults)
        self.assertEqual((spec.width, spec.height, spec.start, spec.goal, spec.clearance),
                         (35, 25, (1, 1), (33, 23), 1))
        spec.build_grid()
        self.assertEqual(json.dumps(values), original)

    def test_rectangular_width_height_alias(self):
        spec = parse_map_json([dict(shape='rectangle', x=10, y=20, width=5, height=3)])
        self.assertEqual(spec.obstacles[0], Obstacle('Rectangle', 10, 20, 5, 3))

    def test_invalid_dimensions_fields_and_shapes(self):
        invalid = [dict(shape='triangle', x=2, y=2, size=2),
                   dict(shape='circle', x=2, y=2),
                   dict(shape='circle', x=True, y=2, radius=1),
                   dict(shape='circle', x=2, y=2, radius=-1),
                   dict(shape='circle', x=2.5, y=2, radius=1),
                   dict(shape='circle', x=2, y=2, radius=1, width=5),
                   dict(shape='circle', x=2, y=2, radius=1, size=3),
                   dict(shape='rectangle', x=2, y=2, width=3),
                   dict(shape='rectangle', x=2, y=2, length=0, width=3),
                   dict(shape='rectangle', x=2, y=2, size={'width': 3, 'height': 2}, length=3)]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_map_json([value])

    def test_invalid_structure_and_map_bounds(self):
        for value in (None, 42, 'map', {'obstacles': {}}, {'widht': 20},
                      {'width': 1}, {'start': [1]}, {'goal': [900, 2]},
                      {'obstacles': [dict(shape='circle', x=1, y=1, radius=3)]}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_map_json(value)

    def test_many_obstacles_are_all_rasterized(self):
        obstacles = [dict(shape='rectangle', x=5+(index % 40)*2,
                          y=5+(index // 40)*3, length=1, width=1) for index in range(100)]
        spec = parse_map_json(dict(width=100, height=30, start=[1, 1], goal=[98, 28],
                                   obstacles=obstacles))
        grid = spec.build_grid()
        self.assertEqual(len(spec.obstacles), 100)
        self.assertEqual(int((grid.binary_mask == 0).sum()), 100)

    def test_blocked_endpoint_is_rejected_during_grid_validation(self):
        spec = parse_map_json({'obstacles': [dict(shape='circle', x=15, y=15, radius=3)]})
        with self.assertRaisesRegex(ValueError, 'Start'):
            spec.build_grid()

    def test_malformed_duplicate_and_nonfinite_json(self):
        for contents in ('{', '{"width": 100, "WIDTH": 200}', '{"width": NaN}'):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as directory:
                filename = Path(directory)/'map.json'
                filename.write_text(contents)
                with self.assertRaises(ValueError):
                    load_map_json(filename)

    def test_complete_file_overrides_invalid_current_form(self):
        spec = load_map_json(EXAMPLE, dict(width='bad', height='', start=['bad', ''],
                                           goal=['bad', ''], clearance='bad'))
        self.assertEqual(spec.width, 224)
        spec.build_grid()


@unittest.skipUnless(os.environ.get('DISPLAY'), 'Tk GUI checks need a display (or xvfb-run)')
class JsonMapGuiTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            if 'display' in str(error).lower():
                self.skipTest('Tk display unavailable: {}'.format(error))
            raise
        self.root.withdraw()
        self.app = PlanningApp(self.root)

    def tearDown(self):
        self.app.close()

    def test_import_updates_editable_map_and_clears_results(self):
        self.app.results['old'] = object()
        self.app.inputs['neural_rate'].set('0.75')
        with patch('gui.filedialog.askopenfilename', return_value=str(EXAMPLE)), \
                patch.object(self.app, '_error') as error:
            self.app.import_json()
        error.assert_not_called()
        self.assertEqual(self.app.obstacles, list(load_map_json(EXAMPLE).obstacles))
        self.assertEqual(self.app.inputs['width'].get(), '224')
        self.assertFalse(self.app.results)
        self.assertEqual(self.app.inputs['neural_rate'].get(), '0.75')
        self.assertTrue(all(view.grid_map is self.app.grid for view in self.app.views))
        self.assertIn('Imported map_import.json', self.app.status.get())

    def test_invalid_import_retains_current_map_fields_and_results(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory)/'invalid.json'
            filename.write_text(json.dumps({'width': 40, 'height': 30, 'start': [5, 5],
                'goal': [38, 28], 'obstacles': [dict(shape='circle', x=5, y=5, radius=2)]}))
            grid = self.app.grid
            inputs = {key: variable.get() for key, variable in self.app.inputs.items()}
            self.app.results['old'] = object()
            with patch('gui.filedialog.askopenfilename', return_value=str(filename)), \
                    patch.object(self.app, '_error') as error:
                self.app.import_json()
            error.assert_called_once()
            self.assertIs(self.app.grid, grid)
            self.assertEqual(inputs, {key: variable.get() for key, variable in self.app.inputs.items()})
            self.assertIn('old', self.app.results)

    def test_cancel_and_busy_do_not_change_map(self):
        grid = self.app.grid
        with patch('gui.filedialog.askopenfilename', return_value=''):
            self.app.import_json()
        self.assertIs(self.app.grid, grid)
        self.app.busy = True
        with patch('gui.filedialog.askopenfilename') as dialog:
            self.app.import_json()
        dialog.assert_not_called()

    def test_manual_entry_has_no_obstacle_cap(self):
        self.app.inputs['oy'].set('70')
        self.app.inputs['size'].set('1')
        self.app.inputs['ow'].set('1')
        with patch.object(self.app, '_error') as error:
            for index in range(25):
                self.app.inputs['ox'].set(str(30+index*2))
                self.app.add_obstacle()
            self.app.preview()
        error.assert_not_called()
        self.assertEqual(len(self.app.spec.obstacles), 25)
        self.assertEqual(self.app.obstacle_list.size(), 25)
        self.assertEqual(self.app.obstacle_count['text'], '25 obstacles')

    def test_import_more_than_ten_obstacles(self):
        obstacles = [dict(shape='circle', x=20+index*4, y=70, radius=1) for index in range(17)]
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory)/'many.json'
            filename.write_text(json.dumps({'obstacles': obstacles}))
            with patch('gui.filedialog.askopenfilename', return_value=str(filename)), \
                    patch.object(self.app, '_error') as error:
                self.app.import_json()
        error.assert_not_called()
        self.assertEqual(len(self.app.spec.obstacles), 17)
        self.assertEqual(self.app.obstacle_list.size(), 17)
        self.assertEqual(self.app.obstacle_count['text'], '17 obstacles')


if __name__ == '__main__':
    unittest.main()

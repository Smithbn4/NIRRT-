"""Coordinate registration and CSV validation without a radio or cflib."""
import contextlib
import csv
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from crazyflie.waypoint import main
from crazyflie.waypoint_csv import CSV_FIELDS, WaypointPlan, load_waypoints, save_waypoints


class MapTransformTests(unittest.TestCase):
    def assertPoint(self, actual, expected):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=12)

    def test_nonzero_start_centimeters_and_image_y(self):
        plan = WaypointPlan(((15, 20), (65, 20), (65, 70)), (15, 20), 0.01)
        targets = plan.estimator_waypoints()
        self.assertEqual(targets, ((0, 0), (0.5, 0), (0.5, -0.5)))

    def test_cardinal_map_headings_align_forward_and_left(self):
        # For each launch heading, the next pixel coordinate is directly ahead
        # on the image, followed by a point 50 cm to the drone's left.
        for heading, ahead, left in [(0, (150, 100), (150, 50)),
                                     (90, (100, 50), (50, 50)),
                                     (180, (50, 100), (50, 150)),
                                     (-90, (100, 150), (150, 150))]:
            with self.subTest(heading=heading):
                plan = WaypointPlan(((100, 100), ahead, left), (100, 100), .01, heading)
                targets = plan.estimator_waypoints((.3, -.2), initial_yaw_deg=90)
                for target, expected in zip(targets, ((.3, -.2), (.3, .3), (-.2, .3))):
                    self.assertPoint(target, expected)

    def test_arbitrary_heading_and_estimator_origin_preserve_distances(self):
        start = (38.5, 72.25)
        heading, yaw = 37, -19
        ahead = (start[0]+50*math.cos(math.radians(heading)),
                 start[1]-50*math.sin(math.radians(heading)))
        plan = WaypointPlan((start, ahead, (18, 35)), start, .01, heading)
        targets = plan.estimator_waypoints((1.2, -2.3), yaw)
        self.assertEqual(targets[0], (1.2, -2.3))
        self.assertPoint(targets[1], (1.2+.5*math.cos(math.radians(yaw)),
                                     -2.3+.5*math.sin(math.radians(yaw))))
        for a, b, ta, tb in zip(plan.points, plan.points[1:], targets, targets[1:]):
            self.assertAlmostEqual(math.hypot(a[0]-b[0], a[1]-b[1])*.01,
                                   math.hypot(ta[0]-tb[0], ta[1]-tb[1]))

    def test_invalid_plan_and_estimator_frames_are_rejected(self):
        for changes in [dict(points=()), dict(start=(2, 3)),
                        dict(points=((1, 1), (math.nan, 3))),
                        dict(points=((1, 1), (2,))),
                        dict(meters_per_pixel=0), dict(meters_per_pixel=-1),
                        dict(meters_per_pixel=math.inf), dict(start_heading_deg=math.nan)]:
            values = dict(points=((1, 1), (2, 3)), start=(1, 1), meters_per_pixel=.01)
            values.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                WaypointPlan(**values)
        plan = WaypointPlan(((1, 1),), (1, 1), .01)
        for kwargs in (dict(home=(math.nan, 0)), dict(initial_yaw_deg=math.inf)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan.estimator_waypoints(**kwargs)

    def test_inverse_pose_matches_map_points_and_heading_after_yaw_changes(self):
        for heading in (0, 90, -90, 180, 37):
            with self.subTest(heading=heading):
                plan = WaypointPlan(((38.5, 72.25), (55, 41), (18, 35)), (38.5, 72.25), .01, heading)
                targets = plan.estimator_waypoints((1.2, -2.3), initial_yaw_deg=-19)
                for point, target in zip(plan.points, targets):
                    x, y, angle = plan.map_pose(target, 26, (1.2, -2.3), -19)
                    self.assertPoint((x, y), point)
                    self.assertAlmostEqual(angle, (heading+45+180) % 360-180)


class WaypointCsvTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.filename = Path(self.directory.name)/'map_waypoints.csv'
        self.plan = WaypointPlan(((15, 20), (30.123456789, 19.875), (55, 50)),
                                 (15, 20), .01, 90)

    def test_export_roundtrip_preserves_vertices_and_frame(self):
        save_waypoints(self.filename, self.plan)
        self.assertEqual(load_waypoints(self.filename), self.plan)
        with self.filename.open(newline='') as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(tuple(rows[0]), CSV_FIELDS)
        self.assertEqual(len(rows), len(self.plan.points)+1)
        self.assertTrue(all(row[2:] == rows[1][2:] for row in rows[1:]))

    def test_plain_cli_csv_needs_explicit_scale_and_uses_first_point(self):
        self.filename.write_text('x,y\n15,20\n65,70\n')
        with self.assertRaisesRegex(ValueError, '--meters-per-pixel'):
            load_waypoints(self.filename)
        plan = load_waypoints(self.filename, meters_per_pixel=.01)
        self.assertEqual(plan.start, (15, 20))
        self.assertEqual(plan.estimator_waypoints(), ((0, 0), (.5, -.5)))

    def test_overrides_and_bom(self):
        save_waypoints(self.filename, self.plan)
        self.filename.write_bytes(b'\xef\xbb\xbf'+self.filename.read_bytes())
        overridden = load_waypoints(self.filename, meters_per_pixel=.02, start_heading_deg=0)
        self.assertEqual(overridden.points, self.plan.points)
        self.assertEqual(overridden.meters_per_pixel, .02)
        self.assertEqual(overridden.start_heading_deg, 0)
        self.assertEqual(load_waypoints(self.filename), self.plan)

    def test_invalid_csv_is_rejected(self):
        header = ','.join(CSV_FIELDS)+'\n'
        invalid = ['', '"x,y\n', 'x,y\n', 'x,y,y\n1,2,2\n', '0.2,0.8\n0.4,0.7\n',
                   'x,y\n1\n', 'x,y\n1,2,3\n', 'x,y\n1,nan\n', 'x,y\n1,"2\n',
                   'x,y,start_x\n1,2,1\n', header+'15,20,14,20,.01,0\n',
                   header+'15,20,15,20,.01,0\n30,20,15,20,.02,0\n',
                   header+'15,20,15,20,-.01,0\n']
        for contents in invalid:
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.filename.write_text(contents)
                load_waypoints(self.filename, meters_per_pixel=.01 if not contents.startswith(header) else None)

    def test_failed_replace_retains_previous_route_and_removes_tempfile(self):
        self.filename.write_text('previous route')
        with patch('crazyflie.waypoint_csv.os.replace', side_effect=OSError('write failed')):
            with self.assertRaises(OSError):
                save_waypoints(self.filename, self.plan)
        self.assertEqual(self.filename.read_text(), 'previous route')
        self.assertEqual(list(self.filename.parent.iterdir()), [self.filename])

    def test_dry_run_transforms_csv_without_starting_flight(self):
        save_waypoints(self.filename, self.plan)
        output = io.StringIO()
        with patch('crazyflie.waypoint.fly') as fly, contextlib.redirect_stdout(output):
            self.assertEqual(main([str(self.filename), '--dry-run']), 0)
        fly.assert_not_called()
        self.assertIn('initial map heading: 90 degrees', output.getvalue())
        self.assertIn('1,15,20,0,0', output.getvalue())

    def test_invalid_csv_fails_before_connection_or_flight(self):
        for contents in ('x,y\n15,nan\n', 'x,y\n15,20\n215\n'):
            self.filename.write_text(contents)
            with patch('crazyflie.waypoint.fly') as fly, patch('crazyflie.waypoint.connect') as connect, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    main([str(self.filename), '--meters-per-pixel', '.01'])
                self.assertEqual(caught.exception.code, 2)
                fly.assert_not_called()
                connect.assert_not_called()

    def test_long_route_has_no_geofence_and_dry_run_does_not_connect(self):
        plan = WaypointPlan(((0, 0), (200, 0), (50, 0)), (0, 0), .01)
        save_waypoints(self.filename, plan)
        output = io.StringIO()
        with patch('crazyflie.waypoint.connect') as connect, contextlib.redirect_stdout(output):
            self.assertEqual(main([str(self.filename), '--dry-run']), 0)
        connect.assert_not_called()
        self.assertIn('2,200,0,2,0', output.getvalue())


if __name__ == '__main__':
    unittest.main()

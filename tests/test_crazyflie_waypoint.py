"""Simple controller and shared telemetry connection, without hardware."""
import math
import sys
from threading import Event
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, MagicMock, patch

from crazyflie.waypoint import EstimatedPose, MAX_SPEED, PositionMonitor, connect, fly, follow_waypoint
from crazyflie.waypoint_csv import WaypointPlan


def radio_modules():
    names = ('cflib', 'cflib.crtp', 'cflib.crazyflie', 'cflib.crazyflie.log',
             'cflib.crazyflie.syncCrazyflie', 'cflib.positioning',
             'cflib.positioning.motion_commander', 'cflib.utils', 'cflib.utils.uri_helper')
    modules = {name: ModuleType(name) for name in names}
    for name in names:
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(modules[parent], child, modules[name])
    modules['cflib.crtp'].init_drivers = Mock()
    modules['cflib.crazyflie'].Crazyflie = Mock()
    modules['cflib.crazyflie.log'].LogConfig = Mock()
    modules['cflib.crazyflie.syncCrazyflie'].SyncCrazyflie = MagicMock()
    modules['cflib.positioning.motion_commander'].MotionCommander = MagicMock()
    modules['cflib.utils.uri_helper'].uri_from_env = Mock(return_value='simulated://no-radio')
    return modules


def pose(x=0, y=0, yaw=0):
    return EstimatedPose(x, y, .1, 1, -2, yaw, time.monotonic())


def stop_signal():
    stop = Mock(spec=Event)
    stop.is_set.return_value = False
    stop.wait.return_value = False
    return stop


class FlightWiringTests(unittest.TestCase):
    def test_arming_supports_legacy_platform_and_prefers_new_supervisor(self):
        plan = WaypointPlan(((15, 20),), (15, 20), .01)
        for modern in (False, True):
            with self.subTest(supervisor_available=modern):
                platform = Mock(spec_set=['send_arming_request'])
                cf = SimpleNamespace(platform=platform)
                arming = platform
                if modern:
                    arming = Mock(spec_set=['send_arming_request'])
                    cf.supervisor = arming
                modules, monitor, stop = radio_modules(), Mock(), stop_signal()
                monitor.get_pose.return_value = pose()
                stop.wait.return_value = True  # End the simulated flight after takeoff.
                with patch.dict(sys.modules, modules):
                    fly(SimpleNamespace(cf=cf), plan, monitor, stop)
                arming.send_arming_request.assert_called_once_with(True)
                if modern:
                    platform.send_arming_request.assert_not_called()
                modules['cflib.positioning.motion_commander'].MotionCommander.assert_called_once()

    def test_captures_hover_pose_once_and_keeps_alignment_during_yaw_changes(self):
        modules, monitor, scf, stop = radio_modules(), Mock(), Mock(), stop_signal()
        initial = pose(.25, -.4, 30)
        monitor.get_pose.side_effect = [pose(), initial, pose(yaw=80), pose(yaw=120), pose(yaw=-10)]
        plan = WaypointPlan(((100, 100), (100, 50), (50, 50)), (100, 100), .01, 90)
        with patch.dict(sys.modules, modules), \
                patch('crazyflie.waypoint.follow_waypoint', side_effect=lambda *args: monitor.get_pose()) as follow:
            fly(scf, plan, monitor, stop)
        self.assertEqual(follow.call_count, 3)
        expected = ((.25, -.4), (.25+math.sqrt(3)/4, -.15),
                    (math.sqrt(3)/4, -.15+math.sqrt(3)/4))
        for invocation, target in zip(follow.call_args_list, expected):
            args = invocation.args
            self.assertIs(args[1], monitor)
            self.assertAlmostEqual(args[2], target[0])
            self.assertAlmostEqual(args[3], target[1])
            self.assertIs(args[4], stop)
        monitor.align.assert_called_once_with(plan, initial)
        commander = modules['cflib.positioning.motion_commander'].MotionCommander.return_value
        commander.__enter__.return_value.stop.assert_called_once()
        commander.__exit__.assert_called_once()
        monitor.set_status.assert_called_with('Path complete — landed')

    def test_telemetry_failure_stops_and_lands(self):
        modules, monitor = radio_modules(), Mock()
        monitor.get_pose.return_value = pose()
        plan = WaypointPlan(((15, 20), (65, 20)), (15, 20), .01)
        with patch.dict(sys.modules, modules), \
                patch('crazyflie.waypoint.follow_waypoint', side_effect=RuntimeError('telemetry stale')):
            with self.assertRaisesRegex(RuntimeError, 'telemetry stale'):
                fly(Mock(), plan, monitor, stop_signal())
        commander = modules['cflib.positioning.motion_commander'].MotionCommander.return_value
        commander.__enter__.return_value.stop.assert_called_once()
        commander.__exit__.assert_called_once()

    def test_world_velocity_uses_current_body_yaw_and_advances_without_dwell(self):
        monitor, commander = Mock(), Mock()
        monitor.get_pose.side_effect = [pose(1, 2, 90), pose(1.5, 2, 90)]
        self.assertTrue(follow_waypoint(commander, monitor, 1.5, 2, stop_signal()))
        vx, vy, vz, rate = commander.start_linear_motion.call_args.args
        self.assertAlmostEqual(vx, 0)
        self.assertAlmostEqual(vy, -MAX_SPEED)
        self.assertEqual((vz, rate), (0, 0))
        commander.stop.assert_not_called()

    def test_stop_signal_exits_the_controller_and_prevents_takeoff(self):
        monitor, commander, stop = Mock(), Mock(), Event()
        stop.set()
        self.assertFalse(follow_waypoint(commander, monitor, 1, 2, stop))
        commander.start_linear_motion.assert_not_called()
        scf, modules = Mock(), radio_modules()
        plan = WaypointPlan(((15, 20), (65, 20)), (15, 20), .01)
        with patch.dict(sys.modules, modules):
            fly(scf, plan, monitor, stop)
        scf.cf.supervisor.send_arming_request.assert_not_called()
        modules['cflib.positioning.motion_commander'].MotionCommander.assert_not_called()

    def test_connect_streams_all_six_estimates_without_arming(self):
        modules, monitor = radio_modules(), PositionMonitor()
        log = modules['cflib.crazyflie.log'].LogConfig.return_value
        values = {'stateEstimate.x': .1, 'stateEstimate.y': .2, 'stateEstimate.z': .3,
                  'stabilizer.roll': 1, 'stabilizer.pitch': -2, 'stabilizer.yaw': 30}
        log.start.side_effect = lambda: monitor.callback(0, values, log)
        with patch.dict(sys.modules, modules):
            with connect(monitor) as scf:
                self.assertEqual(monitor.get_pose().yaw, 30)
                scf.cf.supervisor.send_arming_request.assert_not_called()
                modules['cflib.positioning.motion_commander'].MotionCommander.assert_not_called()
        self.assertEqual(log.add_variable.call_count, 6)
        log.stop.assert_called_once()

    def test_missing_stale_and_nonfinite_samples_are_not_current_estimates(self):
        monitor = PositionMonitor()
        with self.assertRaises(RuntimeError):
            monitor.get_pose()
        monitor.pose = EstimatedPose(0, 0, 0, 0, 0, 0, time.monotonic()-1)
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            monitor.get_pose()
        monitor.pose = pose(x=math.nan)
        with self.assertRaisesRegex(RuntimeError, 'Invalid'):
            monitor.get_pose()


if __name__ == '__main__':
    unittest.main()

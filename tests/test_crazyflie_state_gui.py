"""Tk readout and flight controls with simulated telemetry and no radio."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from threading import Event
import time
import tkinter as tk
import unittest
from unittest.mock import patch

from crazyflie.state_gui import StateApp
from crazyflie.waypoint import EstimatedPose
from crazyflie.waypoint_csv import WaypointPlan, save_waypoints


@unittest.skipUnless(os.environ.get('DISPLAY'), 'Tk checks need a display (or xvfb-run)')
class StateGuiTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.root.withdraw()
        self.directory = tempfile.TemporaryDirectory()
        self.filename = Path(self.directory.name)/'map_waypoints.csv'
        self.plan = WaypointPlan(((15, 20), (65, 20)), (15, 20), .01, 90)
        save_waypoints(self.filename, self.plan)
        self.app = StateApp(self.root, self.filename)

    def tearDown(self):
        self.app.close()
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            try:
                if not self.root.winfo_exists():
                    break
                self.root.update()
            except tk.TclError:
                break
            time.sleep(.01)
        self.directory.cleanup()

    def refresh(self):
        self.root.after_cancel(self.app.poll_id)
        self.app.refresh()

    def wait_until(self, condition):
        deadline = time.monotonic()+3
        while not condition() and time.monotonic() < deadline:
            self.root.update()
            time.sleep(.01)
        self.assertTrue(condition())

    def sample(self, monitor, x=.25, y=-.4, yaw=30):
        monitor.callback(0, {'stateEstimate.x': x, 'stateEstimate.y': y, 'stateEstimate.z': .1,
                             'stabilizer.roll': 1.5, 'stabilizer.pitch': -2, 'stabilizer.yaw': yaw}, None)

    def test_live_estimate_and_inverse_map_pose_then_stale_readout(self):
        self.sample(self.app.monitor)
        self.app.monitor.align(self.plan, self.app.monitor.get_pose())
        target = self.plan.estimator_waypoints((.25, -.4), 30)[1]
        self.sample(self.app.monitor, *target, yaw=75)
        self.app.connected.set()
        self.refresh()
        self.assertEqual(self.app.values['z'].get(), '0.100')
        self.assertEqual(self.app.values['roll'].get(), '1.500')
        self.assertEqual(self.app.values['pitch'].get(), '-2.000')
        self.assertEqual(self.app.values['yaw'].get(), '75.000')
        self.assertEqual(self.app.values['map_x'].get(), '65.00')
        self.assertEqual(self.app.values['map_y'].get(), '20.00')
        self.assertEqual(self.app.values['map_heading'].get(), '135.00')
        current = self.app.monitor.get_pose()
        self.app.monitor.pose = EstimatedPose(current.x, current.y, current.z, current.roll,
                                              current.pitch, current.yaw, time.monotonic()-1)
        self.refresh()
        self.assertTrue(all(value.get() == '—' for value in self.app.values.values()))
        self.assertIn('stale', self.app.status.get())

    def test_readonly_connect_follow_and_stop_share_one_connection(self):
        entered, flown, landed, disconnected = Event(), Event(), Event(), Event()
        connection = object()

        @contextmanager
        def simulated_connect(monitor):
            self.sample(monitor)
            entered.set()
            try:
                yield connection
            finally:
                disconnected.set()

        def simulated_flight(scf, plan, monitor, stop):
            self.assertIs(scf, connection)
            self.assertEqual(plan, self.plan)
            flown.set()
            stop.wait(3)
            landed.set()

        with patch('crazyflie.state_gui.connect', side_effect=simulated_connect) as connect, \
                patch('crazyflie.state_gui.fly', side_effect=simulated_flight) as fly:
            self.app.connect()
            self.wait_until(self.app.connected.is_set)
            self.assertTrue(entered.is_set())
            fly.assert_not_called()
            self.app.follow()
            self.wait_until(flown.is_set)
            self.refresh()
            self.assertTrue(self.app.follow_button.instate(['disabled']))
            self.app.stop_button.invoke()
            self.wait_until(lambda: not self.app.thread.is_alive())
            self.assertTrue(landed.is_set())
            self.assertTrue(disconnected.is_set())
            connect.assert_called_once()
            fly.assert_called_once()

    def test_invalid_csv_does_not_request_flight(self):
        self.app.connected.set()
        self.filename.write_text('not a waypoint CSV')
        with patch('crazyflie.state_gui.messagebox.showerror') as error:
            self.app.follow()
        error.assert_called_once()
        self.assertFalse(self.app.start_event.is_set())
        self.assertFalse(self.app.flying.is_set())

    def test_close_waits_for_flight_cleanup_before_destroying_window(self):
        flown, landed = Event(), Event()

        @contextmanager
        def simulated_connect(monitor):
            self.sample(monitor)
            yield object()

        def simulated_flight(scf, plan, monitor, stop):
            flown.set()
            stop.wait(3)
            time.sleep(.05)
            landed.set()

        with patch('crazyflie.state_gui.connect', side_effect=simulated_connect), \
                patch('crazyflie.state_gui.fly', side_effect=simulated_flight):
            self.app.connect()
            self.wait_until(self.app.connected.is_set)
            self.app.follow()
            self.wait_until(flown.is_set)
            self.app.close()
            self.assertTrue(self.app.stop_event.is_set())
            self.assertTrue(self.root.winfo_exists())
            self.wait_until(lambda: not self.app.thread.is_alive())
            self.assertTrue(landed.is_set())


if __name__ == '__main__':
    unittest.main()

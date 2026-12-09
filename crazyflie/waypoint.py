"""Load a map CSV, align it to initial hover, and follow its waypoints."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
from threading import Event, Lock
import time

if __package__:
    from .waypoint_csv import load_waypoints
else:
    from waypoint_csv import load_waypoints


DEFAULT_CSV = Path(__file__).resolve().with_name('map_waypoints.csv')
HEIGHT = 0.05           # Hover height, meters
KP = 0.4              # Horizontal proportional gain
MAX_SPEED = 0.15        # Meters/second
TOLERANCE = 0.02        # Meters from a waypoint before advancing
CONTROL_PERIOD = 0.1  # Seconds


@dataclass(frozen=True)
class EstimatedPose:
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float
    timestamp: float


class PositionMonitor:
    """Latest estimator sample, shared by the flight thread and the Tk window."""
    def __init__(self):
        self.lock = Lock()
        self.pose = None
        self.alignment = None
        self.status = 'Disconnected'

    def callback(self, timestamp, data, logconf):
        pose = EstimatedPose(*(data[name] for name in (
            'stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z',
            'stabilizer.roll', 'stabilizer.pitch', 'stabilizer.yaw')), time.monotonic())
        with self.lock:
            self.pose = pose

    def snapshot(self):
        with self.lock:
            return self.pose, self.alignment, self.status

    def get_pose(self):
        pose, _, _ = self.snapshot()
        if pose is None:
            raise RuntimeError('Waiting for position telemetry')
        if time.monotonic()-pose.timestamp > 0.5:
            raise RuntimeError('Position telemetry is stale')
        if not all(math.isfinite(value) for value in (
                pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw)):
            raise RuntimeError('Invalid position telemetry')
        return pose

    def set_status(self, message):
        with self.lock:
            self.status = message

    def align(self, plan, pose):
        with self.lock:
            self.alignment = (plan, (pose.x, pose.y), pose.yaw)

    def clear_alignment(self):
        with self.lock:
            self.alignment = None


@contextmanager
def connect(monitor):
    """Open one radio connection and stream estimates; this does not arm."""
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.utils import uri_helper

    monitor.set_status('Connecting…')
    cflib.crtp.init_drivers()
    uri = uri_helper.uri_from_env(default='radio://0/80/2M/E7E7E7E7E7')
    cache = Path(__file__).resolve().parent/'cache'
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache=str(cache))) as scf:
        log = LogConfig(name='Estimated pose', period_in_ms=100)
        for name in ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z',
                     'stabilizer.roll', 'stabilizer.pitch', 'stabilizer.yaw'):
            log.add_variable(name, 'float')
        scf.cf.log.add_config(log)
        log.data_received_cb.add_callback(monitor.callback)
        log.start()
        try:
            deadline = time.monotonic()+3
            while monitor.snapshot()[0] is None and time.monotonic() < deadline:
                time.sleep(0.05)
            monitor.get_pose()
            monitor.set_status('Connected — receiving estimated state')
            yield scf
        finally:
            log.stop()


def follow_waypoint(mc, monitor, target_x, target_y, stop):
    """Drive toward one target with proportional, speed-limited XY velocity."""
    while not stop.is_set():
        pose = monitor.get_pose()
        error_x, error_y = target_x-pose.x, target_y-pose.y
        distance = math.hypot(error_x, error_y)
        if distance <= TOLERANCE:
            return True
        speed = min(KP*distance, MAX_SPEED)
        vx, vy = speed*error_x/distance, speed*error_y/distance
        yaw = math.radians(pose.yaw)
        # MotionCommander takes body velocities: X forward, Y left.
        mc.start_linear_motion(math.cos(yaw)*vx+math.sin(yaw)*vy,
                               -math.sin(yaw)*vx+math.cos(yaw)*vy, 0.0, 0.0)
        stop.wait(CONTROL_PERIOD)
    return False


def fly(scf, plan, monitor, stop=None):
    """Take off, capture the frame once, follow the CSV in order, and land."""
    from cflib.positioning.motion_commander import MotionCommander

    stop = stop if stop is not None else Event()
    monitor.get_pose()
    if stop.is_set():
        return
    monitor.clear_alignment()
    monitor.set_status('Taking off…')
    # Older cflib releases expose arming on platform instead of supervisor.
    arming = getattr(scf.cf, 'supervisor', None)
    if arming is None:
        arming = scf.cf.platform
    arming.send_arming_request(True)
    with MotionCommander(scf, default_height=HEIGHT) as mc:
        try:
            if stop.wait(1.0):
                return
            # MotionCommander resets the estimator during takeoff. Freeze the
            # resulting alignment; later yaw changes only affect body commands.
            pose = monitor.get_pose()
            monitor.align(plan, pose)
            targets = plan.estimator_waypoints((pose.x, pose.y), pose.yaw)
            for index, (x, y) in enumerate(targets, 1):
                if stop.is_set():
                    break
                monitor.set_status('Following waypoint {}/{}'.format(index, len(targets)))
                if not follow_waypoint(mc, monitor, x, y, stop):
                    break
        finally:
            mc.stop()
            monitor.set_status('Landing…')
    monitor.set_status('Stopped and landed' if stop.is_set() else 'Path complete — landed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path, default=DEFAULT_CSV)
    parser.add_argument('--meters-per-pixel', type=float, help='scale override; 1 cm/pixel = 0.01')
    parser.add_argument('--start-heading-deg', type=float, help='map heading: 0=right, 90=up')
    parser.add_argument('--dry-run', action='store_true', help='print targets without connecting')
    args = parser.parse_args(argv)
    try:
        plan = load_waypoints(args.csv, meters_per_pixel=args.meters_per_pixel,
                              start_heading_deg=args.start_heading_deg)
        targets = plan.estimator_waypoints()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print('Map start: {}; scale: {:g} m/pixel; initial map heading: {:g} degrees'.format(
        plan.start, plan.meters_per_pixel, plan.start_heading_deg))
    if args.dry_run:
        print('Preview assumes estimator home (0, 0), yaw 0 degrees.')
        print('index,map_x_px,map_y_px,estimator_x_m,estimator_y_m')
        for index, ((mx, my), (x, y)) in enumerate(zip(plan.points, targets), 1):
            print('{},{:.9g},{:.9g},{:.9g},{:.9g}'.format(index, mx, my, x, y))
        return 0
    monitor = PositionMonitor()
    with connect(monitor) as scf:
        fly(scf, plan, monitor)
    print(monitor.snapshot()[2])
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        raise SystemExit('Flight error: {}'.format(error))

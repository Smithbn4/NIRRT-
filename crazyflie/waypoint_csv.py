"""Map-pixel CSVs and a fixed map-to-estimator transform (standard library only).

Map x points right and y points down. Map headings are counterclockwise from
right: 0=right, 90=up, 180=left, -90=down. The starting map pose corresponds to
the measured initial hover pose; later yaw changes do not change this transform.
"""
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile


FRAME_FIELDS = ('start_x', 'start_y', 'meters_per_pixel', 'start_heading_deg')
CSV_FIELDS = ('x', 'y') + FRAME_FIELDS


def finite_number(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('{} must be a finite number'.format(label)) from error
    if not math.isfinite(number):
        raise ValueError('{} must be a finite number'.format(label))
    return number


def _point(value, label):
    try:
        x, y = value
    except (TypeError, ValueError) as error:
        raise ValueError('{} must contain x and y'.format(label)) from error
    return (finite_number(x, label+' x'), finite_number(y, label+' y'))


@dataclass(frozen=True)
class WaypointPlan:
    points: tuple
    start: tuple
    meters_per_pixel: float
    start_heading_deg: float = 0.0

    def __post_init__(self):
        points = tuple(_point(point, 'Waypoint {}'.format(index+1))
                       for index, point in enumerate(self.points))
        start = _point(self.start, 'Map start')
        scale = finite_number(self.meters_per_pixel, 'Meters per pixel')
        heading = finite_number(self.start_heading_deg, 'Map start heading')
        if scale <= 0:
            raise ValueError('Meters per pixel must be positive')
        if not points:
            raise ValueError('The waypoint path is empty; solve a map before exporting')
        if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-6)
                   for a, b in zip(points[0], start)):
            raise ValueError('The first waypoint must match the map start')
        object.__setattr__(self, 'points', points)
        object.__setattr__(self, 'start', start)
        object.__setattr__(self, 'meters_per_pixel', scale)
        object.__setattr__(self, 'start_heading_deg', heading)

    def estimator_waypoints(self, home=(0.0, 0.0), initial_yaw_deg=0.0):
        """Return home + R(initial_yaw - map_heading) * scale * (dx, -dy)."""
        home_x, home_y = _point(home, 'Estimator home')
        yaw = finite_number(initial_yaw_deg, 'Initial estimator yaw')
        angle = math.radians(yaw % 360 - self.start_heading_deg % 360)
        cosine, sine = math.cos(angle), math.sin(angle)
        targets = []
        for index, (x, y) in enumerate(self.points):
            dx = (x-self.start[0])*self.meters_per_pixel
            dy = -(y-self.start[1])*self.meters_per_pixel
            target = (home_x+cosine*dx-sine*dy, home_y+sine*dx+cosine*dy)
            targets.append(_point(target, 'Transformed waypoint {}'.format(index+1)))
        return tuple(targets)

    def map_pose(self, position, yaw_deg, home, initial_yaw_deg):
        """Convert an estimator XY/yaw sample back to map pixels and heading."""
        x, y = _point(position, 'Estimator position')
        home_x, home_y = _point(home, 'Estimator home')
        yaw = finite_number(yaw_deg, 'Estimator yaw')
        initial_yaw = finite_number(initial_yaw_deg, 'Initial estimator yaw')
        angle = math.radians(initial_yaw % 360-self.start_heading_deg % 360)
        cosine, sine = math.cos(angle), math.sin(angle)
        dx, dy = x-home_x, y-home_y
        return (self.start[0]+(cosine*dx+sine*dy)/self.meters_per_pixel,
                self.start[1]-(-sine*dx+cosine*dy)/self.meters_per_pixel,
                (self.start_heading_deg+yaw-initial_yaw+180) % 360-180)


def save_waypoints(filename, plan):
    """Atomically replace one self-contained CSV, retaining every path vertex."""
    filename = Path(filename).expanduser()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         dir=filename.parent, prefix='.'+filename.name+'.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(CSV_FIELDS)
            frame = (*plan.start, plan.meters_per_pixel, plan.start_heading_deg)
            for point in plan.points:
                writer.writerow(format(value, '.17g') for value in (*point, *frame))
        os.replace(temporary, filename)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_waypoints(filename, *, meters_per_pixel=None, start_heading_deg=None):
    """Read GUI CSVs, or CLI x,y CSVs with an explicitly supplied pixel scale.

    Plain x,y paths use their first row as the map start and default to heading
    zero. Explicit overrides allow a different scale/launch heading for a run.
    """
    points, frame = [], None
    with Path(filename).expanduser().open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            fields = reader.fieldnames or []
            if (len(set(fields)) != len(fields) or
                    set(fields) not in (set(('x', 'y')), set(CSV_FIELDS))):
                raise ValueError('Expected CSV columns x,y or '+','.join(CSV_FIELDS))
            has_frame = 'start_x' in fields
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError('CSV row {} has the wrong number of fields'.format(reader.line_num))
                label = 'CSV row {}'.format(reader.line_num)
                points.append(_point((row['x'], row['y']), label))
                if has_frame:
                    current = tuple(finite_number(row[key], label+' '+key) for key in FRAME_FIELDS)
                    if current[2] <= 0:
                        raise ValueError('Meters per pixel must be positive')
                    if frame is not None and current != frame:
                        raise ValueError('Map frame settings must be identical on every CSV row')
                    frame = current
        except csv.Error as error:
            raise ValueError('Invalid CSV at row {}: {}'.format(reader.line_num, error)) from error
    if not points:
        raise ValueError('The waypoint CSV contains no waypoints')
    if meters_per_pixel is None:
        if frame is None:
            raise ValueError('A plain x,y CSV requires --meters-per-pixel (1 cm/pixel = 0.01)')
        meters_per_pixel = frame[2]
    if start_heading_deg is None:
        start_heading_deg = frame[3] if frame is not None else 0.0
    return WaypointPlan(tuple(points), frame[:2] if frame is not None else points[0],
                        meters_per_pixel, start_heading_deg)
